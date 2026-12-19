"""V1.1 HTTP 接口层（FastAPI）。

接口分组
--------
- 健康与守卫：/api/health、/api/v1/health、/api/v1/guard
- 设置：      GET/PUT /api/v1/settings
- provider：  GET /api/v1/providers/catalog、POST /api/v1/providers/test
- 质量档：    GET /api/v1/quality/profiles
- 视频与预检：POST /api/v1/video/probe、POST /api/v1/preflight
- 跟踪任务：  POST /api/v1/jobs/track、GET /api/v1/jobs、GET /api/v1/jobs/{id}、
              GET /api/v1/jobs/{id}/progress、POST /api/v1/jobs/{id}/cancel
- 预览导出：  GET /api/v1/jobs/{id}/video、/download、/preview/{name}、/report
- 简易 UI：   GET /（单页四步向导）

第二批起，跟踪与渲染任务真正跑在 ``aips.pipeline`` 里，写盘只发生在
``work/aips`` 与 ``data/aips``，仍不触碰 vendor/Stable-main。
"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response

from aips import __build__, __version__, ffmpeg_utils, pipeline
from aips.config import (
    MODE_LABELS,
    SERVICE_MODES,
    UI_DIR,
    ProviderConfig,
    settings_store,
)
from aips.guard import GuardError, OfflineGuard, guard
from aips.providers import OptionalEnhancer, provider_catalog, test_provider
from aips import quality as quality_mod

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".flv", ".webm", ".ts"}
STARTED_AT = time.time()
# FFmpeg 能力快照：进程启动时探测一次，健康检查直接复用，避免反复拉起子进程
FFMPEG_DOCTOR: dict[str, Any] = ffmpeg_utils.doctor()

app = FastAPI(
    title="AI Point Stabilizer",
    version=__version__,
    description="本地优先的锁定点视频稳定工具（V1.1 第二批：框选区域跟踪 + 真实跟踪/预览/导出闭环）",
)


# ----------------------------------------------------------------------------
# 内部工具
# ----------------------------------------------------------------------------
def _guard() -> OfflineGuard:
    return guard


def _enhancer() -> OptionalEnhancer:
    return OptionalEnhancer()


def _health_payload() -> dict[str, Any]:
    decision = _guard().evaluate()
    return {
        "ok": True,
        "app": "aips",
        "version": __version__,
        "build": __build__,
        "uptime_s": round(time.time() - STARTED_AT, 1),
        "service_mode": settings_store.settings.service_mode,
        "effective_mode": decision.effective_mode,
        "degraded": decision.degraded,
        "local_first": True,
        "vendor_readonly": True,
        "host": settings_store.settings.host,
        "port": settings_store.settings.port,
        "ffmpeg": FFMPEG_DOCTOR,
    }


def _audio_brief(path: str) -> dict[str, Any]:
    """返回源视频音轨概况，供 UI 显示"是否含音频"。"""
    try:
        info = ffmpeg_utils.stream_info(path)
    except Exception:  # noqa: BLE001 - 音轨探测失败不影响视频探测
        return {"has_audio": False, "streams": 0, "codec": None}
    streams = info.get("audio_streams") or []
    return {
        "has_audio": bool(info.get("has_audio")),
        "streams": len(streams),
        "codec": (streams[0].get("codec") if streams else None),
    }


def _probe_video(path: str, at_seconds: float = 0.0, preview_width: int = 720) -> dict[str, Any]:
    """读取视频元信息并抽一帧预览（JPEG base64）。不写任何文件。"""
    p = Path(path).expanduser()
    if not p.exists():
        raise HTTPException(status_code=404, detail=f"文件不存在：{p}")
    if not p.is_file():
        raise HTTPException(status_code=400, detail=f"不是文件：{p}")
    if p.suffix.lower() not in VIDEO_EXTS:
        raise HTTPException(status_code=415, detail=f"不支持的视频格式 {p.suffix}，支持：{sorted(VIDEO_EXTS)}")

    try:
        import cv2  # 延迟导入，保证无 cv2 时接口仍可起
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"OpenCV 不可用：{exc}") from exc

    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise HTTPException(status_code=422, detail=f"无法解码该视频：{p}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0

        at = max(0.0, min(float(at_seconds or 0.0), max(0.0, duration - 0.05)))
        if at > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, at * 1000.0)
        ok, frame = cap.read()
        preview_b64 = ""
        preview_size: dict[str, int] = {}
        if ok and frame is not None:
            h, w = frame.shape[:2]
            scale = min(1.0, preview_width / float(w or 1))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ph, pw = frame.shape[:2]
            preview_size = {"width": pw, "height": ph}
            ok_jpg, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_jpg:
                preview_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    finally:
        cap.release()

    return {
        "path": str(p),
        "name": p.name,
        "size_mb": round(p.stat().st_size / 1048576, 2),
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_s": duration,
        "at_seconds": at_seconds,
        "preview_jpeg_b64": preview_b64,
        "preview_size": preview_size,
        "orientation": "portrait" if height > width else ("square" if height == width else "landscape"),
        "audio": _audio_brief(path),
    }


def _preflight_warnings(video: dict[str, Any], profile: Any, decision: dict[str, Any]) -> list[str]:
    warns: list[str] = []
    if video["duration_s"] and video["duration_s"] < 1.0:
        warns.append("视频短于 1 秒，锁定点跟踪意义有限，建议换更长的素材。")
    if video["width"] >= 3840 or video["height"] >= 2160:
        warns.append("4K 素材会先降到代理分辨率分析，处理时间明显变长。")
    if profile.name == "strong" and video["duration_s"] > 120:
        warns.append("强力档 + 长视频：预计耗时较长，可先用快速档验证锁定点位置。")
    if decision.get("degraded"):
        warns.append("所选服务模式不可用，已自动回落纯本地模式：" + "；".join(decision.get("reasons", [])[:2]))
    if video["fps"] and video["fps"] > 60:
        warns.append(f"高帧率素材（{video['fps']}fps），处理量按帧数线性增长。")
    return warns


# ----------------------------------------------------------------------------
# 健康 / 守卫
# ----------------------------------------------------------------------------
@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return _health_payload()


@app.get("/api/v1/health")
def api_v1_health() -> dict[str, Any]:
    return _health_payload()


@app.get("/api/v1/guard")
def api_guard(mode: str | None = None) -> dict[str, Any]:
    return _guard().status(mode)


@app.get("/api/v1/version")
def api_version() -> dict[str, Any]:
    return {
        "version": __version__,
        "build": __build__,
        "batch_scope": [
            "本地优先硬约束层（离线守卫 + 三模式 provider 配置与连接测试）",
            "快速/均衡/强力三档质量定义",
            "CPU 框选区域跟踪插件 aips_region（矩形区域锚点锁定）",
            "跟踪→求解→平滑→渲染→预览的真实闭环与 mp4 导出",
            "四步简易 UI",
            "一键启动脚本与冒烟验证",
        ],
        "not_in_this_batch": ["精校/恢复引擎", "Tracking Quality Controller 深度调参", "离线/降级验收脚本与三份测试报告"],
    }


# ----------------------------------------------------------------------------
# 设置
# ----------------------------------------------------------------------------
@app.get("/api/v1/settings")
def api_get_settings() -> dict[str, Any]:
    st = settings_store.settings
    decision = _guard().evaluate(st.service_mode)
    return {
        "settings": st.public_dict(),
        "settings_file": str(settings_store.path),
        "service_modes": list(SERVICE_MODES),
        "mode_labels": MODE_LABELS,
        "quality_profile": st.quality_profile,
        "guard_decision": decision.as_dict(),
        "provider_status": _enhancer().status(),
    }


@app.put("/api/v1/settings")
def api_put_settings(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    before = settings_store.settings
    restart_keys = {"host", "port", "allow_lan", "port_auto_switch"}
    restart_required = bool(restart_keys & set(payload.keys()))
    try:
        st = settings_store.patch(payload)
    except Exception as exc:  # noqa: BLE001 - pydantic 校验失败要如实返回
        raise HTTPException(status_code=422, detail=f"设置校验失败：{exc}") from exc

    decision = _guard().evaluate(st.service_mode)
    return {
        "ok": True,
        "settings": st.public_dict(),
        "changed": sorted(k for k in payload.keys() if k in st.model_dump()),
        "restart_required": restart_required and (before.host != st.host or before.port != st.port),
        "guard_decision": decision.as_dict(),
        "provider_status": _enhancer().status(),
    }


# ----------------------------------------------------------------------------
# provider
# ----------------------------------------------------------------------------
@app.get("/api/v1/providers/catalog")
def api_provider_catalog() -> dict[str, Any]:
    return provider_catalog()


@app.post("/api/v1/providers/test")
def api_provider_test(payload: dict[str, Any] = Body(default={})) -> dict[str, Any]:
    role = str(payload.get("role") or "").lower()
    if role not in ("local", "cloud"):
        raise HTTPException(status_code=422, detail="role 必须是 local 或 cloud")

    cfg_raw = payload.get("config")
    cfg: ProviderConfig | None = None
    if isinstance(cfg_raw, dict) and cfg_raw:
        base = settings_store.settings.provider(role).model_dump()
        base.update({k: v for k, v in cfg_raw.items() if k in base})
        if not base.get("api_key"):
            base["api_key"] = settings_store.settings.provider(role).api_key
        try:
            cfg = ProviderConfig(**base)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail=f"provider 配置校验失败：{exc}") from exc

    result = test_provider(role, cfg)
    result["mode"] = MODE_LABELS.get("LOCAL_VLM" if role == "local" else "CLOUD_VLM", "")
    return result


# ----------------------------------------------------------------------------
# 质量档
# ----------------------------------------------------------------------------
@app.get("/api/v1/quality/profiles")
def api_quality_profiles() -> dict[str, Any]:
    return quality_mod.catalog()


@app.get("/api/v1/quality/current")
def api_quality_current() -> dict[str, Any]:
    prof = quality_mod.current_profile()
    return {"profile": prof.as_dict(), "runtime": prof.runtime_params()}


# ----------------------------------------------------------------------------
# 视频与预检
# ----------------------------------------------------------------------------
@app.post("/api/v1/video/probe")
def api_video_probe(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    path = str(payload.get("path") or "").strip().strip('"')
    if not path:
        raise HTTPException(status_code=422, detail="请提供视频路径 path")
    at = float(payload.get("at_seconds") or 0.0)
    return _probe_video(path, at_seconds=at)


@app.post("/api/v1/preflight")
def api_preflight(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """第四步：生成处理计划。只做校验与参数解析，不启动渲染。"""
    path = str(payload.get("path") or "").strip().strip('"')
    if not path:
        raise HTTPException(status_code=422, detail="请提供视频路径 path")

    profile_name = payload.get("profile") or settings_store.settings.quality_profile
    profile = quality_mod.resolve(str(profile_name))
    mode = str(payload.get("mode") or settings_store.settings.service_mode)
    if mode not in SERVICE_MODES:
        raise HTTPException(status_code=422, detail=f"mode 必须是 {list(SERVICE_MODES)}")

    point = payload.get("lock_point") or None
    if point is not None:
        try:
            px, py = float(point.get("x")), float(point.get("y"))
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=422, detail="lock_point 需要数值 x/y") from exc
    else:
        px = py = None

    video = _probe_video(path, at_seconds=float(payload.get("at_seconds") or 0.0))
    if px is not None and video["width"] and video["height"]:
        if not (0 <= px < video["width"] and 0 <= py < video["height"]):
            raise HTTPException(
                status_code=422,
                detail=f"锁定点 ({px:.0f},{py:.0f}) 超出画面范围 {video['width']}×{video['height']}",
            )

    decision = _guard().evaluate(mode).as_dict()
    proxy_long = (
        round(profile.proxy_short_side * max(video["width"], video["height"]) / max(1, min(video["width"], video["height"])))
        if video["width"] and video["height"]
        else 0
    )
    result = {
        "ok": True,
        "ready_for_render": True,
        "stage": "batch2-preflight",
        "video": {k: v for k, v in video.items() if k != "preview_jpeg_b64"},
        "lock_point": None if px is None else {"x": round(px, 2), "y": round(py, 2)},
        "profile": profile.as_dict(),
        "runtime": profile.runtime_params(),
        "tracker": {
            "name": pipeline.TRACKER_NAME,
            "tracks_boxes": True,
            "requires_gpu": False,
            "options": quality_mod.resolve(profile.name).runtime_params()["tracking"],
        },
        "proxy_size": {
            "short_side": profile.proxy_short_side,
            "long_side": proxy_long,
            "scale": round(profile.proxy_short_side / float(min(video["width"], video["height"])), 4)
            if video["width"] and video["height"]
            else 0.0,
        },
        "service_mode": mode,
        "effective_mode": decision["effective_mode"],
        "guard": decision,
        "warnings": _preflight_warnings(video, profile, decision),
        "next": "下一步：框选或点选锁定目标，POST /api/v1/jobs/track 启动跟踪与导出。",
    }
    return result


@app.post("/api/v1/preview-frame")
def api_preview_frame(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    path = str(payload.get("path") or "").strip().strip('"')
    if not path:
        raise HTTPException(status_code=422, detail="请提供视频路径 path")
    data = _probe_video(path, at_seconds=float(payload.get("at_seconds") or 0.0))
    return {
        "ok": True,
        "path": data["path"],
        "at_seconds": data["at_seconds"],
        "preview_jpeg_b64": data["preview_jpeg_b64"],
        "preview_size": data["preview_size"],
        "width": data["width"],
        "height": data["height"],
    }


# ----------------------------------------------------------------------------
# 跟踪任务（第二批：真实跟踪 → 求解 → 渲染 → 预览）
# ----------------------------------------------------------------------------
def _job_or_404(job_id: str) -> Any:
    job = pipeline.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"找不到任务 {job_id}")
    return job


@app.post("/api/v1/jobs/track")
def api_job_track(payload: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """第三步：启动框选/点选区域跟踪并一路跑到导出。

    请求体：``{"path", "box": {"x","y","w","h"}, "points": [{"x","y"}],
    "frame" | "at_seconds", "profile", "border", "aux_points"}``。
    """
    path = str(payload.get("path") or "").strip().strip('"')
    if not path:
        raise HTTPException(status_code=422, detail="请提供视频路径 path")
    body = dict(payload)
    body["path"] = path
    if not body.get("profile"):
        body["profile"] = settings_store.settings.quality_profile

    decision = _guard().evaluate(settings_store.settings.service_mode)
    try:
        job = pipeline.start_job(body)
    except pipeline.PipelineError as exc:
        raise HTTPException(
            status_code=422,
            detail={"stage": exc.stage, "message": str(exc), "hint": exc.hint},
        ) from exc

    return {
        "ok": True,
        "job_id": job.id,
        "job": job.snapshot(),
        "progress_url": f"/api/v1/jobs/{job.id}/progress",
        "result_url": f"/api/v1/jobs/{job.id}",
        "guard": decision.as_dict(),
    }


@app.get("/api/v1/jobs")
def api_jobs(limit: int = 20) -> dict[str, Any]:
    return {"ok": True, "jobs": pipeline.list_jobs(limit=limit)}


@app.get("/api/v1/jobs/{job_id}")
def api_job(job_id: str) -> dict[str, Any]:
    job = _job_or_404(job_id)
    return {"ok": True, "job": job.snapshot()}


@app.get("/api/v1/jobs/{job_id}/progress")
def api_job_progress(job_id: str) -> dict[str, Any]:
    """轻量进度轮询：只回进度、阶段与置信度曲线尾部。"""
    job = _job_or_404(job_id)
    snap = job.snapshot()
    curve = snap.get("confidence_curve") or []
    return {
        "ok": True,
        "job_id": job_id,
        "status": snap["status"],
        "stage": snap["stage"],
        "progress": snap["progress"],
        "message": snap["message"],
        "confidence_curve": curve,
        "output": snap.get("output"),
        "error": snap.get("error"),
    }


@app.post("/api/v1/jobs/{job_id}/cancel")
def api_job_cancel(job_id: str) -> dict[str, Any]:
    if not pipeline.cancel_job(job_id):
        raise HTTPException(status_code=404, detail=f"找不到任务 {job_id}")
    return {"ok": True, "job": pipeline.get_job(job_id).snapshot()}


@app.get("/api/v1/jobs/{job_id}/video")
def api_job_video(job_id: str) -> FileResponse:
    """在线预览导出的 mp4（浏览器 <video> 可直接播放）。"""
    path = pipeline.video_path_of(job_id)
    if path is None:
        raise HTTPException(status_code=404, detail="该任务还没有产出视频")
    return FileResponse(str(path), media_type="video/mp4", filename=path.name)


@app.get("/api/v1/jobs/{job_id}/download")
def api_job_download(job_id: str) -> FileResponse:
    """下载导出的 mp4（作为附件）。"""
    path = pipeline.video_path_of(job_id)
    if path is None:
        raise HTTPException(status_code=404, detail="该任务还没有产出视频")
    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename=f"aips_{job_id}{path.suffix}",
        headers={"Content-Disposition": f'attachment; filename="aips_{job_id}{path.suffix}"'},
    )


@app.get("/api/v1/jobs/{job_id}/preview/{name}")
def api_job_preview(job_id: str, name: str) -> FileResponse:
    path = pipeline.preview_path_of(job_id, name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"找不到预览图 {name}")
    return FileResponse(str(path), media_type="image/jpeg")


@app.get("/api/v1/jobs/{job_id}/report")
def api_job_report(job_id: str) -> dict[str, Any]:
    job = _job_or_404(job_id)
    report = Path(str(job.report_path)) if job.report_path else None
    if report is None or not report.exists():
        raise HTTPException(status_code=404, detail="该任务还没有生成指标报告")
    import json

    return {"ok": True, "path": str(report), "report": json.loads(report.read_text(encoding="utf-8"))}


# ----------------------------------------------------------------------------
# 错误兜底：守卫拒绝统一返回 403，避免前端只看到 500
# ----------------------------------------------------------------------------
@app.exception_handler(GuardError)
def _guard_error_handler(_request, exc: GuardError) -> JSONResponse:
    return JSONResponse(
        status_code=403,
        content={"ok": False, "error": "guard_rejected", "reason_code": exc.reason_code, "detail": str(exc)},
    )


# ----------------------------------------------------------------------------
# 简易 UI
# ----------------------------------------------------------------------------
INDEX_FILE = UI_DIR / "index.html"


@app.get("/")
def index() -> FileResponse:
    if not INDEX_FILE.exists():
        raise HTTPException(status_code=404, detail=f"UI 文件缺失：{INDEX_FILE}")
    return FileResponse(str(INDEX_FILE), media_type="text/html; charset=utf-8")


@app.get("/favicon.ico")
def favicon() -> Response:
    """204 必须无 body。此前用 JSONResponse(content=None) 会序列化出 4 字节 "null"，
    与 uvicorn 对 204 强制 content-length=0 冲突，服务端每次请求都抛
    RuntimeError: Response content longer than Content-Length。"""
    return Response(status_code=204)


def create_app() -> FastAPI:
    """供 uvicorn --factory 与测试复用。"""
    return app


__all__ = ["app", "create_app"]

"""导出与预览接口：稳定方案渲染、音轨复用、原片对比预览帧、文件下载。"""
from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from backend import config
from backend.core import ffmpeg_utils, hardware, metrics as metrics_mod, quality_ctrl, stabilizer, task_manager
from backend.schemas.models import ExportRequest, ExportResult, PreviewRequest

router = APIRouter(prefix="/api/export", tags=["export"])

TASKS = task_manager.TASKS
CONTEXT: dict[str, dict[str, Any]] = {}


def _tracking_ctx() -> dict[str, dict[str, Any]]:
    from backend.api import tracking

    return tracking.CONTEXT


def _resolve_output(req: ExportRequest, entry: dict[str, Any]) -> Path:
    if req.output_path:
        out = Path(req.output_path).expanduser()
        if out.suffix.lower() not in (".mp4", ".mkv", ".mov"):
            out = out.with_suffix(".mp4")
    else:
        stem = Path(entry["info"].get("name") or "output").stem
        out = config.DEFAULT_EXPORT_DIR / f"{stem}{config.EXPORT_SUFFIX}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _entry_of(job_id: str) -> dict[str, Any]:
    from backend.api import video as video_api

    ctx = _tracking_ctx().get(job_id)
    if not ctx:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    if not ctx.get("solve"):
        raise HTTPException(status_code=409, detail="跟踪尚未完成，无法导出")
    raw = ctx.get("entry")
    entry = raw if hasattr(raw, "video_id") else video_api.VIDEOS.get(raw)
    if entry is None and isinstance(raw, str):
        try:
            entry = video_api.get_video(raw)
        except Exception:  # noqa: BLE001
            entry = None
    if entry is None:
        raise HTTPException(status_code=404, detail="视频条目已失效，请重新导入")
    return {"ctx": ctx, "entry": {
        "video_id": entry.video_id,
        "path": entry.path,
        "proxy": entry.proxy,
        "info": entry.info or {},
    }}


def _jpeg_b64(frame: Any, max_width: int = 720) -> str:
    h, w = frame.shape[:2]
    if max_width and w > max_width:
        scale = max_width / float(w)
        frame = cv2.resize(frame, (max_width, max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise HTTPException(status_code=500, detail="预览帧编码失败")
    return base64.b64encode(buf.tobytes()).decode("ascii")


@router.post("/preview")
def preview_frame(req: PreviewRequest) -> JSONResponse:
    """对比预览：返回同一帧的原始画面与稳定后画面（JPEG base64）。"""
    from backend.api import tracking
    from stable.render.stabilize import stabilized_frame

    info = _entry_of(req.job_id)
    ctx, entry = info["ctx"], info["entry"]
    plan = ctx["solve"].get("plan")
    if plan is None:
        raise HTTPException(status_code=409, detail="稳定方案缺失")

    source = tracking._open_source(
        entry["path"] if ctx.get("render_source") == "original" else (entry.get("proxy") or entry["path"])
    )
    total = int(getattr(source, "frame_count", 0) or 0)
    frame = int(req.frame or 0)
    if total and not 0 <= frame < total:
        raise HTTPException(status_code=400, detail=f"帧号越界：{frame} / 共 {total} 帧")

    raw = source.get_frame(frame)
    payload: dict[str, Any] = {
        "ok": True,
        "job_id": req.job_id,
        "frame": frame,
        "frame_total": total,
        "width": int(raw.shape[1]),
        "height": int(raw.shape[0]),
    }
    if req.side in ("both", "source"):
        payload["source_jpeg_b64"] = _jpeg_b64(raw)
    if req.side in ("both", "stabilized"):
        try:
            stable = stabilized_frame(source, plan, frame)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"稳定帧渲染失败：{exc}") from exc
        payload["stabilized_jpeg_b64"] = _jpeg_b64(
            cv2.cvtColor(stable, cv2.COLOR_RGB2BGR) if stable.ndim == 3 and stable.shape[2] == 3 else stable
        )
        payload["out_width"] = int(stable.shape[1])
        payload["out_height"] = int(stable.shape[0])
    return JSONResponse(payload)


def _run_export(task: Any, ctx: dict[str, Any]) -> dict[str, Any]:
    from backend.api import tracking

    entry = ctx["entry_info"]
    solve = ctx["solve"]
    out_path: Path = ctx["output_path"]
    prof = ctx.get("profile") or "balanced"

    TASKS.emit(task, "progress", {"stage": "render", "progress": 0.10, "message": "开始渲染稳定视频"})
    t0 = time.time()

    def _cb(fraction: float, message: str = "") -> None:
        TASKS.emit(task, "progress", {
            "stage": "render",
            "progress": round(0.10 + 0.78 * max(0.0, min(1.0, float(fraction))), 4),
            "message": message or f"渲染 {float(fraction) * 100:.0f}%",
        })

    result = stabilizer.render(
        tracking._open_source(entry["path"] if ctx.get("render_source") == "original" else (entry.get("proxy") or entry["path"])),
        solve["plan"],
        out_path,
        audio_source=entry["path"] if ctx.get("keep_audio", True) else None,
        codec=ctx.get("codec") or "h264",
        crf=ctx.get("crf"),
        use_gpu=False,
        progress=_cb,
    )
    if not result.get("ok"):
        raise RuntimeError(result.get("error") or "渲染失败")

    TASKS.emit(task, "progress", {"stage": "audio", "progress": 0.92, "message": "校验音轨"})
    audio = result.get("audio") or {}
    if ctx.get("keep_audio", True) and not audio.get("audio_muxed"):
        try:
            audio = stabilizer.ensure_audio(Path(result["path"]), entry["path"])
        except Exception as exc:  # noqa: BLE001
            audio = {"audio_muxed": False, "reason": f"{type(exc).__name__}: {exc}"}

    size_mb = round(Path(result["path"]).stat().st_size / (1024 * 1024), 2)
    TASKS.emit(task, "progress", {"stage": "done", "progress": 1.0, "message": "导出完成"})
    return {
        "ok": True,
        "job_id": task.id,
        "source_job_id": ctx.get("parent_job_id") or task.id,
        "path": str(result["path"]),
        "name": Path(result["path"]).name,
        "size_mb": size_mb,
        "width": result.get("width") or 0,
        "height": result.get("height") or 0,
        "duration_s": result.get("duration_s") or 0.0,
        "codec": ctx.get("codec") or "h264",
        "audio_muxed": bool(audio.get("audio_muxed")),
        "audio_codec": audio.get("audio_codec"),
        "audio": {
            "muxed": bool(audio.get("audio_muxed")),
            "codec": audio.get("audio_codec"),
            "fallback_transcode": bool(audio.get("fallback_transcode")),
            "reason": audio.get("reason"),
        },
        "fallback_transcode": bool(audio.get("fallback_transcode")),
        "reason": audio.get("reason"),
        "elapsed": round(time.time() - t0, 2),
        "download_url": f"/api/export/{task.id}/download",
        "stream_url": f"/api/export/{task.id}/stream",
    }


@router.post("", response_model=None)
@router.post("/", response_model=None, include_in_schema=False)
def create_export(req: ExportRequest) -> JSONResponse:
    info = _entry_of(req.job_id)
    ctx, entry = info["ctx"], info["entry"]
    output_path = _resolve_output(req, entry)

    codec = "h264"
    if req.codec and req.codec != "auto":
        codec = "hevc" if req.codec.lower() in ("hevc", "h265") else "h264"

    job_ctx = {
        "entry": ctx["entry"],
        "entry_info": entry,
        "solve": ctx["solve"],
        "render_source": ctx.get("render_source", "proxy"),
        "profile": ctx.get("profile") or "balanced",
        "codec": codec,
        "crf": int(req.crf) if req.crf else quality_ctrl.render_params(ctx.get("profile") or "balanced")["crf"],
        "keep_audio": bool(req.keep_audio),
        "output_path": str(output_path),
        "parent_job_id": req.job_id,
        "solve_stats": ctx.get("solve_stats") or {},
        "levels": ctx.get("levels") or {},
        "total_frames": ctx.get("total_frames") or 0,
        "warnings": [],
    }
    task = TASKS.submit("export", lambda t: _run_export(t, job_ctx))
    CONTEXT[task.id] = job_ctx
    codec_choice = hardware.choose_video_codec()
    return JSONResponse({
        "ok": True,
        "export_id": task.id,
        "job_id": req.job_id,
        "status": task.status,
        "path": str(output_path),
        "codec": codec,
        "encoder": codec_choice[0],
        "encoder_reason": codec_choice[1],
        "keep_audio": bool(req.keep_audio),
        "events_url": f"/api/export/{task.id}/events",
        "hardware": hardware.summary(0),
    })


@router.get("/{export_id}/events")
def export_events(export_id: str, from_index: int = Query(default=0, ge=0)) -> StreamingResponse:
    if TASKS.get(export_id) is None:
        raise HTTPException(status_code=404, detail="导出任务不存在")
    stream = TASKS.sse(export_id, heartbeat=config.SSE_HEARTBEAT, from_index=from_index)
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.get("/{export_id}", response_model=None)
def export_status(export_id: str) -> JSONResponse:
    data = TASKS.get(export_id)
    if data is None:
        raise HTTPException(status_code=404, detail="导出任务不存在")
    result = data.get("result") or {}
    return JSONResponse({
        "ok": data.get("status") != "failed",
        "export_id": export_id,
        "status": data.get("status"),
        "stage": data.get("stage"),
        "progress": data.get("progress"),
        "message": data.get("message"),
        "result": result,
        "error": data.get("error"),
        "elapsed": data.get("elapsed"),
    })


@router.get("/{export_id}/file")
def export_file(export_id: str, as_attachment: bool = False) -> FileResponse:
    data = TASKS.get(export_id)
    if data is None:
        raise HTTPException(status_code=404, detail="导出任务不存在")
    result = data.get("result") or {}
    path = Path(result.get("path") or "")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="导出文件不存在或尚未生成")
    return FileResponse(
        str(path),
        media_type="video/mp4",
        filename=path.name if as_attachment else None,
        content_disposition_type="attachment" if as_attachment else "inline",
    )


@router.get("/{export_id}/download")
def download(export_id: str) -> FileResponse:
    return export_file(export_id, as_attachment=True)


@router.get("/{export_id}/stream")
def stream(export_id: str) -> FileResponse:
    return export_file(export_id, as_attachment=False)


@router.get("/{export_id}/report")
def report(export_id: str) -> JSONResponse:
    data = TASKS.get(export_id)
    if data is None:
        raise HTTPException(status_code=404, detail="导出任务不存在")
    result = data.get("result") or {}
    ctx = CONTEXT.get(export_id) or {}
    path = Path(result.get("path") or "")
    probed: dict[str, Any] = {}
    if path.is_file():
        try:
            probed = ffmpeg_utils.stream_info(path)
        except Exception as exc:  # noqa: BLE001
            probed = {"error": f"{type(exc).__name__}: {exc}"}
    return JSONResponse({
        "ok": bool(result),
        "export_id": export_id,
        "status": data.get("status"),
        "source_job_id": ctx.get("parent_job_id"),
        "profile": ctx.get("profile"),
        "output": result,
        "audio": result.get("audio") or {},
        "probe": probed,
        "metrics": metrics_mod.build(ctx.get("solve_stats") or {}, ctx.get("levels"), ctx.get("total_frames") or 0),
        "quality": quality_ctrl.render_params(ctx.get("profile") or "balanced"),
        "hardware": hardware.summary(0),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

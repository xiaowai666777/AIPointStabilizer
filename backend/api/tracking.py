"""跟踪任务：启动、SSE 进度、状态查询、取消、人工修正。

一次跟踪任务的完整链路（全部在后台线程，主线程不被阻塞）::

    代理视频 ──tracker──▶ 逐帧点位置 + 置信度
            ──质量复核──▶ 七级策略（continue/subpixel/keyframe/occluded/relocalize/switch/failed）
            ──求解─────▶ 平滑相机轨迹 + 稳定变换方案

进度通过 SSE 推送，前端不需要轮询；断线重连会补发全部历史事件（``from_index``）。
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse

from backend import config
from backend.api import video as video_api
from backend.core import (hardware, metrics as metrics_mod, quality_ctrl, stabilizer,
                          task_manager, tracker_cotracker, tracker_opencv)
from backend.schemas.models import TrackingCorrectRequest, TrackingStartRequest, TrackingStatus

router = APIRouter(prefix="/api/tracking", tags=["tracking"])

# 任务完成后仍需保留的上下文（plan 对象不可 JSON 化，只能驻留内存）
CONTEXT: dict[str, dict[str, Any]] = {}
TASKS = task_manager.TASKS


# ---------------------------------------------------------------- 工具


def _open_source(path: str) -> Any:
    from aips.pipeline import _video_source

    return _video_source(path)


def _build_queries(
    frame: int,
    point: tuple[float, float] | None,
    box: tuple[float, float, float, float] | None,
    width: int,
    height: int,
    aux_points: int = 0,
) -> tuple[list[Any], list[dict[str, Any]]]:
    from stable.core.types import Query

    queries: list[Any] = []
    layout: list[dict[str, Any]] = []
    if box is not None:
        bx, by, bw, bh = box
        queries.append(Query(frame=frame, x=bx + bw / 2.0, y=by + bh / 2.0, w=bw, h=bh))
        layout.append({"index": 0, "kind": "box", "label": "框选区域"})
    if point is not None:
        px, py = point
        queries.append(Query(frame=frame, x=px, y=py))
        layout.append({"index": len(layout), "kind": "point", "label": "锁定点"})
    if aux_points > 0:
        cols = max(1, int(round(np.sqrt(aux_points))))
        rows = max(1, int(np.ceil(aux_points / cols)))
        margin = 0.12
        for i in range(aux_points):
            r, c = divmod(i, cols)
            u = (c + 0.5) / cols
            v = (r + 0.5) / rows
            queries.append(Query(frame=frame, x=(margin + u * (1 - 2 * margin)) * width,
                                 y=(margin + v * (1 - 2 * margin)) * height))
            layout.append({"index": len(layout), "kind": "aux", "label": "辅助点"})
    if not queries:
        raise HTTPException(status_code=400, detail="必须提供锁定点或框选区域")
    return queries, layout


def _pick_tracker(profile: str) -> dict[str, Any]:
    """选跟踪器：主链路固定走 CPU 区域跟踪（已在真值上验证），GPU 能力单独上报。"""
    info: dict[str, Any] = {
        "name": tracker_opencv.PLUGIN,
        "engine": "opencv",
        "reason": "CPU 区域跟踪（LK + 模板匹配 + ORB 重定位 + ECC 亚像素）",
    }
    try:
        info["cotracker"] = tracker_cotracker.available()
    except Exception as exc:  # noqa: BLE001
        info["cotracker"] = {"ok": False, "reasons": [f"{type(exc).__name__}: {exc}"]}
    if profile != "fast" and info["cotracker"].get("ok"):
        info["reason"] += "；CoTracker3 已就绪（GPU 加速备用）"
    return info


def _serialize_levels(qc: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in qc.get("level_curve") or []:
        if isinstance(item, dict):
            out.append({"frame": item.get("frame"), "level": item.get("level") or item.get("decision")})
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append({"frame": item[0], "level": item[1]})
    return out


def _curve(track_result: Any) -> list[dict[str, float]]:
    curve: list[dict[str, float]] = []
    try:
        conf = getattr(track_result, "confidence", None)
        if conf is None:
            return curve
        arr = np.asarray(conf, dtype=np.float64)
        if arr.ndim > 1:
            arr = np.nanmean(arr, axis=tuple(range(1, arr.ndim)))
        for i, v in enumerate(arr.tolist()):
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                continue
            curve.append({"frame": i, "confidence": round(float(v), 4)})
    except Exception:  # noqa: BLE001
        pass
    return curve


# ---------------------------------------------------------------- 执行体


def _run_track(task: Any, ctx: dict[str, Any]) -> dict[str, Any]:
    entry = ctx["entry"]
    prof = ctx["profile"]
    proxy = entry.proxy or entry.path
    scale = float(entry.info.get("proxy_scale") or 1.0)

    TASKS.emit(task, "progress", {"stage": "track", "progress": 0.02, "message": "打开视频"})
    source = _open_source(proxy)
    try:
        width = int(source.width)
        height = int(source.height)
        fps = float(source.fps) or 30.0
        total = int(source.frame_count)

        anchor = int(ctx["frame"])
        point = ctx["point"]
        box = ctx["box"]
        p_proxy = None if point is None else (point[0] * scale, point[1] * scale)
        b_proxy = None if box is None else tuple(v * scale for v in box)
        queries, layout = _build_queries(anchor, p_proxy, b_proxy, width, height, ctx["aux_points"])

        plan_gpu = hardware.plan_gpu(2600 if prof != "fast" else 0)
        tracker_info = _pick_tracker(prof)
        TASKS.emit(task, "progress", {
            "stage": "track", "progress": 0.06,
            "message": f"跟踪器 {tracker_info['name']} · {plan_gpu.mode}",
            "tracker": tracker_info, "gpu": plan_gpu.as_dict(),
        })

        def on_progress(fraction: float, message: str = "") -> None:
            if task.cancelled:
                raise RuntimeError("任务已取消")
            TASKS.emit(task, "progress", {
                "stage": "track",
                "progress": 0.06 + 0.64 * max(0.0, min(1.0, float(fraction))),
                "message": message or f"跟踪 {float(fraction) * 100:.0f}%",
                "frame": int(float(fraction) * total),
                "frame_total": total,
                "vram_mb": hardware.vram_now().get("used_mb", 0),
            })

        t0 = time.time()
        track_result = tracker_opencv.track(source, queries, profile_name=prof, on_progress=on_progress)
        elapsed_track = round(time.time() - t0, 2)
        ctx["track_elapsed"] = elapsed_track
        ctx["tracker"] = tracker_info
        ctx["layout"] = layout
        ctx["curve"] = _curve(track_result)

        TASKS.emit(task, "progress", {"stage": "quality", "progress": 0.72, "message": "逐帧质量复核"})
        qc = quality_ctrl.run_quality_control(source, queries, track_result, profile_name=prof)
        ctx["quality"] = qc
        ctx["levels"] = _serialize_levels(qc)

        TASKS.emit(task, "progress", {"stage": "solve", "progress": 0.86, "message": "求解稳定轨迹"})
        args = stabilizer.build_args(prof, border=ctx["border"], target_lock=ctx.get("target_lock", False))
        # 跟踪与质量复核在代理上进行（快），求解与渲染回到原片分辨率（不糊、不缩水）。
        solve_source = source
        solve_track = track_result
        full = None
        ctx["render_source"] = "proxy"
        if abs(scale - 1.0) > 1e-6:
            try:
                full = _open_source(entry.path)
                solve_source = full
                solve_track = tracker_opencv.scale_result(track_result, 1.0 / scale)
                ctx["render_source"] = "original"
            except Exception as exc:  # noqa: BLE001
                ctx.setdefault("warnings", []).append(f"原片打不开，退回代理分辨率求解：{type(exc).__name__}: {exc}")
        solved = stabilizer.solve_plan(solve_source, solve_track, profile_name=prof, args=args)
        ctx["plan"] = solved["plan"]
        ctx["solve"] = solved
        ctx["solve_stats"] = solved["stats"]
        ctx["track_result"] = solve_track

        TASKS.emit(task, "progress", {"stage": "solve", "progress": 1.0, "message": "跟踪与求解完成"})
        ctx["total_frames"] = int(total)
        return {
            "video_id": entry.video_id,
            "profile": prof,
            "tracker": tracker_info,
            "gpu": plan_gpu.as_dict(),
            "track_elapsed": elapsed_track,
            "frames": total,
            "fps": round(fps, 3),
            "proxy": {"path": proxy, "scale": scale, "width": width, "height": height},
            "point_proxy": None if p_proxy is None else [round(p_proxy[0], 2), round(p_proxy[1], 2)],
            "anchor_frame": anchor,
            "confidence_curve": ctx["curve"],
            "levels": ctx["levels"],
            "quality": {k: qc.get(k) for k in ("stats", "warnings", "occlusion_intervals", "relocalizations")},
            "solve": solved["stats"],
            "summary": stabilizer.plan_summary(solved["stats"]),
            "peak_vram_mb": hardware.vram_now().get("used_mb", 0),
            "warnings": ctx.get("warnings", []),
        }
    finally:
        for src in (source, locals().get("full")):
            if src is None:
                continue
            try:
                src.close()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------- 路由


@router.post("/start")
def start(req: TrackingStartRequest) -> JSONResponse:
    if req.video_id:
        entry = video_api.get_video(req.video_id)
    elif req.path:
        from backend.schemas.models import ImportVideoRequest

        imported = video_api.import_video(ImportVideoRequest(path=req.path))
        entry = video_api.get_video(imported.video_id)
    else:
        raise HTTPException(status_code=400, detail="必须提供 video_id 或 path")

    fps = float(entry.info.get("fps") or 30.0)
    total = int(entry.info.get("frame_count") or 0)
    if req.frame is not None:
        frame = int(req.frame)
    elif req.at_seconds is not None:
        frame = int(round(float(req.at_seconds) * fps))
    else:
        frame = 0
    frame = max(0, min(frame, max(0, total - 1)))

    point = None
    if req.point is not None:
        point = (float(req.point.x), float(req.point.y))
        w, h = int(entry.info.get("width") or 0), int(entry.info.get("height") or 0)
        if w and h and not (0 <= point[0] <= w and 0 <= point[1] <= h):
            raise HTTPException(status_code=400, detail=f"锁定点越界：({point[0]}, {point[1]}) 不在 {w}×{h} 内")
    box = None
    if req.box is not None:
        box = (float(req.box.x), float(req.box.y), float(req.box.w), float(req.box.h))
    if point is None and box is None:
        raise HTTPException(status_code=400, detail="必须提供锁定点或框选区域")

    ctx: dict[str, Any] = {
        "entry": entry,
        "profile": req.profile,
        "frame": frame,
        "point": point,
        "box": box,
        "border": {"black": "auto_zoom", "mirror": "auto_zoom", "crop": "crop"}.get(req.border, "auto_zoom"),
        "target_lock": bool(req.target_lock),
        "aux_points": int(req.aux_points),
        "warnings": [],
        "service_mode": req.service_mode,
    }
    hw = hardware.summary(2600 if req.profile != "fast" else 0)
    if hw.get("fallback_cpu"):
        ctx["warnings"].append(hw.get("reason") or "当前无可用 GPU，已使用 CPU 模式")

    task = TASKS.submit("track", lambda t: _run_track(t, ctx))
    CONTEXT[task.id] = ctx

    return JSONResponse({
        "ok": True,
        "job_id": task.id,
        "status": "queued",
        "profile": req.profile,
        "frame": frame,
        "point": point,
        "box": box,
        "hardware": hw,
        "warnings": ctx["warnings"],
        "events_url": f"/api/tracking/{task.id}/events",
    })


@router.get("/{job_id}/events")
def events(job_id: str, from_index: int = Query(default=0, ge=0)) -> StreamingResponse:
    if TASKS.get(job_id) is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return StreamingResponse(
        TASKS.sse(job_id, heartbeat=config.SSE_HEARTBEAT, from_index=from_index),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@router.get("/{job_id}")
def status(job_id: str) -> TrackingStatus:
    data = TASKS.get(job_id)
    if data is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    ctx = CONTEXT.get(job_id) or {}
    result = data.get("result") or {}
    vram = hardware.vram_now()
    return TrackingStatus(
        ok=data.get("status") != "failed",
        job_id=job_id,
        status=data.get("status", "queued"),
        stage=data.get("stage", ""),
        progress=float(data.get("progress") or 0.0),
        message=data.get("message", ""),
        frame=int(float(data.get("progress") or 0.0) * int(result.get("frames") or 0)),
        frame_total=int(result.get("frames") or 0),
        vram_used_mb=int(vram.get("used_mb") or 0),
        warnings=list(result.get("warnings") or ctx.get("warnings") or []),
        confidence_curve=list(result.get("confidence_curve") or ctx.get("curve") or []),
        levels=list(result.get("levels") or ctx.get("levels") or []),
        output=result or None,
        error=data.get("error") or None,
    )


@router.get("/{job_id}/summary")
def summary(job_id: str) -> JSONResponse:
    ctx = CONTEXT.get(job_id)
    data = TASKS.get(job_id)
    if data is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    solve_stats = ctx.get("solve_stats") or {}
    plan = {
        key: solve_stats.get(key)
        for key in ("border", "border_fill", "output_width", "output_height", "zoom",
                    "coverage", "crop_scale", "no_op")
        if key in solve_stats
    }
    metrics = metrics_mod.build(solve_stats, ctx.get("levels"), ctx.get("total_frames") or 0)
    return JSONResponse({
        "ok": True,
        "job_id": job_id,
        "status": data.get("status"),
        "result": data.get("result") or {},
        "stats": {"tracking": solve_stats, "plan": plan},
        "solve": solve_stats,
        "plan": plan,
        "has_plan": bool(ctx.get("plan") is not None),
        "summary": stabilizer.plan_summary(solve_stats),
        "metrics": metrics,
    })


@router.post("/{job_id}/cancel")
def cancel(job_id: str) -> JSONResponse:
    res = TASKS.cancel(job_id)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("reason") or "取消失败")
    return JSONResponse(res)


@router.post("/correct")
def correct(req: TrackingCorrectRequest) -> JSONResponse:
    """人工修正：以用户给出的真实位置为锚点重新跟踪。

    修正语义是「改锚点重跑」，而不是在旧轨迹上打补丁——旧轨迹一旦在某帧偏了，
    后面整段都建立在错误参考上，只有从锚点重跑才能保证后续帧的像素参考正确。
    """
    ctx = CONTEXT.get(req.job_id)
    if ctx is None:
        raise HTTPException(status_code=404, detail="任务上下文不存在，请重新开始跟踪")
    if not req.retrack_after:
        ctx.setdefault("corrections", []).append({"frame": req.frame, "x": req.point.x, "y": req.point.y})
        return JSONResponse({"ok": True, "job_id": req.job_id, "note": "已记录修正点，未重新跟踪"})

    entry = ctx["entry"]
    new_ctx: dict[str, Any] = {
        "entry": entry,
        "profile": ctx["profile"],
        "frame": int(req.frame),
        "point": (float(req.point.x), float(req.point.y)),
        "box": ctx.get("box"),
        "border": ctx.get("border", 0),
        "target_lock": bool(ctx.get("target_lock", False)),
        "aux_points": ctx.get("aux_points", 0),
        "warnings": list(ctx.get("warnings") or []),
        "corrections": (ctx.get("corrections") or []) + [{"frame": req.frame, "x": req.point.x, "y": req.point.y}],
    }
    task = TASKS.submit("track", lambda t: _run_track(t, new_ctx))
    CONTEXT[task.id] = new_ctx
    return JSONResponse({
        "ok": True,
        "job_id": task.id,
        "parent_job_id": req.job_id,
        "status": "queued",
        "frame": int(req.frame),
        "events_url": f"/api/tracking/{task.id}/events",
    })


@router.get("/{job_id}/curve")
def curve(job_id: str) -> JSONResponse:
    ctx = CONTEXT.get(job_id) or {}
    return JSONResponse({
        "ok": True,
        "job_id": job_id,
        "confidence_curve": ctx.get("curve") or [],
        "levels": ctx.get("levels") or [],
        "thresholds": quality_ctrl.thresholds(),
        "level_table": quality_ctrl.level_table(),
    })

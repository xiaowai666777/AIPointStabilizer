"""系统信息接口：健康检查、硬件快照、模型清单、FFmpeg 体检、质量档位。"""
from __future__ import annotations

import platform
import sys
import time
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from backend import config
from backend.core import ffmpeg_utils, hardware, model_manager, quality_ctrl, task_manager, tracker_cotracker, tracker_opencv
from backend.schemas.models import HealthResponse

router = APIRouter(prefix="/api", tags=["system"])

BOOT_AT = time.time()
VERSION = "1.2.0"

# 运行期实际监听信息（由 backend/main.py 启动时写入）
RUNTIME: dict[str, Any] = {"host": config.DEFAULT_HOST, "port": config.DEFAULT_PORT}


def set_runtime(host: str, port: int) -> None:
    RUNTIME["host"] = str(host)
    RUNTIME["port"] = int(port)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    ff = {}
    try:
        ff = ffmpeg_utils.doctor()
    except Exception as exc:  # noqa: BLE001
        ff = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    hl = "ok" if ff.get("available") else "degraded"
    warnings: list[str] = []
    if not ff.get("available"):
        warnings.append("未找到可用的 FFmpeg，导入与导出将不可用")
    try:
        cot = bool(tracker_cotracker.available())
    except Exception:  # noqa: BLE001
        cot = False
    return HealthResponse(
        ok=True,
        version=VERSION,
        build=f"{RUNTIME['host']}:{RUNTIME['port']}",
        uptime_s=round(time.time() - BOOT_AT, 2),
        host=RUNTIME["host"],
        port=int(RUNTIME["port"]),
        offline=bool(config.OFFLINE_AFTER_INSTALL),
        vendor_readonly=bool(config.VENDOR_READONLY),
        active_tracker=config.TRACKER_FAST,
        hl=hl,
        ffmpeg=ff,
        paths={
            "models": str(config.MODELS_DIR),
            "exports": str(config.EXPORTS_DIR),
            "cache": str(config.CACHE_DIR),
            "data": str(config.DATA_DIR),
        },
        warnings=warnings + ([] if cot else ["CoTracker3 未就绪，跟踪使用 CPU 区域跟踪器"]),
    )


@router.get("/hardware")
def hardware_info(need_vram_mb: int = Query(default=0, ge=0)) -> JSONResponse:
    try:
        data = hardware.summary(need_vram_mb)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"硬件探测失败：{exc}") from exc
    data["python"] = sys.version.split()[0]
    data["platform"] = f"{platform.system()} {platform.release()}"
    data["nvenc"] = hardware.nvenc_status()
    data["codec"] = dict(zip(("codec", "reason"), hardware.choose_video_codec()))
    return JSONResponse(data)


@router.get("/models")
def models() -> JSONResponse:
    try:
        data = model_manager.catalog()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"模型清单读取失败：{exc}") from exc
    data["cotracker"] = tracker_cotracker.available()
    data["loaded"] = model_manager.loaded()
    data["offline"] = bool(config.OFFLINE_AFTER_INSTALL)
    return JSONResponse(data)


@router.post("/models/{name}/prepare")
def prepare_model(name: str, allow_download: bool = False) -> JSONResponse:
    try:
        res = model_manager.ensure_model(name, allow_download=allow_download)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"模型准备失败：{exc}") from exc
    if not res.get("ok"):
        raise HTTPException(status_code=409, detail=res.get("reason") or "模型不可用")
    return JSONResponse(res)


@router.get("/profiles")
def profiles() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "default": "balanced",
        "catalog": quality_ctrl.catalog(),
        "current": quality_ctrl.current(),
        "levels": list(quality_ctrl.LEVELS),
        "level_table": quality_ctrl.level_table(),
        "thresholds": quality_ctrl.thresholds(),
        "render": {name: quality_ctrl.render_params(name) for name in ("fast", "balanced", "strong")},
    })


@router.get("/trackers")
def trackers() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "primary": tracker_opencv.available(),
        "cotracker": tracker_cotracker.available(),
        "backup_chain": quality_ctrl.backup_trackers("balanced"),
    })


@router.get("/jobs")
def jobs(limit: int = Query(default=20, ge=1, le=200)) -> JSONResponse:
    return JSONResponse({"ok": True, "jobs": task_manager.TASKS.list(limit=limit),
                         "running": task_manager.TASKS.running()})


@router.get("/doctor")
def doctor() -> JSONResponse:
    """一键体检：运行环境、FFmpeg、编码器、硬件、模型四段汇总。"""
    report: dict[str, Any] = {"ok": True, "version": VERSION, "platform": platform.platform()}
    try:
        report["ffmpeg"] = ffmpeg_utils.doctor()
    except Exception as exc:  # noqa: BLE001
        report["ffmpeg"] = {"available": False, "error": str(exc)}
        report["ok"] = False
    try:
        report["hardware"] = hardware.summary(2600)
    except Exception as exc:  # noqa: BLE001
        report["hardware"] = {"error": str(exc)}
    try:
        report["models"] = model_manager.scan()
    except Exception as exc:  # noqa: BLE001
        report["models"] = {"error": str(exc)}
    config.ensure_dirs()
    report["cache_dirs"] = [str(p) for p in config.ALL_DIRS]
    return JSONResponse(report)

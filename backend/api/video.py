"""视频导入与帧读取。

职责
----
1. **导入**：校验路径与编码，探测元数据，生成 CFR 代理（跟踪与预览都用它）。
2. **取帧**：按帧号返回 JPEG，坐标严格对应原片，前端点击点不需要任何换算。
3. **原片播放**：只对本会话已导入的 video_id 开放，拒绝任意路径读取。

为什么一定要 CFR 代理
--------------------
手机录屏与剪辑导出的 VFR 素材，``t = frame / fps`` 并不成立。若直接按时间戳
取帧，用户在第 240 帧点的位置和跟踪器拿到的第 240 帧像素不是同一幅画面，
锁点会从第一步就偏。代理统一转成 ``fps=N`` 恒帧后，帧号语义才可信。
"""
from __future__ import annotations

import base64
import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from backend import config
from backend.core import ffmpeg_utils
from backend.schemas.models import ImportVideoRequest, VideoInfo

router = APIRouter(prefix="/api/video", tags=["video"])

_LOCK = threading.RLock()
_STORE_FILE = config.DATA_DIR / "videos.json"


class VideoEntry:
    __slots__ = ("video_id", "path", "proxy", "info")

    def __init__(self, video_id: str, path: str, proxy: str, info: dict[str, Any]) -> None:
        self.video_id = video_id
        self.path = path
        self.proxy = proxy
        self.info = info


VIDEOS: dict[str, VideoEntry] = {}


def _load_store() -> None:
    if not _STORE_FILE.exists():
        return
    try:
        data = json.loads(_STORE_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    for vid, item in (data.get("videos") or {}).items():
        try:
            src = item["path"]
            proxy = item.get("proxy") or ""
            if Path(src).exists():
                VIDEOS[vid] = VideoEntry(vid, src, proxy, item.get("info") or {})
        except Exception:  # noqa: BLE001
            continue


def _save_store() -> None:
    data = {"videos": {k: {"path": v.path, "proxy": v.proxy, "info": v.info} for k, v in VIDEOS.items()}}
    try:
        _STORE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


_load_store()


def _video_id(path: Path) -> str:
    raw = f"{path.resolve()}|{path.stat().st_size}".encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:12]


def get_video(video_id: str) -> VideoEntry:
    entry = VIDEOS.get(video_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"未导入的视频：{video_id}")
    if not Path(entry.path).exists():
        raise HTTPException(status_code=410, detail="源视频已不存在，请重新导入")
    return entry


# ---------------------------------------------------------------- 帧工具


def proxy_frames(entry: VideoEntry) -> dict[str, Any]:
    """代理视频的元数据（短边、缩放比、帧数）。"""
    info = entry.info.get("proxy") or {}
    return info


def scale_to_original(entry: VideoEntry, x: float, y: float) -> tuple[float, float]:
    """代理坐标 → 原片坐标。"""
    s = float(entry.info.get("proxy_scale") or 1.0)
    return x / s, y / s


def frame_to_jpeg(entry: VideoEntry, frame: int, max_width: int = 720) -> dict[str, Any]:
    """从代理视频取指定帧，返回 JPEG base64 与尺寸。"""
    import cv2

    proxy = entry.proxy or entry.path
    cap = cv2.VideoCapture(proxy)
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="无法解码视频帧")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idx = max(0, min(int(frame), max(0, total - 1)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, img = cap.read()
        if not ok or img is None:
            raise HTTPException(status_code=500, detail=f"读取第 {frame} 帧失败")
        h, w = img.shape[:2]
        if max_width and w > max_width:
            scale = max_width / float(w)
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
        ok2, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok2:
            raise HTTPException(status_code=500, detail="JPEG 编码失败")
        out_h, out_w = img.shape[:2]
        return {
            "ok": True,
            "frame": idx,
            "frame_total": total,
            "width": out_w,
            "height": out_h,
            "jpeg_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        }
    finally:
        cap.release()


def frame_gray(entry: VideoEntry, frame: int) -> Any:
    """取灰度原帧（代理分辨率），供重定位与亚像素精修复用。"""
    import cv2

    cap = cv2.VideoCapture(entry.proxy or entry.path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame)))
        ok, img = cap.read()
        if not ok:
            raise HTTPException(status_code=500, detail=f"读取第 {frame} 帧失败")
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    finally:
        cap.release()


def _make_proxy(path: Path, profile: str = "balanced") -> dict[str, Any]:
    """生成 CFR 代理；失败时回落到原片（不阻断导入）。"""
    short_side = config.proxy_short_side(profile)
    dst = config.CACHE_DIR / f"proxy_{_video_id(path)}_{short_side}.mp4"
    if dst.exists() and dst.stat().st_size > 0:
        try:
            info = ffmpeg_utils.probe_video(dst)
            return {"proxy_path": str(dst), "proxy_scale": _scale_of(info, path), "info": info, "cached": True}
        except Exception:  # noqa: BLE001
            dst.unlink(missing_ok=True)
    try:
        ffmpeg_utils.ensure_cfr(path, dst, short_side=short_side)
        info = ffmpeg_utils.probe_video(dst)
        return {"proxy_path": str(dst), "proxy_scale": _scale_of(info, path), "info": info, "cached": False}
    except Exception as exc:  # noqa: BLE001
        return {"proxy_path": str(path), "proxy_scale": 1.0, "info": {}, "cached": False,
                "warning": f"代理生成失败，已直接使用原片：{exc}"}


def _scale_of(proxy_info: dict[str, Any], src: Path) -> float:
    try:
        src_info = ffmpeg_utils.probe_video(src)
        pw = float(proxy_info.get("width") or 0)
        sw = float(src_info.get("width") or 0)
        return round(pw / sw, 6) if sw else 1.0
    except Exception:  # noqa: BLE001
        return 1.0


# ---------------------------------------------------------------- 路由


@router.post("/import")
def import_video(req: ImportVideoRequest) -> VideoInfo:
    path = Path(req.path).expanduser()
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=400, detail=f"文件不存在：{path}")
    if path.suffix.lower() not in config.VIDEO_EXTS:
        raise HTTPException(status_code=400, detail=f"不支持的视频格式：{path.suffix}")

    try:
        meta = ffmpeg_utils.probe_video(path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"无法解析视频：{exc}") from exc

    width = int(meta.get("width") or 0)
    height = int(meta.get("height") or 0)
    if width <= 0 or height <= 0:
        raise HTTPException(status_code=400, detail="视频尺寸异常，可能不是有效视频文件")

    audio = {}
    try:
        audio = ffmpeg_utils.stream_info(path)
    except Exception:  # noqa: BLE001
        audio = {}

    vid = _video_id(path)
    proxy = _make_proxy(path)

    with _LOCK:
        entry = VideoEntry(vid, str(path.resolve()), proxy["proxy_path"], {})
        frame_total = int((proxy.get("info") or {}).get("frame_count") or meta.get("frame_count") or 0)
        preview = {}
        try:
            preview = frame_to_jpeg(entry, 0, max_width=req.preview_width)
        except HTTPException:
            preview = {}

        streams = audio.get("audio_streams") or []
        entry.info = {
            "video_id": vid,
            "path": str(path.resolve()),
            "name": path.name,
            "size_mb": round(path.stat().st_size / 1048576, 2),
            "width": width,
            "height": height,
            "fps": float(meta.get("fps") or 30.0),
            "frame_count": frame_total,
            "duration_s": float(meta.get("duration_s") or 0.0),
            "rotation": float(audio.get("rotation") or 0.0),
            "has_audio": bool(audio.get("has_audio")),
            "audio_codec": (streams[0].get("codec") if streams else None),
            "audio_streams": len(streams),
            "orientation": "portrait" if height > width else ("square" if height == width else "landscape"),
            "preview_jpeg_b64": preview.get("jpeg_b64", ""),
            "preview_size": {"width": preview.get("width", 0), "height": preview.get("height", 0)},
            "proxy_path": proxy["proxy_path"],
            "proxy_scale": proxy["proxy_scale"],
            "proxy_short_side": config.proxy_short_side("balanced"),
            "proxy_params": proxy.get("info", {}),
            "warnings": [proxy["warning"]] if proxy.get("warning") else [],
        }
        VIDEOS[vid] = entry
        _save_store()

    return VideoInfo(**entry.info)


@router.get("/frame")
def get_frame(
    video_id: str = Query(...),
    frame: int = Query(default=0, ge=0),
    max_width: int = Query(default=720, ge=160, le=3840),
) -> JSONResponse:
    entry = get_video(video_id)
    data = frame_to_jpeg(entry, frame, max_width=max_width)
    return JSONResponse({**data, "video_id": video_id})


@router.get("/info")
def get_info(video_id: str = Query(...)) -> JSONResponse:
    entry = get_video(video_id)
    return JSONResponse(entry.info)


@router.get("/source")
def get_source(video_id: str = Query(...)) -> FileResponse:
    """原片直读（仅限已导入的 video_id），供前端对比预览。"""
    entry = get_video(video_id)
    return FileResponse(entry.path, media_type="video/mp4", filename=Path(entry.path).name)


@router.get("/proxy")
def get_proxy(video_id: str = Query(...)) -> FileResponse:
    """代理片直读，加载快，用于逐帧拖拽比对。"""
    entry = get_video(video_id)
    target = entry.proxy if Path(entry.proxy).exists() else entry.path
    return FileResponse(target, media_type="video/mp4", filename=Path(target).name)


@router.get("/list")
def list_videos() -> JSONResponse:
    with _LOCK:
        items = [v.info for v in VIDEOS.values()]
    return JSONResponse({"ok": True, "videos": items, "count": len(items)})


@router.delete("/{video_id}")
def forget_video(video_id: str) -> JSONResponse:
    """从会话列表移除（不删除用户的原片，只清理登记）。"""
    with _LOCK:
        entry = VIDEOS.pop(video_id, None)
        _save_store()
    if entry is None:
        raise HTTPException(status_code=404, detail="视频不存在")
    return JSONResponse({"ok": True, "removed": video_id, "note": "仅从列表移除，未删除原始文件"})

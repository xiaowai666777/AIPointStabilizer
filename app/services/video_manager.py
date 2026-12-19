"""视频管理模块：导入、元信息探测、代理帧读取、原始帧读取。"""
from __future__ import annotations

import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Iterator

import cv2

from app.core.config import CACHE_DIR, TEMP_DIR, UPLOAD_DIR
from app.core.runtime import AppError, NotFoundError, module_logger

log = module_logger("video")

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".flv", ".webm", ".ts"}


def proxy_size(width: int, height: int, short_side: int = 480) -> tuple[int, int, float]:
    """计算代理分辨率（短边对齐 480P，不放大）。"""
    if width <= 0 or height <= 0:
        return width, height, 1.0
    scale = min(short_side / float(min(width, height)), 1.0)
    pw = max(2, int(round(width * scale)))
    ph = max(2, int(round(height * scale)))
    # H.264 友好：取偶数
    pw -= pw % 2
    ph -= ph % 2
    real = pw / float(width)
    return pw, ph, real


class VideoSource:
    """单次顺序读取器；代理帧用于分析，原始帧用于最终渲染。"""

    def __init__(self, path: Path, short_side: int = 480):
        self.path = Path(path)
        if not self.path.exists():
            raise NotFoundError(f"视频文件不存在: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise AppError(f"无法打开视频（编码不支持？）: {self.path.name}", status_code=422)
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if self.fps <= 1e-3:
            self.fps = 25.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        cap.release()
        self.proxy_w, self.proxy_h, self.scale = proxy_size(self.width, self.height, short_side)

    @property
    def codec(self) -> str:
        v = self.fourcc
        try:
            return "".join([chr((v >> (8 * i)) & 0xFF) for i in range(4)]).strip("\x00")
        except Exception:
            return "unknown"

    def info(self, video_id: str) -> dict:
        return {
            "video_id": video_id,
            "path": str(self.path),
            "name": self.path.name,
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_s": round(self.frame_count / self.fps, 2) if self.fps else 0.0,
            "size_mb": round(self.path.stat().st_size / 1024**2, 2),
            "codec": self.codec,
            "proxy_scale": round(self.scale, 6),
            "proxy_width": self.proxy_w,
            "proxy_height": self.proxy_h,
            "has_audio": True,  # 由渲染阶段 ffmpeg 探测（OpenCV 不暴露音轨信息）
        }

    # -------------------------------------------------- 帧迭代
    def iter_frames(
        self,
        start: int = 0,
        end: int | None = None,
        *,
        gray_proxy: bool = True,
        color_original: bool = False,
    ) -> Iterator[tuple[int, "cv2.Mat | None", "cv2.Mat | None"]]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise AppError(f"无法打开视频: {self.path.name}", status_code=422)
        total = self.frame_count or 10**9
        end = total if end is None else min(end, total)
        if start > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        idx = start
        try:
            while idx < end:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                gp = None
                if gray_proxy:
                    small = cv2.resize(frame, (self.proxy_w, self.proxy_h), interpolation=cv2.INTER_AREA)
                    gp = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                yield idx, gp, (frame if color_original else None)
                idx += 1
        finally:
            cap.release()

    def read_frame(self, idx: int) -> "cv2.Mat":
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise AppError("无法打开视频", status_code=422)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, idx))
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            raise AppError(f"读取第 {idx} 帧失败", status_code=422)
        return frame

    def read_gray_proxy(self, idx: int) -> "cv2.Mat":
        frame = self.read_frame(idx)
        small = cv2.resize(frame, (self.proxy_w, self.proxy_h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


class VideoManager:
    """视频登记表：id → 元信息，持久化到 workspace/uploads/index.json。"""

    def __init__(self):
        self._lock = threading.RLock()
        self._index_file = UPLOAD_DIR / "index.json"
        self._items: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        if self._index_file.exists():
            try:
                self._items = json.loads(self._index_file.read_text(encoding="utf-8"))
            except Exception:
                self._items = {}

    def _save(self) -> None:
        self._index_file.write_text(json.dumps(self._items, ensure_ascii=False, indent=2), encoding="utf-8")

    def import_path(self, path: str, copy_into_workspace: bool = False, short_side: int = 480) -> dict:
        src = Path(path)
        if not src.exists():
            raise NotFoundError(f"视频文件不存在: {path}")
        if src.suffix.lower() not in VIDEO_EXT:
            raise AppError(f"不支持的视频扩展名: {src.suffix}", status_code=422)
        if copy_into_workspace:
            dst = UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}_{src.name}"
            shutil.copy2(src, dst)
            src = dst
        vs = VideoSource(src, short_side)
        vid = "vid_" + uuid.uuid4().hex[:12]
        info = vs.info(vid)
        info["imported_at"] = time.time()
        with self._lock:
            self._items[vid] = info
            self._save()
        log.info("导入视频 %s (%dx%d, %.1ffps, %d帧)", src.name, info["width"], info["height"], info["fps"], info["frame_count"])
        return info

    def import_upload(self, filename: str, data: bytes, short_side: int = 480) -> dict:
        if not filename:
            raise AppError("缺少文件名", status_code=422)
        ext = Path(filename).suffix.lower()
        if ext not in VIDEO_EXT:
            raise AppError(f"不支持的视频扩展名: {ext}", status_code=422)
        dst = UPLOAD_DIR / f"{uuid.uuid4().hex[:12]}_{Path(filename).name}"
        dst.write_bytes(data)
        return self.import_path(str(dst), copy_into_workspace=False, short_side=short_side)

    def get(self, video_id: str) -> dict:
        with self._lock:
            if video_id not in self._items:
                raise NotFoundError(f"未知视频: {video_id}")
            return dict(self._items[video_id])

    def source(self, video_id: str, short_side: int = 480) -> VideoSource:
        return VideoSource(Path(self.get(video_id)["path"]), short_side)

    def list(self) -> list[dict]:
        with self._lock:
            return list(self._items.values())

"""视频渲染模块：按稳定计划输出原分辨率成片。

编码器策略（本机无系统 ffmpeg）：
1. 环境变量 AIPS_FFMPEG 指定的可执行文件；
2. imageio-ffmpeg 自带二进制（随依赖安装，离线可用）；
3. 项目 bin/ 目录下的 ffmpeg(.exe)；
4. 系统 PATH 中的 ffmpeg；
5. 全部缺失时回退 OpenCV VideoWriter（mp4v），保证软件仍可产出文件。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from app.core.config import PROJECT_ROOT, TEMP_DIR
from app.core.runtime import AppError, module_logger
from app.tracking.stabilization import StabilizePlan
from app.services.video_manager import VideoSource

log = module_logger("renderer")


def find_ffmpeg() -> str | None:
    env = os.environ.get("AIPS_FFMPEG")
    if env and Path(env).exists():
        return env
    try:
        import imageio_ffmpeg  # 随依赖安装，自带静态 ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:
        pass
    for cand in (PROJECT_ROOT / "bin" / "ffmpeg.exe", PROJECT_ROOT / "bin" / "ffmpeg"):
        if cand.exists():
            return str(cand)
    found = shutil.which("ffmpeg")
    return found


def ffmpeg_version(exe: str | None) -> str | None:
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-version"], capture_output=True, text=True, timeout=15, errors="replace"
        )
        first = (out.stdout or "").splitlines()
        return first[0][:120] if first else None
    except Exception:
        return None


@dataclass
class RenderConfig:
    codec: str = "libx264"
    crf: int = 18
    preset: str = "medium"
    pix_fmt: str = "yuv420p"
    keep_audio: bool = True
    backend: str = "auto"   # auto | ffmpeg | opencv


class VideoRenderer:
    def __init__(self, config: RenderConfig | None = None):
        self.cfg = config or RenderConfig()
        self.ffmpeg = find_ffmpeg()

    def describe(self) -> dict:
        ver = ffmpeg_version(self.ffmpeg)
        return {
            "ffmpeg_path": self.ffmpeg,
            "ffmpeg_version": ver,
            "available": bool(self.ffmpeg),
            "codec": self.cfg.codec,
            "fallback": "opencv-mp4v" if not self.ffmpeg else None,
        }

    # ------------------------------------------------------------------ 渲染
    def render(
        self,
        source: VideoSource,
        plan: StabilizePlan,
        out_path: Path,
        *,
        plan_start_frame: int = 0,
        progress_cb: Callable[[dict], None] | None = None,
        cancel_event: threading.Event | None = None,
        point_series: list[tuple[int, float, float]] | None = None,
    ) -> dict:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        n = plan.matrices.shape[0]
        ow, oh = plan.output_width, plan.output_height
        fps = source.fps or 25.0

        use_ffmpeg = bool(self.ffmpeg) and self.cfg.backend in ("auto", "ffmpeg")
        frames_written = 0
        started = np.datetime64("now")

        if use_ffmpeg:
            frames_written = self._render_ffmpeg(
                source, plan, out_path, plan_start_frame, progress_cb, cancel_event, ow, oh, fps, n
            )
        else:
            log.warning("未找到 ffmpeg，回退 OpenCV VideoWriter(mp4v)")
            frames_written = self._render_opencv(
                source, plan, out_path, plan_start_frame, progress_cb, cancel_event, ow, oh, fps, n
            )

        audio_ok = False
        if use_ffmpeg and self.cfg.keep_audio:
            audio_ok = self._mux_audio(source.path, out_path)

        size_mb = round(out_path.stat().st_size / 1024**2, 2) if out_path.exists() else 0.0
        elapsed = float((np.datetime64("now") - started) / np.timedelta64(1, "s"))
        return {
            "output_path": str(out_path),
            "output_width": ow,
            "output_height": oh,
            "frames": frames_written,
            "fps": round(fps, 3),
            "duration_s": round(frames_written / fps, 3) if fps else 0.0,
            "size_mb": size_mb,
            "encoder": "ffmpeg" if use_ffmpeg else "opencv-mp4v",
            "ffmpeg_path": self.ffmpeg,
            "codec": self.cfg.codec if use_ffmpeg else "mp4v",
            "crf": self.cfg.crf if use_ffmpeg else None,
            "audio": audio_ok,
            "elapsed_s": round(elapsed, 3),
            "plan_mode": plan.mode,
        }

    # ------------------------------------------------------------------ ffmpeg 管道
    def _render_ffmpeg(
        self,
        source: VideoSource,
        plan: StabilizePlan,
        out_path: Path,
        plan_start_frame: int,
        progress_cb,
        cancel_event,
        ow: int,
        oh: int,
        fps: float,
        n: int,
    ) -> int:
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{ow}x{oh}", "-r", f"{fps:.6f}", "-i", "-",
            "-an", "-c:v", self.cfg.codec, "-preset", self.cfg.preset, "-crf", str(self.cfg.crf),
            "-pix_fmt", self.cfg.pix_fmt, "-movflags", "+faststart", str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        written = 0
        try:
            for idx, _g, color in source.iter_frames(plan_start_frame, plan_start_frame + n, gray_proxy=False, color_original=True):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if color is None:
                    continue
                i = idx - plan_start_frame
                if i < 0 or i >= n:
                    continue
                frame = self._warp(color, plan, i, ow, oh)
                proc.stdin.write(frame.tobytes())
                written += 1
                if progress_cb and written % 5 == 0:
                    progress_cb({"stage": "render", "frame": idx, "frames_written": written, "total": n,
                                 "percent": round(100.0 * written / max(1, n), 2)})
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait(timeout=180)
            err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
            if proc.returncode != 0 and written > 0:
                raise AppError(f"ffmpeg 渲染失败(returncode={proc.returncode}): {err[-500:]}", status_code=500)
        if progress_cb:
            progress_cb({"stage": "render", "percent": 100.0, "frames_written": written, "total": n})
        return written

    def _render_opencv(
        self, source, plan, out_path, plan_start_frame, progress_cb, cancel_event, ow, oh, fps, n
    ) -> int:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (ow, oh))
        if not writer.isOpened():
            raise AppError("OpenCV 编码器不可用，且未找到 ffmpeg，无法导出视频", status_code=500)
        written = 0
        try:
            for idx, _g, color in source.iter_frames(plan_start_frame, plan_start_frame + n, gray_proxy=False, color_original=True):
                if cancel_event is not None and cancel_event.is_set():
                    break
                if color is None:
                    continue
                i = idx - plan_start_frame
                if i < 0 or i >= n:
                    continue
                writer.write(self._warp(color, plan, i, ow, oh))
                written += 1
                if progress_cb and written % 5 == 0:
                    progress_cb({"stage": "render", "frame": idx, "frames_written": written, "total": n,
                                 "percent": round(100.0 * written / max(1, n), 2)})
        finally:
            writer.release()
        return written

    @staticmethod
    def _warp(frame: np.ndarray, plan: StabilizePlan, i: int, ow: int, oh: int) -> np.ndarray:
        M = plan.matrices[i][:2, :].astype(np.float32)
        out = cv2.warpAffine(
            frame, M, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        return out

    # ------------------------------------------------------------------ 音频
    def _mux_audio(self, src: Path, video: Path) -> bool:
        if not self.ffmpeg:
            return False
        tmp = video.with_name(video.stem + "_mux" + video.suffix)
        cmd = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video), "-i", str(src),
            "-map", "0:v:0", "-map", "1:a:0?", "-c", "copy", "-shortest", str(tmp),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, timeout=300)
        except Exception as exc:
            log.warning("音频合并异常: %s", exc)
            return False
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(video)
            return True
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        log.info("源视频无音轨或合并失败，输出为纯视频")
        return False

    # ------------------------------------------------------------------ 预览帧
    def preview_frames(
        self,
        source: VideoSource,
        plan: StabilizePlan,
        *,
        plan_start_frame: int = 0,
        count: int = 3,
    ) -> list[dict]:
        n = plan.matrices.shape[0]
        if n <= 0:
            return []
        picks = [int(round(x)) for x in np.linspace(0, n - 1, num=min(count, n))]
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        out: list[dict] = []
        for i in picks:
            idx = plan_start_frame + i
            try:
                frame = source.read_frame(idx)
            except AppError:
                continue
            warped = self._warp(frame, plan, i, plan.output_width, plan.output_height)
            stamp = f"f{idx:06d}"
            p_out = TEMP_DIR / f"preview_{stamp}_stabilized.jpg"
            p_in = TEMP_DIR / f"preview_{stamp}_source.jpg"
            cv2.imwrite(str(p_out), warped, [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(str(p_in), frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
            out.append({"frame": idx, "source_image": str(p_in), "stabilized_image": str(p_out)})
        return out


renderer = VideoRenderer()

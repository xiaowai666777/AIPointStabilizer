"""FFmpeg / FFprobe 封装：元数据、CFR 代理、旋转烘焙、原片渲染、音轨保留。

实现复用 ``aips.ffmpeg_utils``（imageio-ffmpeg 自带 ffmpeg 二进制，编译含
libx264 / h264_nvenc / hevc_nvenc / aac），本模块只做本基线的接口收口，
并补齐 CFR 代理与旋转烘焙两个新入口。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from aips import ffmpeg_utils as _legacy

from backend import config

FFmpegError = _legacy.FFmpegError


def ffmpeg_path() -> str | None:
    return _legacy.ffmpeg_path()


def ffprobe_path() -> str | None:
    """优先用同目录 ffprobe，缺失时返回 None（元数据走 ffmpeg -i 解析）。"""
    exe = ffmpeg_path()
    if not exe:
        return None
    cand = Path(exe).with_name("ffprobe.exe" if str(exe).lower().endswith(".exe") else "ffprobe")
    if cand.exists():
        return str(cand)
    found = shutil.which("ffprobe")
    return found


def doctor() -> dict[str, Any]:
    """FFmpeg 能力快照（含编码器、版本、来源）。"""
    info = dict(_legacy.doctor())
    info.setdefault("ffprobe", ffprobe_path())
    info.setdefault("nvenc_ready", {k: bool(_safe_has(k)) for k in config.NVENC_CODECS})
    return info


def _safe_has(name: str) -> bool:
    try:
        return bool(_legacy.has_encoder(name))
    except Exception:  # noqa: BLE001
        return False


def stream_info(path: str | Path) -> dict[str, Any]:
    """视频/音轨元数据：宽高、帧率、帧数、时长、旋转、音轨清单。"""
    return _legacy.stream_info(str(path))


def probe_video(path: str | Path) -> dict[str, Any]:
    """完整视频元信息（宽高/帧率/帧数/时长/体积），走底座 PyAV 探测。"""
    from aips.pipeline import probe_video as _probe

    return _probe(str(path))


def has_audio(path: str | Path) -> bool:
    try:
        return bool(_legacy.has_audio(str(path)))
    except Exception:  # noqa: BLE001
        return False


def has_encoder(name: str) -> bool:
    return _safe_has(name)


def choose_video_encoder(prefer_hw: bool = True) -> dict[str, Any]:
    return _legacy.choose_video_encoder(prefer_hw=prefer_hw)


def probe_rotation(path: str | Path) -> float:
    """读取旋转元数据（手机竖拍素材常带 90/270）。"""
    info = stream_info(path)
    try:
        return float(info.get("rotation") or 0.0)
    except Exception:  # noqa: BLE001
        return 0.0


def ensure_cfr(
    src: str | Path,
    dst: str | Path,
    *,
    short_side: int = 480,
    fps: float | None = None,
    crf: int = 20,
    timeout: float = 900.0,
) -> dict[str, Any]:
    """生成恒定帧率（CFR）代理视频，用于帧级点选与跟踪分析。

    VFR 素材（手机录屏、剪辑导出）若不做 CFR 转换，帧号与时间轴会错位，
    导致锁点在第 N 帧的坐标与预览帧不一致。
    """
    exe = ffmpeg_path()
    if not exe:
        raise FFmpegError("FFmpeg 不可用，无法生成代理视频")
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    info = stream_info(src_p)
    w = int(info.get("video_streams", [{}])[0].get("width") or info.get("width") or 0) if info.get("video_streams") else int(info.get("width") or 0)
    h = int(info.get("video_streams", [{}])[0].get("height") or info.get("height") or 0) if info.get("video_streams") else int(info.get("height") or 0)
    target_fps = float(fps or info.get("fps") or 30.0)
    if target_fps <= 0:
        target_fps = 30.0

    vf = f"fps={target_fps:.6f}"
    if w and h and short_side:
        short = min(w, h)
        if short > short_side:
            scale = short_side / float(short)
            vf += f",scale=-2:{int(round(h * scale))}" if h <= w else f",scale={int(round(w * scale))}:-2"

    argv = [
        "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src_p),
        "-vf", vf,
        "-c:v", config.CPU_CODEC, "-preset", "veryfast", "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-an",
        str(dst_p),
    ]
    subprocess.run([exe, *argv], capture_output=True, text=True, timeout=timeout, check=False)
    if not dst_p.exists() or dst_p.stat().st_size == 0:
        raise FFmpegError(f"代理视频生成失败：{dst_p}")
    out = stream_info(dst_p)
    return {"ok": True, "path": str(dst_p), "size_mb": round(dst_p.stat().st_size / 1048576, 2), "info": out, "filter": vf}


def bake_rotation(src: str | Path, dst: str | Path, *, crf: int = 18, timeout: float = 1800.0) -> dict[str, Any]:
    """把旋转元数据烘焙进像素（避免导出后播放器旋转导致锁点偏移）。"""
    exe = ffmpeg_path()
    if not exe:
        raise FFmpegError("FFmpeg 不可用，无法烘焙旋转")
    src_p, dst_p = Path(src), Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    argv = [
        "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_p),
        "-c:v", config.CPU_CODEC, "-preset", "medium", "-crf", str(crf),
        "-c:a", "copy", str(dst_p),
    ]
    subprocess.run([exe, *argv], capture_output=True, text=True, timeout=timeout, check=False)
    if not dst_p.exists():
        raise FFmpegError(f"旋转烘焙失败：{dst_p}")
    return {"ok": True, "path": str(dst_p), "size_mb": round(dst_p.stat().st_size / 1048576, 2)}


def mux_audio(video: str | Path, audio_source: str | Path, dst: str | Path, **kwargs: Any) -> dict[str, Any]:
    """把源片音轨原样复用到渲染结果（优先 -c:a copy 无损复用）。

    仅透传底座支持的参数，多余关键字（如 ``bitrate``）静默丢弃，避免上层形态差异导致失败。
    """
    allowed = {"timeout", "bitrate", "codec", "fallback_transcode", "force"}
    clean = {k: v for k, v in kwargs.items() if k in allowed}
    try:
        return _legacy.mux_audio(str(video), str(audio_source), str(dst), **clean)
    except TypeError:
        return _legacy.mux_audio(str(video), str(audio_source), str(dst))


def extract_audio_check(path: str | Path, seconds: float = 1.0) -> dict[str, Any]:
    return _legacy.extract_audio_check(str(path), seconds=seconds)


def render_stabilized(*args: Any, **kwargs: Any) -> Any:
    """转发底座渲染入口（work/ 下写盘，不触碰 vendor）。"""
    from aips.pipeline import render_stabilized as _render

    return _render(*args, **kwargs)


def json_probe(path: str | Path) -> dict[str, Any]:
    """ffprobe 直读 JSON（有 ffprobe 时更精确，缺失则回落 ffmpeg 解析）。"""
    exe = ffprobe_path()
    if not exe:
        return {"ok": False, "reason": "ffprobe 缺失，已回落 ffmpeg -i 解析", "stream_info": stream_info(path)}
    try:
        out = subprocess.run(
            [exe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True, text=True, timeout=30, check=False,
        )
        data = json.loads(out.stdout or "{}")
        return {"ok": True, "data": data}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": str(exc), "stream_info": stream_info(path)}

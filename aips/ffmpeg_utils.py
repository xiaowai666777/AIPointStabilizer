"""FFmpeg 桥接层。

职责：
1. 定位本机可用的 ``ffmpeg`` 可执行文件（自带 vendor 目录 → imageio-ffmpeg → 系统 PATH）。
2. 读取视频/音频流信息（用 PyAV 解析容器，不依赖 ffprobe）。
3. 把原片音轨无损复用（remux）到稳定化输出上，保证「原分辨率 + 原音轨」导出。
4. 探测硬件编码器（h264_nvenc / hevc_nvenc）可用性，不可用时回退 libx264。

全部为本地调用，不发起任何网络请求，满足离线约束。
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENDOR_FFMPEG_DIR = PROJECT_ROOT / "vendor" / "ffmpeg" / "bin"


class FFmpegError(RuntimeError):
    """FFmpeg 调用失败。"""


# --------------------------------------------------------------------------
# 可执行文件定位
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def ffmpeg_path() -> str | None:
    """返回本机可用的 ffmpeg 绝对路径，找不到返回 None。"""
    env = os.environ.get("AIPS_FFMPEG", "").strip()
    if env and Path(env).is_file():
        return str(Path(env))

    for name in ("ffmpeg.exe", "ffmpeg"):
        candidate = VENDOR_FFMPEG_DIR / name
        if candidate.is_file():
            return str(candidate)

    try:  # imageio-ffmpeg 自带静态构建，断网可用
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return str(exe)
    except Exception:  # noqa: BLE001 - 未安装时静默跳过
        pass

    found = shutil.which("ffmpeg")
    return found or None


def ffmpeg_available() -> bool:
    return ffmpeg_path() is not None


def ffmpeg_source() -> str:
    """返回 ffmpeg 来源描述，用于报告与体检输出。"""
    exe = ffmpeg_path()
    if not exe:
        return "未找到"
    try:
        if Path(exe).is_relative_to(VENDOR_FFMPEG_DIR):
            return "vendor 内置"
    except AttributeError:  # Python < 3.9
        if str(VENDOR_FFMPEG_DIR) in exe:
            return "vendor 内置"
    if "imageio_ffmpeg" in exe:
        return "imageio-ffmpeg 内置"
    return "系统 PATH"


@functools.lru_cache(maxsize=1)
def ffmpeg_version() -> str:
    """返回 ffmpeg 版本号，取不到返回空串。"""
    exe = ffmpeg_path()
    if not exe:
        return ""
    try:
        out = subprocess.run(
            [exe, "-hide_banner", "-version"],
            capture_output=True,
            text=True,
            errors="ignore",
            timeout=15,
        ).stdout
        first = out.splitlines()[0] if out else ""
        return first.replace("ffmpeg version ", "").split(" Copyright")[0].strip()
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------
# 编码器能力
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def encoder_list() -> str:
    exe = ffmpeg_path()
    if not exe:
        return ""
    try:
        return subprocess.run(
            [exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            errors="ignore",
            timeout=20,
        ).stdout
    except Exception:  # noqa: BLE001
        return ""


def has_encoder(name: str) -> bool:
    return name in encoder_list()


def software_encoder() -> str:
    return "libx264" if has_encoder("libx264") else "mpeg4"


def choose_video_encoder(prefer_hw: bool = True) -> dict[str, Any]:
    """按 NVENC 优先、libx264 兜底的顺序选择编码器。

    Returns:
        ``{"encoder", "hardware", "reason"}``。
    """
    if prefer_hw and has_encoder("h264_nvenc"):
        return {"encoder": "h264_nvenc", "hardware": True, "reason": "检测到 h264_nvenc"}
    if prefer_hw and has_encoder("hevc_nvenc"):
        return {"encoder": "hevc_nvenc", "hardware": True, "reason": "检测到 hevc_nvenc"}
    return {
        "encoder": software_encoder(),
        "hardware": False,
        "reason": "不可用 NVENC，回退软件编码",
    }


# --------------------------------------------------------------------------
# 流信息探测（PyAV，无需 ffprobe）
# --------------------------------------------------------------------------
def stream_info(path: str | os.PathLike[str]) -> dict[str, Any]:
    """解析容器内的视频/音频流信息。

    Returns:
        ``{"has_audio", "audio_streams": [...], "video_streams": [...],
        "duration_s", "rotation"}``；解析失败时返回 ``{"error": ...}``。
    """
    target = Path(str(path))
    info: dict[str, Any] = {
        "has_audio": False,
        "audio_streams": [],
        "video_streams": [],
        "duration_s": 0.0,
        "rotation": 0,
        "error": None,
    }
    if not target.is_file():
        info["error"] = "文件不存在"
        return info
    try:
        import av

        with av.open(str(target)) as container:
            if container.duration:
                info["duration_s"] = round(float(container.duration) / 1_000_000, 3)
            for stream in container.streams:
                if stream.type == "audio":
                    info["audio_streams"].append(
                        {
                            "index": int(getattr(stream, "index", -1)),
                            "codec": str(getattr(stream.codec_context, "name", "") or ""),
                            "rate": int(getattr(stream, "rate", 0) or 0),
                            "channels": int(getattr(stream.codec_context, "channels", 0) or 0),
                            "bit_rate": int(getattr(stream, "bit_rate", 0) or 0),
                        }
                    )
                elif stream.type == "video":
                    info["video_streams"].append(
                        {
                            "index": int(getattr(stream, "index", -1)),
                            "codec": str(getattr(stream.codec_context, "name", "") or ""),
                            "width": int(getattr(stream.codec_context, "width", 0) or 0),
                            "height": int(getattr(stream.codec_context, "height", 0) or 0),
                        }
                    )
            try:
                raw = dict(container.streams.video[0].metadata or {})
                info["rotation"] = int(float(raw.get("rotate", 0) or 0))
            except Exception:  # noqa: BLE001 - 无视频流或元数据缺失
                info["rotation"] = 0
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"{type(exc).__name__}: {exc}"
        return info

    info["has_audio"] = bool(info["audio_streams"])
    return info


def has_audio(path: str | os.PathLike[str]) -> bool:
    return bool(stream_info(path).get("has_audio"))


# --------------------------------------------------------------------------
# 音轨复用（remux）
# --------------------------------------------------------------------------
def _run(exe: str, argv: list[str], timeout: float) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [exe, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *argv],
        capture_output=True,
        text=True,
        errors="ignore",
        timeout=timeout,
    )


def mux_audio(
    video_path: str | os.PathLike[str],
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """把 ``source_path`` 的音轨无损复用到 ``video_path``，写出 ``output_path``。

    - 源片无音轨时直接复制视频文件，``audio_muxed=False``。
    - 优先 ``-c:a copy``；容器/编码不兼容时回退 AAC 192k 转码。
    - 任何失败都保留原视频，不让任务整体崩掉。

    Returns:
        ``{"ok", "audio_muxed", "audio_codec", "fallback_transcode",
        "output", "reason"}``。
    """
    video = Path(str(video_path))
    source = Path(str(source_path))
    output = Path(str(output_path))
    result: dict[str, Any] = {
        "ok": False,
        "audio_muxed": False,
        "audio_codec": None,
        "fallback_transcode": False,
        "output": str(video),
        "reason": "",
    }

    if not video.is_file():
        result["reason"] = "稳定化视频不存在"
        return result

    exe = ffmpeg_path()
    src_info = stream_info(source) if source.is_file() else {"has_audio": False}
    if not src_info.get("has_audio"):
        result.update(
            ok=True,
            output=str(video),
            reason="原片没有音轨，输出视频不含音频",
        )
        return result

    result["audio_codec"] = (src_info.get("audio_streams") or [{}])[0].get("codec")
    if exe is None:
        result.update(output=str(video), reason="未找到 ffmpeg，无法复用原音轨")
        return result

    output.parent.mkdir(parents=True, exist_ok=True)
    temp_out = output.with_name(output.stem + ".mux.mp4")

    attempts = [
        # 首选：直接复制音轨（无损，不重编码）
        (
            "-i", str(video), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-shortest", "-movflags", "+faststart",
            str(temp_out),
        ),
        # 回退：音轨转 AAC，避免源编码不被 mp4 支持
        (
            "-i", str(video), "-i", str(source),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-shortest", "-movflags", "+faststart",
            str(temp_out),
        ),
    ]

    last_error = ""
    for index, argv in enumerate(attempts):
        try:
            proc = _run(exe, list(argv), timeout)
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {exc}"
            continue
        if proc.returncode == 0 and temp_out.is_file() and temp_out.stat().st_size > 0:
            os.replace(temp_out, output)
            result.update(
                ok=True,
                audio_muxed=True,
                fallback_transcode=bool(index == 1),
                output=str(output),
                reason="原音轨已无损复用" if index == 0 else "原音轨转 AAC 后复用",
            )
            return result
        last_error = (proc.stderr or "").strip().splitlines()[-1:] or [""]
        last_error = last_error[0] if isinstance(last_error, list) else str(last_error)

    if temp_out.exists():
        try:
            temp_out.unlink()
        except OSError:
            pass
    result.update(output=str(video), reason=f"音轨复用失败：{last_error[:200]}")
    return result


def extract_audio_check(path: str | os.PathLike[str], seconds: float = 1.0) -> dict[str, Any]:
    """自检：把前 ``seconds`` 秒音轨解成 wav，确认音频链路可用。"""
    exe = ffmpeg_path()
    target = Path(str(path))
    if exe is None or not target.is_file():
        return {"ok": False, "reason": "缺少 ffmpeg 或源文件"}
    with tempfile.TemporaryDirectory() as tmpdir:
        out = Path(tmpdir) / "probe.wav"
        argv = [
            "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-t", str(seconds), "-i", str(target), "-vn", "-ac", "1", "-ar", "16000", str(out),
        ]
        try:
            proc = subprocess.run([exe, *argv], capture_output=True, text=True, errors="ignore", timeout=60)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
        if proc.returncode != 0 or not out.is_file():
            return {"ok": False, "reason": (proc.stderr or "").strip()[:200]}
        return {"ok": True, "bytes": out.stat().st_size}


def doctor() -> dict[str, Any]:
    """环境体检片段：FFmpeg 可用性、版本、编码器与来源。"""
    return {
        "available": ffmpeg_available(),
        "path": ffmpeg_path(),
        "source": ffmpeg_source(),
        "version": ffmpeg_version(),
        "h264_nvenc": has_encoder("h264_nvenc"),
        "hevc_nvenc": has_encoder("hevc_nvenc"),
        "libx264": has_encoder("libx264"),
        "aac": has_encoder("aac"),
    }

"""求解与渲染：相机运动平滑 → 稳定变换 → 原分辨率重编码 + 原音轨复用。

调用链（全部在 vendor 只读前提下进行）::

    track_result ──run_motion──▶ solve / smoothed
    smoothed ──StabilizationPlan.build──▶ plan（border/zoom/coverage）
    plan ──render_stabilized──▶ output.mp4（无音轨）
    output.mp4 ──mux_audio(源片) ──▶ 最终成片（原音轨无损复用）

渲染默认走 ``libx264``（CPU），仅在用户显式开启且 NVENC 可用时才用硬件编码——
硬件编码在 4K 长片上会与跟踪抢显存，反而拖慢整体。
"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
from typing import Any, Callable, Sequence

from backend import config
from backend.core import ffmpeg_utils, hardware


def _parser():
    """构造与底座 CLI 同源的参数解析器（stabilize 子命令）。"""
    import argparse

    from stable.cli.stabilize import add_stabilize_parser

    parser = argparse.ArgumentParser(add_help=False, prog="aips")
    subs = parser.add_subparsers(dest="command")
    add_stabilize_parser(subs)
    return parser


def build_args(
    profile_name: str | None = None,
    *,
    border: int | str = 0,
    max_zoom: float | None = None,
    target_index: int = 0,
    target_at: str = "0.5,0.5",
    crf: int | None = None,
    codec: str = "h264",
    fill: str | None = None,
    target_lock: bool | None = None,
    quiet: bool = True,
) -> Any:
    """构造底座的 stabilize 参数命名空间（与 CLI 完全同源，避免参数漂移）。

    ``border`` 为整数时按 ``auto_zoom`` 处理；显式传 ``crop``/``auto_zoom``/
    ``transparent`` 字符串则原样使用。边缘填充模式单独走 ``fill``。
    """
    from backend.core import quality_ctrl

    prof = quality_ctrl.resolve(profile_name)
    crf_val = int(crf if crf is not None else getattr(prof, "export_crf", config.profile_crf(profile_name or "balanced")))
    zoom = float(max_zoom if max_zoom is not None else config.profile_max_zoom(profile_name or "balanced"))
    policy = border if isinstance(border, str) else "auto_zoom"
    if policy not in ("crop", "auto_zoom", "transparent"):
        policy = "auto_zoom"
    lock = bool(config.TARGET_LOCK_DEFAULT if target_lock is None else target_lock)
    fill_mode = fill or config.BORDER_MODE
    if fill_mode not in ("solid", "stretch", "mirror", "blur"):
        fill_mode = "mirror"
    argv: list[str] = [
        "stabilize",
        "-",  # video 占位：只借参数表，不做文件校验
        "--tracks", "-",
        "--out", "-",
        "--border", policy,
        "--max-zoom", f"{zoom:.4f}",
        "--codec", codec,
        "--crf", str(crf_val),
        "--fill", fill_mode,
        "--target", f"track:{int(target_index)}" if lock else "none",
        "--target-at", target_at,
    ]
    if quiet:
        argv.append("--quiet")
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf), contextlib.redirect_stdout(buf):
        return _parser().parse_args(argv)


def encode_settings(profile_name: str | None = None, *, gpu: bool = False) -> dict[str, Any]:
    """编码参数：优先 CPU 稳定路径，显式要求时才尝试 NVENC。"""
    from backend.core import quality_ctrl

    params = quality_ctrl.render_params(profile_name)
    codec_info = ffmpeg_utils.choose_video_encoder(prefer_hw=gpu)
    plan = hardware.plan_gpu(0)
    use_nvenc = bool(gpu and plan.mode == "cuda" and codec_info.get("hardware"))
    return {
        "codec": "h264" if not use_nvenc else "h264",
        "encoder": codec_info.get("encoder") if use_nvenc else config.CPU_CODEC,
        "nvenc": use_nvenc,
        "crf": params["crf"],
        "preset": params["preset"],
        "reason": codec_info.get("reason", ""),
    }


def solve_plan(
    video: Any,
    track_result: Any,
    *,
    profile_name: str | None = None,
    args: Any | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """求解相机运动并构建稳定方案。"""
    from backend.core import quality_ctrl
    from stable.cli.motion import DEFAULT_SMOOTHING, channel_report, run_motion, summarise_solve
    from stable.render.fill import BorderFill
    from stable.render.options import CropSpec, OutputResolution
    from stable.render.stabilize import StabilizationPlan

    if args is None:
        args = build_args(profile_name)
    prof = quality_ctrl.resolve(profile_name)

    def _cb(fraction: float, message: str = "") -> None:
        if progress:
            progress(float(fraction), message or f"求解 {float(fraction) * 100:.0f}%")

    solve, smoothed = run_motion(
        track_result,
        args,
        frame_size=(video.width, video.height),
        fps=float(video.fps),
        default_smoothing=DEFAULT_SMOOTHING,
        progress=_cb,
    )

    target_mode, target_index = args.target
    placement = tuple(args.target_at)
    from stable.cli.stabilize import _target_positions

    held = _target_positions(track_result, target_mode, target_index, smoothed)
    plan = StabilizationPlan.build(
        smoothed,
        source_size=(video.width, video.height),
        border=args.border,
        max_zoom=args.max_zoom,
        interpolation=args.interpolation,
        sources=None if held is None else held[None, :, :],
        placements=None if held is None else __import__("numpy").asarray([placement], dtype=__import__("numpy").float64),
        crop=CropSpec(scale=args.crop, limit_to_range=args.crop_to_range),
        fill=BorderFill(
            mode=args.fill,
            color=args.fill_color,
            blur=args.fill_blur,
            tint=args.fill_tint,
            feather=args.feather,
        ),
        coverage_range=args.frame_range if args.crop_to_range else None,
        resolution=OutputResolution(width=args.width, height=args.height),
    )
    geo = plan.geometry
    return {
        "solve": solve,
        "smoothed": smoothed,
        "plan": plan,
        "stats": {
            "summary": summarise_solve(solve).strip().splitlines(),
            "smoothing": channel_report(smoothed.settings),
            "spec": getattr(prof, "smooth", None),
            "border": geo.border,
            "border_fill": getattr(plan.fill, "mode", None),
            "output_width": int(geo.width),
            "output_height": int(geo.height),
            "zoom": round(float(geo.zoom), 4),
            "coverage": round(float(geo.coverage), 4),
            "crop_scale": round(float(geo.crop_scale), 4),
            "gaps": bool(geo.gaps),
            "clamped": bool(geo.clamped),
            "no_op": bool(plan.is_no_op),
        },
    }


def render(
    video: Any,
    plan: Any,
    output_path: str | Path,
    *,
    audio_source: str | Path | None = None,
    codec: str = "h264",
    crf: int = 20,
    frame_range: str | None = None,
    use_gpu: bool = False,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """原分辨率重编码 + 原音轨复用，返回成片信息。"""
    from stable.render.stabilize import render_stabilized

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _cb(fraction: float, message: str = "") -> None:
        if progress:
            progress(float(fraction), message)

    written = render_stabilized(
        video,
        plan,
        str(out),
        fps=float(video.fps),
        codec=codec,
        crf=int(crf),
        audio_source=str(audio_source) if audio_source else None,
        frame_range=frame_range,
        use_gpu=bool(use_gpu),
        progress=_cb,
    )
    written_path = Path(str(written))
    if not written_path.exists() or written_path.stat().st_size <= 0:
        raise RuntimeError(f"渲染结束但无有效产物：{written_path}")

    audio = {"audio_muxed": False, "reason": "源片无音轨"}
    if audio_source:
        audio = ensure_audio(written_path, audio_source)

    info = ffmpeg_utils.stream_info(written_path)
    streams = info.get("video_streams") or []
    first = streams[0] if streams else {}
    width = int(first.get("width") or info.get("width") or 0) or None
    height = int(first.get("height") or info.get("height") or 0) or None
    return {
        "ok": True,
        "path": str(written_path),
        "name": written_path.name,
        "size_mb": round(written_path.stat().st_size / 1048576, 2),
        "width": width,
        "height": height,
        "duration_s": info.get("duration_s"),
        "audio": audio,
    }


def ensure_audio(output: Path, source: str | Path) -> dict[str, Any]:
    """渲染结果缺音轨时，用源片音轨做 remux（失败再转码 aac）。"""
    try:
        if ffmpeg_utils.has_audio(output):
            return {"audio_muxed": True, "audio_codec": None, "fallback_transcode": False,
                    "reason": "渲染结果已自带音轨"}
        if not ffmpeg_utils.has_audio(source):
            return {"audio_muxed": False, "reason": "源片无音轨，跳过"}
        tmp = output.with_name(output.stem + "_mux" + output.suffix)
        res = ffmpeg_utils.mux_audio(output, source, tmp, bitrate=config.AUDIO_BITRATE)
        if res.get("ok") and tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, output)
            return dict(res)
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return dict(res or {"audio_muxed": False, "reason": "音轨复用失败"})
    except Exception as exc:  # noqa: BLE001
        return {"audio_muxed": False, "reason": f"{type(exc).__name__}: {exc}"}


def plan_summary(stats: dict[str, Any]) -> str:
    """一行可读的稳定方案摘要。"""
    if stats.get("no_op"):
        return "画面几乎无抖动，输出等同原片（不做裁剪缩放）"
    text = (
        f"裁剪 {stats.get('crop_scale', 1.0)}×，放大 {stats.get('zoom', 1.0)}×，"
        f"边缘策略 {stats.get('border', 'auto_zoom')}（{stats.get('border_fill') or config.BORDER_MODE} 填充），"
        f"有效覆盖 {float(stats.get('coverage', 0)) * 100:.1f}%"
    )
    if stats.get("clamped"):
        text += "；抖动超出最大放大上限，边缘为填充区域，建议换「强」档或缩小跟踪区间"
    return text


def estimate_cost(frames: int, width: int, height: int, profile_name: str | None = None) -> dict[str, Any]:
    """粗略耗时预估，用于前端在开始前给用户一个心理预期。"""
    params = encode_settings(profile_name)
    px = float(width * height) / (1920 * 1080)
    per_frame = 0.055 * px if (profile_name or "balanced") != "strong" else 0.085 * px
    track_s = frames * per_frame * 0.6
    render_s = frames * 0.03 * px * (2.0 if params["crf"] <= 18 else 1.0)
    return {
        "frames": int(frames),
        "track_s": round(track_s, 1),
        "render_s": round(render_s, 1),
        "total_s": round(track_s + render_s, 1),
        "encoder": params["encoder"],
        "note": "估算值，实际受磁盘与 CPU 单核性能影响",
    }

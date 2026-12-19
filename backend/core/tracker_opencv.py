"""OpenCV 跟踪器封装（默认跟踪器 ``aips_region``）。

``aips.trackers.region.RegionTrackTracker`` 是纯 CPU 区域跟踪插件：金字塔 LK
+ 模板匹配 + ORB 重定位 + ECC 精修，在 4GB VRAM 机器上作为快速档主力，
也是均衡/强力档在 CoTracker3 不可用时的兜底。

本模块只做三件事：确保插件注册、把档位选项翻译成插件参数、提供单帧/整段便捷入口。
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from aips.trackers import RegionTrackTracker, ensure_registered, tracker_options_from_profile

PLUGIN = "aips_region"


def register() -> dict[str, Any]:
    """幂等注册到 Stable 进程内注册表，返回插件名。"""
    try:
        name = ensure_registered()
        return {"ok": True, "plugin": name}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "plugin": PLUGIN, "reason": f"{type(exc).__name__}: {exc}"}


def available() -> dict[str, Any]:
    try:
        ok = bool(RegionTrackTracker.is_available())
        reason = None if ok else RegionTrackTracker.unavailable_reason()
    except Exception as exc:  # noqa: BLE001
        ok, reason = False, f"{type(exc).__name__}: {exc}"
    return {"ok": ok, "plugin": PLUGIN, "reason": reason}


def options(profile_name: str | None = None) -> dict[str, Any]:
    """档位 → 插件参数（proxy 短边、搜索半径、尺度候选等）。"""
    from backend.core import quality_ctrl

    prof = quality_ctrl.resolve(profile_name)
    try:
        return dict(tracker_options_from_profile(prof))
    except Exception:  # noqa: BLE001
        return {}


def new_tracker(profile_name: str | None = None, *, width: int = 0, height: int = 0) -> Any:
    """按档位构造插件实例（选项只在构造期生效）。"""
    register()
    import stable.trackers.registry as registry_mod

    registry = getattr(registry_mod, "registry", registry_mod)
    opts = options(profile_name)
    if width > 0 and height > 0:
        radius = int(max(3, min(14, round(min(width, height) * 0.02))))
        opts["point_radius"] = radius
        opts["point_search_radius"] = radius + 12
    try:
        return registry.create(PLUGIN, device="cpu", prepare=True, options=opts)
    except TypeError:
        return registry.create(PLUGIN, options=opts)


def track(
    video: Any,
    queries: Sequence[Any],
    *,
    profile_name: str | None = None,
    frame_range: tuple[int, int] | None = None,
    on_progress: Any = None,
) -> Any:
    """直接调用插件 ``track``（同进程，不经过底座 CLI）。

    ``frame_range`` 缺省为整段；``on_progress(fraction, message)`` 会被插件逐帧回调。
    """
    width = int(getattr(video, "width", 0) or 0)
    height = int(getattr(video, "height", 0) or 0)
    tracker = new_tracker(profile_name, width=width, height=height)

    if frame_range is None:
        total = int(getattr(video, "frame_count", 0) or 0)
        frame_range = (0, max(1, total))
    span = (int(frame_range[0]), int(frame_range[1]))

    from aips.trackers.region import noop_progress

    callback = on_progress or noop_progress
    try:
        return tracker.track(video, list(queries), span, progress=callback)
    except TypeError:
        return tracker.track(video, list(queries), span)


def scale_result(track_result: Any, factor: float) -> Any:
    """把跟踪结果整体缩放（代理坐标 → 原片坐标），保持契约对象不变。"""
    from stable.core.types import TrackResult

    factor = float(factor)
    if abs(factor - 1.0) < 1e-9:
        return track_result
    sizes = getattr(track_result, "sizes", None)
    return TrackResult(
        points=np.asarray(track_result.points, dtype=np.float32) * factor,
        confidence=np.asarray(track_result.confidence, dtype=np.float32),
        visible=np.asarray(track_result.visible, dtype=bool),
        sizes=None if sizes is None else np.asarray(sizes, dtype=np.float32) * factor,
    )


def point_from_box(box: dict[str, Any] | Sequence[float]) -> tuple[float, float]:
    """把框（x,y,w,h）或框选结果统一成中心点。"""
    if isinstance(box, dict):
        x = float(box.get("x", 0.0)); y = float(box.get("y", 0.0))
        w = float(box.get("w", 0.0)); h = float(box.get("h", 0.0))
        return x + w / 2.0, y + h / 2.0
    vals = [float(v) for v in box]
    if len(vals) >= 4:
        return vals[0] + vals[2] / 2.0, vals[1] + vals[3] / 2.0
    if len(vals) >= 2:
        return vals[0], vals[1]
    raise ValueError("框选参数不足")


def region_size(box: dict[str, Any] | Sequence[float], default: float = 48.0) -> tuple[float, float]:
    if isinstance(box, dict):
        return max(8.0, float(box.get("w") or default)), max(8.0, float(box.get("h") or default))
    vals = [float(v) for v in box]
    if len(vals) >= 4:
        return max(8.0, vals[2]), max(8.0, vals[3])
    return default, default


def smooth_path(points: np.ndarray, *, window: int = 15, strength: float = 1.0) -> np.ndarray:
    """对跟踪轨迹做平滑（移动平均 + 宽度自适应），用于求解稳定变换前的预处理。

    平滑只作用在相机运动分量上，保留用户点击点相对画面的原始落点语义：
    返回「期望点位置 - 实际点位置」作为补偿量。
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return pts
    win = int(max(3, window | 1))
    pad = win // 2
    padded = np.pad(pts, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(win, dtype=np.float64) / win
    smoothed = np.stack([np.convolve(padded[:, i], kernel, mode="valid") for i in range(pts.shape[1])], axis=1)
    return pts + (smoothed - pts) * float(np.clip(strength, 0.0, 2.0))

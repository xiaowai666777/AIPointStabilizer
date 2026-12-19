"""AIPS 自有跟踪插件包（第三批扩展点，不修改 vendor/Stable-main）。

对外只暴露两件事：
- :class:`RegionTrackTracker`：CPU 框选区域跟踪插件（name=``aips_region``）；
- :func:`ensure_registered`：把 AIPS 插件注册进 Stable 的进程内注册表，
  幂等，重复调用安全。

为什么用进程内注册而不是 entry-point：entry-point 需要改 vendor 或额外打包，
而注册表本身提供了 ``register_tracker`` 这条进程内通道（见
``stable/trackers/registry.py``），AIPS 作为上层应用在自己的启动路径上注册即可，
vendor 保持只读。
"""

from __future__ import annotations

from .region import RegionTrackTracker, tracker_options_from_profile

__all__ = ["RegionTrackTracker", "tracker_options_from_profile", "ensure_registered"]


def ensure_registered() -> str:
    """把 :class:`RegionTrackTracker` 注册进 Stable 的全局注册表。

    Returns:
        插件名（``"aips_region"``），便于调用方直接交给
        ``stable.trackers.registry.create``。
    """
    from stable.trackers.registry import registry

    registry.register(RegionTrackTracker)
    return RegionTrackTracker.name

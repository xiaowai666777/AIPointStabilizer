"""Tracking Quality Controller 包：质量档位 + 九类指标 + 七级策略 + 精校/恢复入口。

对外稳定接口（``from aips.quality import ...``）：质量档位相关符号全部转发自
:mod:`aips.quality.profiles`，第三批新增的指标与控制器分别来自
:mod:`aips.quality.metrics` 与 :mod:`aips.quality.controller`。
"""

from __future__ import annotations

from aips.quality.profiles import (
    BALANCED,
    DEFAULT_PROFILE,
    FAST,
    PROFILES,
    STRONG,
    QualityProfile,
    catalog,
    current_profile,
    resolve,
)

__all__ = [
    "BALANCED",
    "DEFAULT_PROFILE",
    "FAST",
    "PROFILES",
    "STRONG",
    "QualityProfile",
    "catalog",
    "current_profile",
    "resolve",
]

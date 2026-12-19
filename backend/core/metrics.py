"""产品层可读指标：把底座的工程口径换算成用户能看懂的结论。

底座的 `summarise_solve()` 输出的是工程视角的文本行（`solved 0/264 frames`、
`degraded frames: translation_only=264`、`residual: mean 0.000 px`），对普通用户没意义，
且「0 帧解出相似变换」并不等于稳定失败。本模块只做口径换算，不改变底座行为。
"""

from __future__ import annotations

import re
from typing import Any

_RESIDUAL_RE = re.compile(
    r"residual:\s*mean\s*(?P<mean>[0-9.]+)\s*px,\s*worst\s*(?P<worst>[0-9.]+)\s*px"
)
_DEGRADED_RE = re.compile(r"degraded frames:\s*(?P<body>.+)")
_PAIR_RE = re.compile(r"(?P<kind>[a-z_]+)=(?P<num>\d+)")


def _parse_residual(lines: list[str]) -> tuple[float | None, float | None]:
    for line in lines:
        hit = _RESIDUAL_RE.search(line or "")
        if hit:
            return float(hit.group("mean")), float(hit.group("worst"))
    return None, None


def _parse_degraded(lines: list[str]) -> dict[str, int]:
    for line in lines:
        hit = _DEGRADED_RE.search(line or "")
        if hit:
            return {m.group("kind"): int(m.group("num")) for m in _PAIR_RE.finditer(hit.group("body"))}
    return {}


def _grade(coverage: float, clamped: bool, no_op: bool, residual_mean: float | None) -> tuple[str, str]:
    """返回（等级, 结论一句话）。等级只用于展示，不参与任何计算。"""
    if no_op:
        return "无需稳定", "画面几乎无抖动，输出等同原片"
    if clamped:
        return "偏弱", "抖动幅度超出放大上限，边缘出现填充区域，建议换「强」档或缩短片段"
    if coverage >= 0.95 and (residual_mean is None or residual_mean <= 0.5):
        return "优", "抖动被有效压住，画面几乎无裁切，观感自然"
    if coverage >= 0.90:
        return "良", "抖动已压制，保留少量裁切以换取边角完整"
    if coverage >= 0.80:
        return "一般", "稳定生效，但裁切较明显，可尝试缩短跟踪区间"
    return "偏弱", "裁切幅度较大，建议换「强」档或只处理抖动最明显的片段"


def build(stats: dict[str, Any] | None, levels: dict[str, Any] | None = None,
          total_frames: int = 0) -> dict[str, Any]:
    """由求解 stats 与质量复核 levels 生成产品指标。"""
    stats = stats or {}
    lines = [str(x) for x in (stats.get("summary") or [])]
    coverage = float(stats.get("coverage") or 0.0)
    zoom = float(stats.get("zoom") or 1.0)
    crop_scale = float(stats.get("crop_scale") or coverage or 1.0)
    clamped = bool(stats.get("clamped"))
    no_op = bool(stats.get("no_op"))
    residual_mean, residual_worst = _parse_residual(lines)
    degraded = _parse_degraded(lines)

    frames = int(total_frames or 0)
    translation_ratio: float | None = None
    if frames > 0 and degraded:
        translation_ratio = round(sum(degraded.values()) / float(frames) * 100.0, 1)

    grade, verdict = _grade(coverage, clamped, no_op, residual_mean)
    notes: list[str] = []
    if clamped:
        notes.append("抖动峰值超过档位放大上限，边缘会用填充补足")
    if translation_ratio is not None and translation_ratio >= 99.0:
        notes.append("全程以平移为主（无旋转/缩放），属正常且稳定的一种跟踪形态")
    if residual_mean is not None and residual_worst is not None:
        notes.append(f"残差均值 {residual_mean:.3f}px、最大 {residual_worst:.3f}px（越小越稳）")

    return {
        "grade": grade,
        "verdict": verdict,
        "coverage_pct": round(coverage * 100.0, 2),
        "crop_pct": round((1.0 - crop_scale) * 100.0, 2),
        "zoom_pct": round((zoom - 1.0) * 100.0, 2),
        "zoom": round(zoom, 4),
        "clamped": clamped,
        "no_op": no_op,
        "translation_ratio_pct": translation_ratio,
        "residual_mean_px": residual_mean,
        "residual_worst_px": residual_worst,
        "degraded_frames": degraded,
        "levels": levels or {},
        "frames": frames,
        "notes": notes,
    }

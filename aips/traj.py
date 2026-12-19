"""跟踪轨迹净化：消除单帧突跳，让求解拿到的轨迹连续。

质量复核会用 ``switch`` / ``skipped_frame`` / ``occlusion`` 标出可疑段落，但这些
标注不改变轨迹本身的数值——轨迹在遮挡恢复或重配被拒的那一帧会**瞬间跳到新位置**。
求解层随后把这个突变当成真实相机运动做反向补偿，成片就出现肉眼可见的跳帧
（实测 93→94 帧跳 39 px @320 宽 ≈ 原片 220 px）。

本模块在**不改底座**的前提下，对 ``TrackResult`` 做纯数值净化：
找出违背局部运动连续性的突跳帧，用前后有效位置线性插值替换，并如实上报改动点，
由产品层决定是否采信（报告里可见，不静默）。
"""
from __future__ import annotations

from typing import Any

import numpy as np


def _neighbour_stats(mag: np.ndarray, idx: int, half: int = 8) -> tuple[float, float]:
    lo = max(0, idx - half)
    hi = min(len(mag), idx + half + 1)
    window = np.delete(mag[lo:hi], idx - lo) if hi - lo > 1 else mag
    if len(window) == 0:
        return 0.0, 1e-6
    med = float(np.median(window))
    mad = float(np.median(np.abs(window - med))) or 1e-6
    return med, mad


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """把布尔序列转成连续 True 段 [(start, end_inclusive), ...]。"""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def repair_jumps(
    result: Any,
    *,
    min_px: float = 8.0,
    k: float = 6.0,
    max_patch: int = 4,
) -> tuple[Any, dict[str, Any]]:
    """净化 ``TrackResult`` 中的单帧／短段突跳。

    Args:
        result: 底座的 ``TrackResult``（``points`` 形如 ``[N, T, 2]``）。
        min_px: 绝对门槛（原片像素），低于此的突变视为正常抖动，不动。
        k: 相对门槛，需超过邻域中位数 + k 倍 MAD。
        max_patch: 单次可插值的最长连续异常帧数；更长的段落判为真实运动，不插值。

    Returns:
        ``(新 TrackResult, 净化报告)``。无异常时原对象原样返回。
    """
    points = np.asarray(result.points, dtype=np.float32)
    if points.ndim != 3 or points.shape[1] < 3:
        return result, {"patched": 0, "points": [], "skipped": "轨迹过短，未处理"}

    patched_points = points.copy()
    per_point: list[dict[str, Any]] = []
    total_patched = 0

    for p in range(points.shape[0]):
        pos = points[p]  # [T, 2]
        valid = np.isfinite(pos).all(axis=1)
        if valid.sum() < 3:
            continue

        step = np.full(len(pos) - 1, np.nan, dtype=np.float64)
        for i in range(len(pos) - 1):
            if valid[i] and valid[i + 1]:
                step[i] = float(np.hypot(*(pos[i + 1] - pos[i])))
        finite = np.isfinite(step)
        if not finite.any():
            continue

        mag = np.where(finite, step, 0.0)
        flags = np.zeros(len(pos), dtype=bool)
        for i in range(len(step)):
            if not finite[i]:
                continue
            med, mad = _neighbour_stats(mag, i)
            score = (step[i] - med) / (1.4826 * mad)
            if step[i] >= min_px and score >= k:
                flags[i + 1] = True  # 突变落在"跳到的"那一帧

        patched_here: list[int] = []
        for a, b in _runs(flags):
            if b - a + 1 > max_patch:
                continue
            if a == 0 or b == len(pos) - 1:
                continue
            left, right = a - 1, b + 1
            if not (valid[left] and valid[right]):
                continue
            for j in range(a, b + 1):
                t = (j - left) / float(right - left)
                patched_points[p, j] = (
                    pos[left] * (1.0 - t) + pos[right] * t
                ).astype(np.float32)
                patched_here.append(int(j))
        if patched_here:
            total_patched += len(patched_here)
            per_point.append({
                "point": p,
                "frames": patched_here,
                "shift_px": round(
                    float(np.max([
                        np.hypot(*(points[p, j] - patched_points[p, j]))
                        for j in patched_here
                    ])), 2,
                ),
            })

    report: dict[str, Any] = {
        "patched": total_patched,
        "thresholds": {"min_px": min_px, "k": k, "max_patch": max_patch},
        "points": per_point,
    }
    if total_patched == 0:
        report["note"] = "未检测到单帧突跳，轨迹原样保留"
        return result, report

    try:
        from dataclasses import replace

        repaired = replace(result, points=patched_points)
    except Exception:  # noqa: BLE001 - 非 dataclass 时退回属性写入
        result.points = patched_points
        repaired = result
    return repaired, report

"""成片抖动量化：把"稳没稳"变成可读数字。

产品已有的 ``quality_control`` 描述的是**跟踪质量**（置信度、遮挡、重定位），
但老板真正关心的是"这条路拍下来还抖不抖"。本模块用相邻帧相位相关估计帧间
位移，再剥离低频趋势得到**高频抖动分量**，对比源片与成片给出改善幅度。

只读视频、不依赖 torch，全 CPU 可跑；默认降到 320 宽采样以保证秒级完成。
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

SAMPLE_WIDTH = 320
TREND_WINDOW = 7  # 平滑窗口（帧），用于剥离相机自身的低频运动


def _read_gray(path: str | Path, width: int = SAMPLE_WIDTH, step: int = 1) -> list[np.ndarray]:
    """把视频读成灰度 float32 帧序列（按宽度等比缩放）。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{path}")
    frames: list[np.ndarray] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                if frame.shape[1] != width:
                    scale = width / float(frame.shape[1])
                    frame = cv2.resize(
                        frame, (width, max(1, int(round(frame.shape[0] * scale)))),
                        interpolation=cv2.INTER_AREA,
                    )
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
                frames.append(gray)
            idx += 1
    finally:
        cap.release()
    return frames


def _displacements(frames: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """相邻帧位移序列（像素/帧），相位相关法。"""
    if len(frames) < 2:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    h, w = frames[0].shape[:2]
    window = cv2.createHanningWindow((w, h), cv2.CV_32F)
    dxs: list[float] = []
    dys: list[float] = []
    for prev, cur in zip(frames[:-1], frames[1:]):
        if prev.shape != cur.shape:
            cur = cv2.resize(cur, (prev.shape[1], prev.shape[0]))
        (dx, dy), _response = cv2.phaseCorrelate(prev, cur, window)
        dxs.append(float(dx))
        dys.append(float(dy))
    return np.array(dxs, dtype=np.float64), np.array(dys, dtype=np.float64)


def _detrend(series: np.ndarray, window: int = TREND_WINDOW) -> np.ndarray:
    """减去滑动均值，保留高频抖动分量。"""
    n = len(series)
    if n == 0:
        return series
    if n <= 2 or window <= 1:
        return series - series.mean()
    half = max(1, window // 2)
    trend = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        trend[i] = series[lo:hi].mean()
    return series - trend


def _stats(series: np.ndarray) -> dict[str, float]:
    if len(series) == 0:
        return {"mean_abs": 0.0, "std": 0.0, "max_abs": 0.0, "p95_abs": 0.0}
    absv = np.abs(series)
    return {
        "mean_abs": round(float(absv.mean()), 3),
        "std": round(float(series.std()), 3),
        "max_abs": round(float(absv.max()), 3),
        "p95_abs": round(float(np.percentile(absv, 95)), 3),
    }


def estimate_shake(path: str | Path, width: int = SAMPLE_WIDTH, step: int = 1) -> dict[str, Any]:
    """估计单个视频的高频抖动。"""
    frames = _read_gray(path, width=width, step=step)
    dxs, dys = _displacements(frames)
    jx = _detrend(dxs)
    jy = _detrend(dys)
    mag = np.sqrt(dxs ** 2 + dys ** 2)
    jmag = np.sqrt(jx ** 2 + jy ** 2)
    return {
        "frames": len(frames),
        "pairs": int(len(dxs)),
        "dx": _stats(jx),
        "dy": _stats(jy),
        "jitter": _stats(jmag),
        "motion": _stats(mag),
        "spikes": find_spikes(dxs, dys, step=step),
    }


def _pct(before: float, after: float) -> float | None:
    """降幅百分比（正数代表改善）。before 为 0 时无意义，返回 None。"""
    if before <= 1e-6:
        return None
    return round((before - after) / before * 100.0, 1)


def find_spikes(dxs: np.ndarray, dys: np.ndarray, step: int = 1,
                min_px: float = 2.5, k: float = 4.0) -> list[dict[str, Any]]:
    """找出相对邻域突跳的帧对。

    判据：该帧位移幅度既超过邻域中位数 + k 倍 MAD，又超过 ``min_px`` 的绝对门槛。
    纯统计阈值会在整体剧烈运动时漏报，故保留绝对值下限。
    """
    n = len(dxs)
    if n == 0:
        return []
    mag = np.sqrt(dxs ** 2 + dys ** 2)
    spikes: list[dict[str, Any]] = []
    for i in range(n):
        lo = max(0, i - 8)
        hi = min(n, i + 9)
        neighbourhood = np.delete(mag[lo:hi], i - lo) if hi - lo > 1 else mag
        if len(neighbourhood) == 0:
            continue
        med = float(np.median(neighbourhood))
        mad = float(np.median(np.abs(neighbourhood - med))) or 1e-6
        score = (float(mag[i]) - med) / (1.4826 * mad)
        if float(mag[i]) >= min_px and score >= k:
            spikes.append({
                "frame": int(i * step),
                "next_frame": int((i + 1) * step),
                "dx": round(float(dxs[i]), 2),
                "dy": round(float(dys[i]), 2),
                "mag": round(float(mag[i]), 2),
                "z": round(score, 1),
            })
    return spikes



def _stability_score(mean_jitter: float) -> int:
    """把平均抖动（像素/帧，320 宽采样）映射成 0-100 稳定分。"""
    # 经验刻度：≤0.15 很稳 / 0.35 尚可 / ≥1.2 明显抖动
    score = 100.0 * math.exp(-mean_jitter / 0.45)
    return int(max(0, min(100, round(score))))


def compare_shake(source: str | Path, output: str | Path,
                  width: int = SAMPLE_WIDTH, step: int = 1) -> dict[str, Any]:
    """对比源片与成片的高频抖动，返回可读结论。

    Args:
        source: 源片路径。
        output: 稳定化后的成片路径。
        width: 采样宽度（越小越快，320 约等于 1 像素精度）。
        step: 抽帧步长，1 为逐帧。

    Returns:
        包含 source / output / improvement / verdict 的字典。
    """
    src = estimate_shake(source, width=width, step=step)
    out = estimate_shake(output, width=width, step=step)

    src_j = src["jitter"]["mean_abs"] + src["jitter"]["std"]
    out_j = out["jitter"]["mean_abs"] + out["jitter"]["std"]
    improvement = {
        "mean_abs_pct": _pct(src["jitter"]["mean_abs"], out["jitter"]["mean_abs"]),
        "std_pct": _pct(src["jitter"]["std"], out["jitter"]["std"]),
        "max_abs_pct": _pct(src["jitter"]["max_abs"], out["jitter"]["max_abs"]),
        "combined_pct": _pct(src_j, out_j),
    }
    src_score = _stability_score(src["jitter"]["mean_abs"])
    out_score = _stability_score(out["jitter"]["mean_abs"])
    combined = improvement["combined_pct"]

    if combined is None:
        verdict = "源片几乎无抖动，无需稳定化"
    elif combined >= 30:
        verdict = f"抖动明显改善（综合降幅 {combined}%）"
    elif combined >= 10:
        verdict = f"抖动有改善（综合降幅 {combined}%）"
    elif combined >= -5:
        verdict = "抖动基本持平，可尝试更高画质档"
    else:
        verdict = (f"抖动反而变大（综合变化 {combined}%），可调整 AIPS_TARGET_SMOOTH_S"
                   "（噪声主导素材调大、真实抖动主导素材调 0）或换更强画质档扩大 max_zoom 预算")

    out_spikes = out["spikes"]
    if out_spikes:
        worst = max(out_spikes, key=lambda s: s["mag"])
        verdict += (f"；但有 {len(out_spikes)} 处画面跳变，最严重在 "
                    f"{worst['frame']}→{worst['next_frame']} 帧（{worst['mag']} px）")

    return {
        "method": "phase_correlation_detrended",
        "sample_width": width,
        "step": step,
        "trend_window": TREND_WINDOW,
        "unit": "px/frame @ 320px width",
        "source": src,
        "output": out,
        "improvement": improvement,
        "stability_score": {"source": src_score, "output": out_score},
        "jump_count": len(out_spikes),
        "verdict": verdict,
    }


if __name__ == "__main__":  # 手工自检：python -m aips.shake <源片> <成片>
    import json
    import sys

    result = compare_shake(sys.argv[1], sys.argv[2])
    print(json.dumps(result, ensure_ascii=False, indent=2))

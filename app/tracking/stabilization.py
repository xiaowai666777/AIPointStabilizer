"""严格的锁点稳定模块（Lock-Point Stabilization）。

要点（对应需求 §10）：
1. 锁定「用户点击的那一个点」，不是物体中心：变换矩阵由该点反向位移直接构造。
2. 对每帧做反向位移补偿：q = z·(p − p_t) + C，使 p_t 精确映射到固定输出位置。
3. 动态缩放以锁定点为基准（缩放中心 = 锁定点），避免缩放引入二次漂移。
4. 可见区间内 strict 模式残余运动恒为 0（不做任何额外平滑），
   平滑仅用于「不可见/低可信」区间，防止镜头跳变。
5. 无法确认目标的帧在跟踪结果中标注 low_confidence / predicted / failed，
   稳定阶段只对预测帧使用平滑路径，不影响可信帧的精确锁定。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

TRUSTED_STATUS = {"tracking", "subpixel_locked", "rematched", "relocalized"}


@dataclass
class StabilizeConfig:
    smooth_alpha: float = 0.35        # 0=强平滑 1=不平滑（仅用于低可信帧）
    max_zoom: float = 1.4
    border_mode: str = "zoom"         # zoom | crop
    lock_mode: str = "strict"         # strict | soft
    center_lock: bool = True          # 锁定点是否置于画面中心（否则保持首帧位置）
    min_output_ratio: float = 0.6     # crop 模式允许的最小输出比例


@dataclass
class StabilizePlan:
    matrices: np.ndarray              # (N,3,3) 单应形式，源(原始分辨率) → 输出
    output_width: int
    output_height: int
    mode: str
    locked_point: tuple[float, float]
    zoom_series: np.ndarray
    shift_series: np.ndarray
    trusted_mask: np.ndarray
    analysis: dict[str, Any] = field(default_factory=dict)


def _interp_nan(arr: np.ndarray) -> np.ndarray:
    """线性插值补齐 NaN（用于相机路径平滑，不改变可信帧数值）。"""
    out = arr.astype(np.float64).copy()
    n = len(out)
    if n == 0:
        return out
    idx = np.arange(n)
    good = np.isfinite(out)
    if good.all():
        return out
    if not good.any():
        return np.zeros_like(out)
    out[~good] = np.interp(idx[~good], idx[good], out[good])
    return out


def _smooth(arr: np.ndarray, alpha: float) -> np.ndarray:
    """指数平滑（alpha 越大越跟随原始路径）。仅用于低可信帧。"""
    a = float(np.clip(alpha, 0.01, 0.99))
    out = np.zeros_like(arr, dtype=np.float64)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = a * arr[i] + (1 - a) * out[i - 1]
    return out


def plan_stabilization(
    points: list[tuple[float | None, float | None]],
    statuses: list[str],
    confidences: list[float],
    width: int,
    height: int,
    cfg: StabilizeConfig,
) -> StabilizePlan:
    n = len(points)
    if n == 0:
        raise ValueError("空跟踪结果，无法规划稳定")
    px = np.array([p[0] if p[0] is not None else np.nan for p in points], dtype=np.float64)
    py = np.array([p[1] if p[1] is not None else np.nan for p in points], dtype=np.float64)
    trusted = np.array(
        [(s in TRUSTED_STATUS) and (c >= 0.5) and np.isfinite(x) and np.isfinite(y)
         for s, c, x, y in zip(statuses, confidences, px, py)],
        dtype=bool,
    )
    path_x = _interp_nan(px)
    path_y = _interp_nan(py)

    # 低可信帧使用平滑路径（可信帧完全不参与平滑，保证零残余）
    sm_x = _smooth(path_x, cfg.smooth_alpha)
    sm_y = _smooth(path_y, cfg.smooth_alpha)
    use_x = np.where(trusted, path_x, sm_x if cfg.lock_mode == "strict" else path_x)
    use_y = np.where(trusted, path_y, sm_y if cfg.lock_mode == "strict" else path_y)

    first = int(np.argmax(trusted)) if trusted.any() else 0
    lock_src = np.array([path_x[first], path_y[first]], dtype=np.float64)
    # 输出中的固定位置
    if cfg.center_lock:
        target = np.array([width / 2.0, height / 2.0], dtype=np.float64)
    else:
        target = lock_src.copy()

    shift = np.stack([target[0] - use_x, target[1] - use_y], axis=1)  # (N,2) 平移量（源像素）

    # ---- 缩放需求量：以锁定点为缩放中心，保证变换后画布被完全覆盖
    with np.errstate(divide="ignore", invalid="ignore"):
        zx = np.maximum(
            target[0] / np.maximum(use_x, 1e-6),
            (width - target[0]) / np.maximum(width - use_x, 1e-6),
        )
        zy = np.maximum(
            target[1] / np.maximum(use_y, 1e-6),
            (height - target[1]) / np.maximum(height - use_y, 1e-6),
        )
    z_need = np.clip(np.maximum(np.maximum(zx, zy), 1.0), 1.0, 50.0)

    range_x = float(np.nanmax(use_x) - np.nanmin(use_x))
    range_y = float(np.nanmax(use_y) - np.nanmin(use_y))
    out_w_crop = max(16, int(round(width - range_x)))
    out_h_crop = max(16, int(round(height - range_y)))
    crop_ok = out_w_crop >= width * cfg.min_output_ratio and out_h_crop >= height * cfg.min_output_ratio

    mode = cfg.border_mode
    if mode == "zoom" and float(np.nanmax(z_need)) > cfg.max_zoom:
        mode = "crop" if crop_ok else "zoom_clamped"

    matrices = np.zeros((n, 3, 3), dtype=np.float64)
    zoom_series = np.ones(n, dtype=np.float64)

    if mode == "crop":
        # 纯平移 + 固定裁剪：零分辨率损失、锁点误差严格为 0
        out_w, out_h = out_w_crop, out_h_crop
        mx = float(np.nanmax(shift[:, 0]))
        my = float(np.nanmax(shift[:, 1]))
        for i in range(n):
            matrices[i] = np.array(
                [[1.0, 0.0, shift[i, 0] - mx],
                 [0.0, 1.0, shift[i, 1] - my],
                 [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        out_w, out_h = width, height
        # 时间平滑的缩放系数，但不得低于覆盖需求（平滑不得造成露边）
        z_sm = _smooth(z_need, 0.25)
        zoom_series = np.maximum(z_sm, z_need)
        if mode == "zoom_clamped":
            zoom_series = np.clip(zoom_series, 1.0, cfg.max_zoom)
        zoom_series = np.clip(zoom_series, 1.0, 50.0)
        for i in range(n):
            zz = float(zoom_series[i])
            tx = target[0] - zz * use_x[i]
            ty = target[1] - zz * use_y[i]
            matrices[i] = np.array(
                [[zz, 0.0, tx],
                 [0.0, zz, ty],
                 [0.0, 0.0, 1.0]], dtype=np.float64)

    # ---- 分析指标
    res = []
    for i in range(n):
        if not trusted[i]:
            continue
        M = matrices[i]
        q = M @ np.array([path_x[i], path_y[i], 1.0])
        res.append(float(np.hypot(q[0] - target[0], q[1] - target[1])))
    res_arr = np.array(res) if res else np.array([0.0])

    applied = np.stack([
        matrices[:, 0, 2] + (matrices[:, 0, 0] - 1.0) * path_x,
        matrices[:, 1, 2] + (matrices[:, 1, 1] - 1.0) * path_y,
    ], axis=1)
    if n >= 3:
        d2 = np.diff(applied, n=2, axis=0)
        hf = float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1))))
    else:
        hf = 0.0
    d1 = np.diff(applied, axis=0) if n >= 2 else np.zeros((0, 2))
    jitter = float(np.std(d1)) if len(d1) else 0.0

    analysis = {
        "mode": mode,
        "output_size": [out_w, out_h],
        "output_ratio": round((out_w * out_h) / float(width * height), 4),
        "frames": n,
        "trusted_frames": int(trusted.sum()),
        "untrusted_frames": int(n - trusted.sum()),
        "locked_point_source": [round(float(lock_src[0]), 2), round(float(lock_src[1]), 2)],
        "locked_output_position": [round(float(target[0]), 2), round(float(target[1]), 2)],
        "residual_point_motion_px_mean": round(float(res_arr.mean()), 4),
        "residual_point_motion_px_max": round(float(res_arr.max()), 4),
        "applied_correction_jitter_px_std": round(jitter, 3),
        "applied_correction_highfreq_px_rms": round(hf, 3),
        "zoom_range": [round(float(zoom_series.min()), 4), round(float(zoom_series.max()), 4)],
        "shift_max_px": [round(float(np.max(np.abs(shift[:, 0]))), 2), round(float(np.max(np.abs(shift[:, 1]))), 2)],
    }
    return StabilizePlan(
        matrices=matrices,
        output_width=int(out_w),
        output_height=int(out_h),
        mode=mode,
        locked_point=(float(target[0]), float(target[1])),
        zoom_series=zoom_series,
        shift_series=shift,
        trusted_mask=trusted,
        analysis=analysis,
    )

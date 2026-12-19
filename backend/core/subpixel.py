"""亚像素精修：抛物线拟合 / Lucas-Kanade / ECC 三种互补手段。

用途
----
坐标量化误差是锁点稳定的主要残余抖动来源之一。跟踪器返回的是整像素位置，
在 1080p 原片上 0.5px 的量化误差经过平滑后仍会表现为 1~2px 的轻微呼吸感。
本模块在每帧跟踪结果之后做一次局部精修：

1. :func:`parabola_peak` —— 对 NCC / 响应面做二维抛物线拟合，得到闭式亚像素峰；
2. :func:`refine_lk`     —— 金字塔 LK 局部光流，吸收亚像素位移；
3. :func:`refine_ecc`    —— ECC 最大化相关系数，做仿射微调（抗局部亮度变化）。

三者都带「位移上限」保护：精修量超过 ``max_shift`` 一律拒绝，防止在周期纹理
（如网格、栏杆）上把锁点拽到相邻周期。
"""
from __future__ import annotations

from typing import Any

import numpy as np

try:  # OpenCV 由项目 venv 提供；缺失时整模块降级为纯 numpy 抛物线拟合
    import cv2  # type: ignore
except Exception:  # noqa: BLE001
    cv2 = None  # type: ignore


def _clip_patch(img: np.ndarray, cx: float, cy: float, half: int) -> tuple[np.ndarray, tuple[int, int]] | None:
    h, w = img.shape[:2]
    x0, y0 = int(round(cx)) - half, int(round(cy)) - half
    x1, y1 = x0 + 2 * half + 1, y0 + 2 * half + 1
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    return img[y0:y1, x0:x1], (x0, y0)


def parabola_peak(surface: np.ndarray, peak: tuple[int, int]) -> tuple[float, float]:
    """二维抛物线拟合求亚像素峰（对 3x3 邻域闭式求解）。"""
    y, x = int(peak[0]), int(peak[1])
    if surface.ndim != 2 or not (0 < y < surface.shape[0] - 1) or not (0 < x < surface.shape[1] - 1):
        return float(x), float(y)
    c = float(surface[y, x])
    dx_num = float(surface[y, x + 1]) - float(surface[y, x - 1])
    dx_den = 2.0 * (2.0 * c - float(surface[y, x + 1]) - float(surface[y, x - 1]))
    dy_num = float(surface[y + 1, x]) - float(surface[y - 1, x])
    dy_den = 2.0 * (2.0 * c - float(surface[y + 1, x]) - float(surface[y - 1, x]))
    ox = dx_num / dx_den if abs(dx_den) > 1e-9 else 0.0
    oy = dy_num / dy_den if abs(dy_den) > 1e-9 else 0.0
    ox = float(np.clip(ox, -0.5, 0.5))
    oy = float(np.clip(oy, -0.5, 0.5))
    return x + ox, y + oy


def refine_lk(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    point: tuple[float, float],
    *,
    half: int = 12,
    max_shift: float = 2.0,
    win: int = 21,
) -> dict[str, Any]:
    """金字塔 LK 局部精修，返回偏移量与置信度。"""
    if cv2 is None:
        return {"ok": False, "method": "lk", "reason": "OpenCV 不可用"}
    x, y = float(point[0]), float(point[1])
    got = _clip_patch(prev_gray, x, y, half + win // 2)
    if got is None:
        return {"ok": False, "method": "lk", "reason": "点位于边缘，无法取块"}
    patch_prev, _ = got
    got2 = _clip_patch(cur_gray, x, y, half + win // 2)
    if got2 is None:
        return {"ok": False, "method": "lk", "reason": "当前帧取块越界"}
    patch_cur, origin = got2
    lk = dict(winSize=(win, win), maxLevel=2,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p0 = np.array([[x - origin[0], y - origin[1]]], dtype=np.float32).reshape(-1, 1, 2)
    p1, st, err = cv2.calcOpticalFlowPyrLK(patch_prev, patch_cur, p0, None, **lk)
    if p1 is None or st is None or int(st[0, 0]) != 1:
        return {"ok": False, "method": "lk", "reason": "LK 未收敛"}
    nx = float(p1[0, 0, 0]) + origin[0]
    ny = float(p1[0, 0, 1]) + origin[1]
    dx, dy = nx - x, ny - y
    dist = float(np.hypot(dx, dy))
    if dist > max_shift:
        return {"ok": False, "method": "lk", "reason": f"位移 {dist:.2f}px 超过上限 {max_shift:.2f}px",
                "dx": dx, "dy": dy}
    return {"ok": True, "method": "lk", "x": nx, "y": ny, "dx": dx, "dy": dy,
            "score": float(np.clip(1.0 - (float(err[0, 0]) / 400.0), 0.0, 1.0))}


def refine_ecc(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    point: tuple[float, float],
    *,
    half: int = 16,
    max_shift: float = 2.0,
    iterations: int = 40,
) -> dict[str, Any]:
    """ECC 相关系数最大化微调（仅平移+旋转仿射，限制在局部块内）。"""
    if cv2 is None:
        return {"ok": False, "method": "ecc", "reason": "OpenCV 不可用"}
    x, y = float(point[0]), float(point[1])
    got = _clip_patch(prev_gray, x, y, half)
    if got is None:
        return {"ok": False, "method": "ecc", "reason": "参考块越界"}
    tmpl, origin = got
    got2 = _clip_patch(cur_gray, x, y, half + int(max_shift) + 2)
    if got2 is None:
        return {"ok": False, "method": "ecc", "reason": "当前块越界"}
    search, s_origin = got2
    warp = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iterations, 1e-5)
    try:
        score, warp = cv2.findTransformECC(tmpl, search, warp, cv2.MOTION_EUCLIDEAN, crit, None, 5)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "method": "ecc", "reason": f"ECC 失败：{exc}"}
    dx = float(warp[0, 2]); dy = float(warp[1, 2])
    dist = float(np.hypot(dx, dy))
    if dist > max_shift:
        return {"ok": False, "method": "ecc", "reason": f"ECC 位移 {dist:.2f}px 超过上限",
                "dx": dx, "dy": dy, "score": float(score)}
    # 模板中心映射到搜索窗口坐标系后再映射回全图
    cx_t = half + 0.5
    cy_t = half + 0.5
    nx = warp[0, 0] * cx_t + warp[0, 1] * cy_t + warp[0, 2] + s_origin[0]
    ny = warp[1, 0] * cx_t + warp[1, 1] * cy_t + warp[1, 2] + s_origin[1]
    return {"ok": True, "method": "ecc", "x": float(nx), "y": float(ny),
            "dx": float(nx - x), "dy": float(ny - y), "score": float(np.clip(score, 0.0, 1.0))}


def refine_point(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    point: tuple[float, float],
    *,
    half: int = 16,
    max_shift: float = 2.0,
    min_score: float = 0.55,
) -> dict[str, Any]:
    """融合精修：ECC 与 LK 都成功时取加权平均，否则取可信的那个。"""
    ecc = refine_ecc(prev_gray, cur_gray, point, half=half, max_shift=max_shift)
    lk = refine_lk(prev_gray, cur_gray, point, half=half, max_shift=max_shift)
    ok = [r for r in (ecc, lk) if r.get("ok") and float(r.get("score") or 0) >= min_score]
    if not ok:
        return {"ok": False, "method": "none", "x": float(point[0]), "y": float(point[1]),
                "dx": 0.0, "dy": 0.0, "score": 0.0,
                "detail": {"ecc": ecc.get("reason"), "lk": lk.get("reason")}}
    if len(ok) == 2:
        wsum = sum(float(r["score"]) for r in ok)
        nx = sum(float(r["x"]) * float(r["score"]) for r in ok) / wsum
        ny = sum(float(r["y"]) * float(r["score"]) for r in ok) / wsum
        score = max(float(r["score"]) for r in ok)
    else:
        nx, ny = float(ok[0]["x"]), float(ok[0]["y"])
        score = float(ok[0]["score"])
    dist = float(np.hypot(nx - point[0], ny - point[1]))
    if dist > max_shift:
        return {"ok": False, "method": "fused", "reason": f"融合位移 {dist:.2f}px 超限",
                "x": float(point[0]), "y": float(point[1]), "dx": 0.0, "dy": 0.0, "score": 0.0}
    return {"ok": True, "method": "fused", "x": nx, "y": ny,
            "dx": nx - float(point[0]), "dy": ny - float(point[1]),
            "score": score, "detail": {"ecc": ecc.get("ok"), "lk": lk.get("ok")}}


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    if cv2 is not None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame[..., :3].mean(axis=2).astype(np.uint8)


def available() -> dict[str, Any]:
    return {"opencv": cv2 is not None, "version": getattr(cv2, "__version__", None) if cv2 else None,
            "methods": ["ecc", "lk", "parabola"]}

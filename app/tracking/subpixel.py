"""亚像素校正模块。

三种相互独立的亚像素估计器 + 保守融合：
1. 模板匹配（TM_CCOEFF_NORMED + 抛物线插值）——对局部光照变化鲁棒
2. ECC 局部配准（cv2.findTransformECC，金字塔，欧氏/平移）——对纯位移最准
3. LK 光流亚像素解（金字塔 LK 本身为亚像素）

融合策略：以中位数为锚，剔除 > agree_px 的分歧候选，按相似度加权平均。
禁止把低相似度候选拉进融合（避免污染锁定点）。
"""
from __future__ import annotations

from typing import Iterable

import cv2
import numpy as np


def _parabolic(dm: float, d0: float, dp: float) -> float:
    denom = dm - 2.0 * d0 + dp
    if abs(denom) < 1e-9:
        return 0.0
    off = 0.5 * (dm - dp) / denom
    return float(np.clip(off, -1.0, 1.0))


def crop_patch(gray: np.ndarray, pt: np.ndarray, size: int) -> np.ndarray | None:
    half = size // 2
    x, y = int(round(float(pt[0]))), int(round(float(pt[1])))
    h, w = gray.shape[:2]
    if x - half < 0 or y - half < 0 or x + half + 1 > w or y + half + 1 > h:
        return None
    return gray[y - half : y + half + 1, x - half : x + half + 1]


def patch_ncc(
    gray_a: np.ndarray, gray_b: np.ndarray, pt_a: np.ndarray, pt_b: np.ndarray, size: int
) -> float | None:
    """两帧同名点周围 patch 的归一化互相关。"""
    pa = crop_patch(gray_a, pt_a, size)
    pb = crop_patch(gray_b, pt_b, size)
    if pa is None or pb is None:
        return None
    a = pa.astype(np.float32)
    b = pb.astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    na = float(np.sqrt((a * a).sum())) + 1e-6
    nb = float(np.sqrt((b * b).sum())) + 1e-6
    return float((a * b).sum() / (na * nb))


def template_refine(
    gray_prev: np.ndarray,
    gray_cur: np.ndarray,
    pt_prev: np.ndarray,
    pt_cur: np.ndarray,
    patch: int = 33,
    search: int = 14,
) -> tuple[np.ndarray, float] | None:
    """模板匹配 + 抛物线插值，返回 (亚像素点, NCC)。"""
    tpl = crop_patch(gray_prev, pt_prev, patch)
    if tpl is None:
        return None
    half = patch // 2
    h, w = gray_cur.shape[:2]
    cx, cy = int(round(float(pt_cur[0]))), int(round(float(pt_cur[1])))
    rx0 = max(0, cx - half - search)
    ry0 = max(0, cy - half - search)
    rx1 = min(w, cx + half + search + 1)
    ry1 = min(h, cy + half + search + 1)
    if rx1 - rx0 < patch or ry1 - ry0 < patch:
        return None
    roi = gray_cur[ry0:ry1, rx0:rx1]
    res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
    if res.size == 0 or not np.isfinite(res).all():
        return None
    _, max_v, _, max_loc = cv2.minMaxLoc(res)
    px, py = int(max_loc[0]), int(max_loc[1])
    dx = dy = 0.0
    if 0 < px < res.shape[1] - 1:
        dx = _parabolic(float(res[py, px - 1]), float(res[py, px]), float(res[py, px + 1]))
    if 0 < py < res.shape[0] - 1:
        dy = _parabolic(float(res[py - 1, px]), float(res[py, px]), float(res[py + 1, px]))
    cx_ref = rx0 + px + dx
    cy_ref = ry0 + py + dy
    return np.array([cx_ref, cy_ref], dtype=np.float32), float(max_v)


def ecc_refine(
    gray_prev: np.ndarray,
    gray_cur: np.ndarray,
    pt_prev: np.ndarray,
    pt_cur: np.ndarray,
    patch: int = 56,
    iters: int = 35,
    motion: int = cv2.MOTION_TRANSLATION,
    margin: int = 12,
) -> tuple[np.ndarray, float] | None:
    """ECC 局部配准，返回 (亚像素点, ECC 相关系数)。"""
    tpl = crop_patch(gray_prev, pt_prev, patch)
    if tpl is None:
        return None
    half = patch // 2
    h, w = gray_cur.shape[:2]
    cx, cy = int(round(float(pt_cur[0]))), int(round(float(pt_cur[1])))
    rx0 = cx - half - margin
    ry0 = cy - half - margin
    rx1 = cx + half + margin + 1
    ry1 = cy + half + margin + 1
    if rx0 < 0 or ry0 < 0 or rx1 > w or ry1 > h:
        return None
    roi = gray_cur[ry0:ry1, rx0:rx1]
    if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
        return None
    warp = np.eye(2, 3, dtype=np.float32)
    if motion == cv2.MOTION_TRANSLATION:
        warp[0, 2] = float(margin)
        warp[1, 2] = float(margin)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(iters), 1e-6)
    try:
        cc, warp = cv2.findTransformECC(tpl, roi, warp, motion, crit, None, 5)
    except cv2.error:
        return None
    p = warp @ np.array([half, half, 1.0], dtype=np.float32)
    pt = np.array([rx0 + p[0], ry0 + p[1]], dtype=np.float32)
    if not np.isfinite(pt).all():
        return None
    return pt, float(cc)


def corner_subpix(gray: np.ndarray, pt: np.ndarray, win: int = 3) -> np.ndarray | None:
    """cornerSubPix 精化（仅在角点附近有效，需外层门控）。"""
    pts = np.array([[pt[0], pt[1]]], dtype=np.float32).reshape(-1, 1, 2)
    try:
        cv2.cornerSubPix(
            gray,
            pts,
            (win, win),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01),
        )
    except cv2.error:
        return None
    out = pts.reshape(2)
    if not np.isfinite(out).all():
        return None
    return out.astype(np.float32)


def fuse_candidates(
    candidates: Iterable[tuple[np.ndarray, float]],
    agree_px: float = 1.0,
) -> tuple[np.ndarray | None, dict]:
    """加权中位数 + 一致性窗口融合，返回 (融合点, 融合信息)。"""
    cands = [(np.asarray(p, dtype=np.float64), float(s)) for p, s in candidates if p is not None]
    if not cands:
        return None, {"n": 0, "spread": None, "used": 0}
    pts = np.stack([c[0] for c in cands], axis=0)
    scores = np.array([c[1] for c in cands], dtype=np.float64)
    order = np.argsort(pts[:, 0])
    wsum = scores[order].sum()
    if wsum > 0:
        cum = np.cumsum(scores[order])
        med_x = pts[order][np.searchsorted(cum, wsum / 2.0)]
    else:
        med_x = np.median(pts, axis=0)
    d = np.linalg.norm(pts - med_x[None, :], axis=1)
    spread = float(d.max()) if len(d) else None
    keep = d <= max(agree_px, 1e-6)
    if not keep.any():
        keep = np.ones(len(d), dtype=bool)
    w = scores[keep] - min(0.0, float(scores[keep].min())) + 1e-3
    fused = (pts[keep] * w[:, None]).sum(axis=0) / w.sum()
    return fused.astype(np.float32), {"n": len(cands), "spread": spread, "used": int(keep.sum())}


def phase_shift(gray_a: np.ndarray, gray_b: np.ndarray) -> np.ndarray:
    """相位相关估计全局平移（用于镜头切换/抖动度量）。"""
    a = np.float32(gray_a)
    b = np.float32(gray_b)
    try:
        shift, _ = cv2.phaseCorrelate(a, b)
    except cv2.error:
        return np.zeros(2, dtype=np.float32)
    return np.array(shift, dtype=np.float32)


def histogram_diff(gray_a: np.ndarray, gray_b: np.ndarray) -> float:
    """灰度直方图差异（0~1），用于镜头切换检测。"""
    ha = cv2.calcHist([gray_a], [0], None, [64], [0, 256])
    hb = cv2.calcHist([gray_b], [0], None, [64], [0, 256])
    cv2.normalize(ha, ha, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hb, hb, 0, 1, cv2.NORM_MINMAX)
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA))

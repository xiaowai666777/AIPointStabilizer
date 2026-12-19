"""点跟踪引擎（OpenCV 金字塔 LK 光流 + 正反向误差 + RANSAC 全局运动模型）。

这是阶段一的主跟踪后端：纯 CPU、零外部依赖、断网可用。
对外接口与 AI 跟踪后端（CoTracker3 / TAPNet）保持一致，见 backends.py。
"""
from __future__ import annotations

import cv2
import numpy as np

from app.tracking.types import GlobalModel, LKStepResult, QualityParams


class LKTracker:
    def __init__(self, params: QualityParams, aux_count: int = 24):
        self.p = params
        self.aux_count = max(4, int(aux_count))
        self._crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

    # ------------------------------------------------------------------
    def detect_aux_points(
        self,
        gray: np.ndarray,
        pt: np.ndarray,
        radius: int = 120,
        min_dist: int = 10,
    ) -> np.ndarray:
        """在目标点周围提取可靠辅助点（用于全局运动估计与遮挡期推断）。"""
        h, w = gray.shape[:2]
        x0 = max(0, int(pt[0]) - radius)
        y0 = max(0, int(pt[1]) - radius)
        x1 = min(w, int(pt[0]) + radius)
        y1 = min(h, int(pt[1]) + radius)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return np.zeros((0, 2), dtype=np.float32)
        roi = gray[y0:y1, x0:x1]
        corners = cv2.goodFeaturesToTrack(
            roi,
            maxCorners=self.aux_count * 4,
            qualityLevel=0.01,
            minDistance=min_dist,
            blockSize=5,
        )
        if corners is None:
            return np.zeros((0, 2), dtype=np.float32)
        pts = corners.reshape(-1, 2) + np.array([x0, y0], dtype=np.float32)
        d = np.linalg.norm(pts - pt[None, :], axis=1)
        keep = d > 6.0
        pts = pts[keep]
        d = d[keep]
        order = np.argsort(d)
        pts = pts[order][: self.aux_count]
        return pts.astype(np.float32)

    # ------------------------------------------------------------------
    def step(
        self, gray_prev: np.ndarray, gray_cur: np.ndarray, prev_pts: np.ndarray
    ) -> LKStepResult:
        """一次前向 + 一次反向 LK，返回亚像素点、状态与正反向误差。"""
        p = self.p
        pts = np.asarray(prev_pts, dtype=np.float32).reshape(-1, 1, 2)
        if pts.shape[0] == 0:
            return LKStepResult(
                np.zeros((0, 2), np.float32), np.zeros((0,), np.uint8), np.zeros((0,), np.float32), np.zeros((0,), np.float32)
            )
        cur, st, err = cv2.calcOpticalFlowPyrLK(
            gray_prev, gray_cur, pts, None,
            winSize=(p.win_size, p.win_size),
            maxLevel=p.max_level,
            criteria=self._crit,
            flags=0,
            minEigThreshold=1e-4,
        )
        if cur is None:
            return LKStepResult(
                np.zeros((0, 2), np.float32), np.zeros((0,), np.uint8), np.zeros((0,), np.float32), np.zeros((0,), np.float32)
            )
        back, st_b, _ = cv2.calcOpticalFlowPyrLK(
            gray_cur, gray_prev, cur, None,
            winSize=(p.win_size, p.win_size),
            maxLevel=p.max_level,
            criteria=self._crit,
            flags=0,
            minEigThreshold=1e-4,
        )
        cur2 = cur.reshape(-1, 2)
        st2 = st.reshape(-1).astype(np.uint8)
        lk_err = err.reshape(-1) if err is not None else np.zeros(len(cur2), np.float32)
        if back is None:
            fb = np.full(len(cur2), 99.0, np.float32)
        else:
            fb = np.linalg.norm(back.reshape(-1, 2) - prev_pts.reshape(-1, 2), axis=1).astype(np.float32)
            st2 = (st2 & st_b.reshape(-1).astype(np.uint8)).astype(np.uint8)
        # 越界点判为失败
        h, w = gray_cur.shape[:2]
        inside = (cur2[:, 0] >= 1) & (cur2[:, 0] <= w - 2) & (cur2[:, 1] >= 1) & (cur2[:, 1] <= h - 2)
        st2 = (st2 & inside.astype(np.uint8)).astype(np.uint8)
        return LKStepResult(cur2.astype(np.float32), st2, fb, lk_err.astype(np.float32))

    # ------------------------------------------------------------------
    def global_model(
        self,
        prev_pts: np.ndarray,
        cur_pts: np.ndarray,
        status: np.ndarray,
        fb: np.ndarray,
        fb_thresh: float = 2.0,
    ) -> GlobalModel:
        """用通过 F-B 校验的辅助点做 RANSAC 相似变换，剔除异常点。"""
        n = len(prev_pts)
        valid = np.zeros(n, dtype=bool)
        if n:
            valid = (status > 0) & (fb <= fb_thresh) & np.isfinite(cur_pts).all(axis=1)
        if valid.sum() < 3:
            return GlobalModel(None, valid, int(valid.sum()), 0.0, float("inf"))
        a = prev_pts[valid].astype(np.float32)
        b = cur_pts[valid].astype(np.float32)
        M, inl = cv2.estimateAffinePartial2D(
            a, b,
            method=cv2.RANSAC,
            ransacReprojThreshold=2.5,
            maxIters=3000,
            confidence=0.995,
            refineIters=10,
        )
        if M is None or inl is None:
            return GlobalModel(None, valid, 0, 0.0, float("inf"))
        inl_mask = valid.copy()
        inl_mask[np.where(valid)[0]] = inl.reshape(-1).astype(bool)
        cnt = int(inl.sum())
        ratio = cnt / float(valid.sum()) if valid.sum() else 0.0
        # 内点重投影残差
        proj = (M[:, :2] @ a.T).T + M[:, 2]
        res = np.linalg.norm(proj - b, axis=1)
        resid = float(res[inl.reshape(-1).astype(bool)].mean()) if cnt else float("inf")
        return GlobalModel(M.astype(np.float32), inl_mask, cnt, float(ratio), resid)

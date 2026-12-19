"""跟踪恢复引擎（特征匹配 + 关键帧重定位 + 备用跟踪器）。

阶段一实现：OpenCV SIFT / ORB + RANSAC 局部特征匹配（ALIKED+LightGlue 的
等价纯本地路径，接口在 backends.py 中预留了 AI 版本）。
职责：
- 关键帧匹配（遮挡结束 / 漂移过大后重新定位目标点）
- 长期漂移修正（周期性关键帧一致性校验）
- 备用跟踪器（主跟踪器失效时独立重算异常片段）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from app.tracking import types as T
from app.tracking.subpixel import crop_patch, patch_ncc, template_refine
from app.tracking.types import QualityParams


class FeatureMatcher:
    """SIFT / ORB 提取与匹配（RANSAC 内外点分离）。"""

    def __init__(self, use_sift: bool = True, nfeatures: int = 2000):
        self.use_sift = use_sift and hasattr(cv2, "SIFT_create")
        if self.use_sift:
            self._det = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.01)
            self._norm = cv2.NORM_L2
        else:
            self._det = cv2.ORB_create(nfeatures=nfeatures)
            self._norm = cv2.NORM_HAMMING
        self._bf = cv2.BFMatcher(self._norm, crossCheck=False)

    def extract(self, gray: np.ndarray, mask: np.ndarray | None = None):
        kp, desc = self._det.detectAndCompute(gray, mask)
        if desc is None or len(kp) < 3:
            return [], None
        return kp, desc

    def match(self, desc_a, desc_b, ratio: float = 0.78, max_ratio_gap: float = 0.02):
        if desc_a is None or desc_b is None or len(desc_a) < 3 or len(desc_b) < 3:
            return []
        try:
            knn = self._bf.knnMatch(desc_a, desc_b, k=2)
        except cv2.error:
            return []
        good = []
        for pair in knn:
            if len(pair) < 2:
                continue
            m, n2 = pair
            if m.distance < ratio * n2.distance and (n2.distance - m.distance) > max_ratio_gap * n2.distance:
                good.append(m)
        return good

    def estimate_partial(self, pts_a: np.ndarray, pts_b: np.ndarray, thresh: float = 3.0):
        if len(pts_a) < 3:
            return None, None
        M, inl = cv2.estimateAffinePartial2D(
            pts_a.astype(np.float32), pts_b.astype(np.float32),
            method=cv2.RANSAC, ransacReprojThreshold=thresh, maxIters=4000, confidence=0.995,
        )
        if M is None or inl is None:
            return None, None
        return M.astype(np.float32), inl.reshape(-1).astype(bool)


@dataclass
class Keyframe:
    frame: int
    pt: np.ndarray                    # 目标点在关键帧中的坐标（代理分辨率）
    gray: np.ndarray                  # 关键帧灰度（代理分辨率）
    patch: np.ndarray | None = None   # 目标局部模板
    kp_local: list = field(default_factory=list)
    desc_local: Any = None
    kp_global: list = field(default_factory=list)
    desc_global: Any = None
    local_origin: tuple[int, int] = (0, 0)


@dataclass
class RelocalizeResult:
    ok: bool
    pt: np.ndarray | None
    score: float
    method: str
    inliers: int = 0
    details: dict[str, Any] = field(default_factory=dict)


class RecoveryEngine:
    def __init__(self, params: QualityParams, matcher: FeatureMatcher | None = None, patch: int = 33):
        self.p = params
        self.patch = patch
        self.matcher = matcher or FeatureMatcher(params.use_sift)

    # ---------------------------------------------------------------- 关键帧
    def build_keyframe(self, frame_idx: int, gray: np.ndarray, pt: np.ndarray, local_radius: int = 110) -> Keyframe:
        kf = Keyframe(frame=frame_idx, pt=np.asarray(pt, np.float32).copy(), gray=gray.copy())
        kf.patch = crop_patch(gray, pt, self.patch)
        h, w = gray.shape[:2]
        x0 = max(0, int(pt[0]) - local_radius)
        y0 = max(0, int(pt[1]) - local_radius)
        x1 = min(w, int(pt[0]) + local_radius)
        y1 = min(h, int(pt[1]) + local_radius)
        kf.local_origin = (x0, y0)
        roi = gray[y0:y1, x0:x1]
        kf.kp_local, kf.desc_local = self.matcher.extract(roi)
        small = cv2.resize(gray, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
        kf.kp_global, kf.desc_global = self.matcher.extract(small)
        kf.gray = gray.copy()
        return kf

    # ---------------------------------------------------------------- 重定位
    def relocalize(
        self,
        kf: Keyframe,
        gray_cur: np.ndarray,
        expected: np.ndarray | None,
        radius: int = 90,
        allow_global: bool = True,
    ) -> RelocalizeResult:
        """用关键帧重定位目标点；候选必须通过局部 patch 相似度与几何一致性验证。"""
        h, w = gray_cur.shape[:2]
        candidates: list[tuple[np.ndarray, float, str, int]] = []

        # 候选 1：模板匹配（局部搜索窗）
        if kf.patch is not None and kf.patch.size > 0:
            center = expected if expected is not None else kf.pt
            c = self._template_localize(kf.patch, gray_cur, center, radius)
            if c is not None:
                candidates.append((c[0], c[1], "template", 0))

        # 候选 2：局部 SIFT/ORB 匹配 + RANSAC
        if kf.desc_local is not None and len(kf.kp_local) >= 3:
            center = expected if expected is not None else kf.pt
            x0 = max(0, int(center[0]) - radius - 60)
            y0 = max(0, int(center[1]) - radius - 60)
            x1 = min(w, int(center[0]) + radius + 60)
            y1 = min(h, int(center[1]) + radius + 60)
            roi = gray_cur[y0:y1, x0:x1]
            kp2, desc2 = self.matcher.extract(roi)
            if desc2 is not None:
                good = self.matcher.match(kf.desc_local, desc2)
                if len(good) >= 4:
                    pa = np.float32([kf.kp_local[m.queryIdx].pt for m in good]) + np.array(kf.local_origin, np.float32)
                    pb = np.float32([kp2[m.trainIdx].pt for m in good]) + np.array([x0, y0], np.float32)
                    M, inl = self.matcher.estimate_partial(pa, pb, thresh=3.0)
                    if M is not None and inl is not None and inl.sum() >= 4:
                        kp_t = kf.pt
                        proj = M[:, :2] @ kp_t + M[:, 2]
                        score = float(inl.sum()) / max(1, len(good))
                        ncc_v = patch_ncc(kf.gray, gray_cur, kf.pt, proj, self.patch)
                        if ncc_v is not None and 0 <= proj[0] < w and 0 <= proj[1] < h:
                            candidates.append((proj, max(score, ncc_v), "sift_ransac", int(inl.sum())))

        # 候选 3：全局特征匹配（镜头切换 / 大位移）
        if allow_global and kf.desc_global is not None and len(kf.kp_global) >= 3:
            small = cv2.resize(gray_cur, (max(16, w // 2), max(16, h // 2)), interpolation=cv2.INTER_AREA)
            kp2, desc2 = self.matcher.extract(small)
            if desc2 is not None:
                good = self.matcher.match(kf.desc_global, desc2)
                if len(good) >= 6:
                    pa = np.float32([kf.kp_global[m.queryIdx].pt for m in good])
                    pb = np.float32([kp2[m.trainIdx].pt for m in good])
                    M, inl = self.matcher.estimate_partial(pa, pb, thresh=4.0)
                    if M is not None and inl is not None and inl.sum() >= 6:
                        proj = M[:, :2] @ kf.pt + M[:, 2]
                        ncc_v = patch_ncc(kf.gray, gray_cur, kf.pt, proj, self.patch)
                        if ncc_v is not None and 0 <= proj[0] < w and 0 <= proj[1] < h:
                            candidates.append((proj, max(float(inl.sum()) / max(1, len(good)), ncc_v), "global_sift", int(inl.sum())))

        if not candidates:
            return RelocalizeResult(False, None, 0.0, "none")

        # 验证：按 NCC 排序，必须超过相似度下限才接受（禁止盲信几何外推）
        scored = []
        for pt, score, method, inl in candidates:
            ncc_v = patch_ncc(kf.gray, gray_cur, kf.pt, pt, self.patch)
            if ncc_v is None:
                continue
            scored.append((ncc_v, score, method, inl, pt))
        if not scored:
            return RelocalizeResult(False, None, 0.0, "none")
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        ncc_best, score_best, method_best, inl_best, pt_best = scored[0]
        ok = ncc_best >= max(self.p.ncc_bad, 0.45)
        return RelocalizeResult(
            ok,
            pt_best if ok else None,
            float(ncc_best),
            method_best,
            int(inl_best),
            {"ncc": round(float(ncc_best), 4), "candidates": len(scored)},
        )

    # ---------------------------------------------------------------- 模板定位
    def _template_localize(
        self, patch: np.ndarray, gray_cur: np.ndarray, center: np.ndarray, radius: int
    ) -> tuple[np.ndarray, float] | None:
        h, w = gray_cur.shape[:2]
        half = patch.shape[0] // 2
        cx, cy = int(round(float(center[0]))), int(round(float(center[1])))
        rx0 = max(0, cx - half - radius)
        ry0 = max(0, cy - half - radius)
        rx1 = min(w, cx + half + radius + 1)
        ry1 = min(h, cy + half + radius + 1)
        if rx1 - rx0 < patch.shape[1] or ry1 - ry0 < patch.shape[0]:
            return None
        roi = gray_cur[ry0:ry1, rx0:rx1]
        res = cv2.matchTemplate(roi, patch, cv2.TM_CCOEFF_NORMED)
        _, max_v, _, max_loc = cv2.minMaxLoc(res)
        pt = np.array([rx0 + max_loc[0] + half, ry0 + max_loc[1] + half], np.float32)
        return pt, float(max_v)

    # ---------------------------------------------------------------- 备用跟踪器
    def fallback_segment(
        self,
        frames: list[np.ndarray],
        frame_base: int,
        start_pt: np.ndarray,
        patch: np.ndarray,
        search: int = 30,
        refresh_every: int = 6,
    ) -> tuple[np.ndarray | None, list[dict]]:
        """备用跟踪器：从异常片段起点用模板匹配独立重算整段（不依赖 LK 状态）。

        frames[0] 必须是「最后可信帧」，返回该片段末端的点估计与逐帧诊断。
        """
        if not frames:
            return None, []
        pt = np.asarray(start_pt, np.float32).copy()
        tpl = np.asarray(patch, np.float32).copy()
        diag: list[dict] = []
        r0 = self._template_localize(tpl, frames[0], pt, radius=max(10, search // 2))
        if r0 is None:
            return None, [{"f": frame_base, "ncc": None}]
        pt = r0[0]
        diag.append({"f": frame_base, "ncc": round(float(r0[1]), 4)})
        for i in range(1, len(frames)):
            r = self._template_localize(tpl, frames[i], pt, radius=search)
            if r is None:
                diag.append({"f": frame_base + i, "ncc": None})
                return None, diag
            pt, ncc = r
            diag.append({"f": frame_base + i, "ncc": round(float(ncc), 4)})
            if ncc < max(self.p.ncc_bad, 0.40):
                return None, diag
            if refresh_every and i % refresh_every == 0:
                p = crop_patch(frames[i], pt, tpl.shape[0])
                if p is not None:
                    tpl = p.astype(np.float32)
        return pt, diag

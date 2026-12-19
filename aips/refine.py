"""精校引擎：把「大致对」的跟踪坐标修成「像素级对」。

六件套全部是 OpenCV 原生能力，CPU 上单帧耗时在毫秒量级：

1. **金字塔 LK 光流**：参考帧 patch 上的角点跟踪到当前帧，再做反向校验；
2. **亚像素局部配准**：对相关面峰位做二次曲面拟合，得到亚像素位移；
3. **ECC 配准**：``findTransformECC`` 在参考模板与当前窗口之间求欧氏/平移变换；
4. **模板匹配**：``TM_CCOEFF_NORMED`` 粗定位，负责把搜索范围拉回可控区间；
5. **正反向误差**：LK 前后向位移差的中位数，用来给 LK 候选打可信度折扣；
6. **RANSAC**：特征点匹配经 ``estimateAffinePartial2D`` 剔除离群后求平移。

每个候选都会用「参考模板 ↔ 候选位置处窗口」的归一化相关再验证一遍，
分数最高的候选胜出（相近的候选按权重融合），因此不存在「某一种方法算错
却没人发现」的情况。红线：本模块只输出修正量，不写入任何坐标。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from aips.quality.metrics import ProxyGeometry, patch_at, subpixel_peak


@dataclass
class RefineCandidate:
    """一个候选修正（位移相对参考帧中心，单位：代理像素）。"""

    method: str
    center: np.ndarray
    dx: float
    dy: float
    score: float
    weight: float
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "dx": round(float(self.dx), 4),
            "dy": round(float(self.dy), 4),
            "score": round(float(self.score), 4),
            "weight": round(float(self.weight), 3),
            "note": self.note,
        }


@dataclass
class RefineResult:
    """精校结果。``ok=False`` 时 ``center`` 为 ``None``，调用方应保持原坐标。"""

    ok: bool
    center: np.ndarray | None = None
    dx: float = 0.0
    dy: float = 0.0
    method: str = "none"
    score: float = 0.0
    rounds: int = 0
    reason: str = ""
    candidates: list[RefineCandidate] = field(default_factory=list)

    @property
    def shift(self) -> float:
        return float(math.hypot(self.dx, self.dy))

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "method": self.method,
            "dx": round(float(self.dx), 4),
            "dy": round(float(self.dy), 4),
            "shift": round(self.shift, 4),
            "score": round(float(self.score), 4),
            "rounds": int(self.rounds),
            "reason": self.reason,
            "candidates": [item.as_dict() for item in self.candidates],
        }


class Refiner:
    """基于参考帧模板的多方法精校器（无状态复用，内部只缓存最近几个参考模板）。"""

    def __init__(
        self,
        geometry: ProxyGeometry,
        gray: Callable[[int], np.ndarray],
        options: dict[str, Any] | None = None,
    ) -> None:
        import cv2

        self.cv2 = cv2
        self.geometry = geometry
        self.gray = gray
        opts = dict(options or {})
        self.subpixel_rounds = max(1, int(opts.get("subpixel_rounds", 2)))
        self.ecc_enabled = bool(opts.get("ecc_enabled", True))
        self.multiscale = bool(opts.get("multiscale", False))
        self.min_score = float(opts.get("min_score", 0.30))
        self.max_shift_ratio = float(opts.get("max_shift_ratio", 3.0))
        self.lk_corners = int(opts.get("lk_corners", 160))
        self.feature_backend = "sift" if hasattr(cv2, "SIFT_create") else "orb"
        self._detector = (
            cv2.SIFT_create(nfeatures=600)
            if self.feature_backend == "sift"
            else cv2.ORB_create(nfeatures=600)
        )
        self._cache: dict[tuple[int, float, float, float], dict[str, Any]] = {}
        self.calls = 0
        self.successes = 0
        self.total_shift = 0.0
        self.max_shift = 0.0

    # -- 参考模板 --------------------------------------------------------
    def _reference(
        self, ref_frame: int, ref_center: Sequence[float], size: Sequence[float] | None
    ) -> dict[str, Any]:
        center = np.asarray(ref_center, dtype=np.float64)
        half = self._half(size)
        key = (
            int(ref_frame),
            round(float(center[0]), 2),
            round(float(center[1]), 2),
            float(half),
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        image = self.gray(int(ref_frame))
        patch, origin = patch_at(image, center, half)
        reference: dict[str, Any] = {
            "frame": int(ref_frame),
            "center": center,
            "half": int(half),
            "patch": patch,
            "origin": origin,
            "keypoints": None,
            "descriptors": None,
        }
        if patch is not None and self._detector is not None:
            bgr = self.cv2.cvtColor(patch, self.cv2.COLOR_GRAY2BGR)
            keypoints, descriptors = self._detector.detectAndCompute(bgr, None)
            reference["keypoints"] = keypoints
            reference["descriptors"] = descriptors
        if len(self._cache) >= 6:
            self._cache.clear()
        self._cache[key] = reference
        return reference

    def _half(self, size: Sequence[float] | None) -> int:
        if size is not None:
            values = [float(v) for v in np.asarray(size, dtype=np.float64).reshape(-1) if np.isfinite(v)]
            if values:
                return int(max(10, min(80, max(values) * 0.5 + 6)))
        return 24

    # -- 验证 ------------------------------------------------------------
    def _verify(self, image: np.ndarray, center: np.ndarray, reference: dict[str, Any]) -> float:
        """候选位置处窗口与参考模板的归一化相关（0-1，可为负则归零）。"""
        patch = reference["patch"]
        if patch is None:
            return 0.0
        if image.shape[0] < patch.shape[0] or image.shape[1] < patch.shape[1]:
            return 0.0
        window, _ = patch_at(image, center, max(patch.shape[1], patch.shape[0]) // 2)
        if window is None:
            return 0.0
        if window.shape[:2] != patch.shape[:2]:
            window = self.cv2.resize(window, (patch.shape[1], patch.shape[0]))
        surface = self.cv2.matchTemplate(np.ascontiguousarray(window), patch, self.cv2.TM_CCOEFF_NORMED)
        value = float(surface[0, 0]) if surface.size else 0.0
        return float(max(0.0, min(1.0, value)))

    # -- 六件套候选 ------------------------------------------------------
    def _template_candidates(
        self, image: np.ndarray, reference: dict[str, Any], expect: np.ndarray
    ) -> list[RefineCandidate]:
        cv2 = self.cv2
        patch = reference["patch"]
        if patch is None:
            return []
        half = int(reference["half"])
        out: list[RefineCandidate] = []
        for label, half_scale in (("template-coarse", 3.2), ("template-subpixel", 1.6)):
            search_half = int(max(half + 6, half * half_scale))
            window, origin = patch_at(image, expect, search_half)
            if window is None or window.shape[0] < patch.shape[0] or window.shape[1] < patch.shape[1]:
                continue
            surface = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
            if surface.size == 0:
                continue
            _, value, _, location = cv2.minMaxLoc(surface)
            peak = subpixel_peak(surface, location)
            estimate = origin + peak + np.array([patch.shape[1] * 0.5, patch.shape[0] * 0.5])
            score = self._verify(image, estimate, reference)
            out.append(
                RefineCandidate(
                    method=label,
                    center=estimate,
                    dx=float(estimate[0] - reference["center"][0]),
                    dy=float(estimate[1] - reference["center"][1]),
                    score=score,
                    weight=max(0.15, float(value)) * (1.0 if label.endswith("subpixel") else 0.8),
                    note=f"峰值相关 {float(value):.3f}",
                )
            )
        return out

    def _ecc_candidate(
        self, image: np.ndarray, reference: dict[str, Any], seed: np.ndarray
    ) -> RefineCandidate | None:
        if not self.ecc_enabled:
            return None
        cv2 = self.cv2
        patch = reference["patch"]
        if patch is None:
            return None
        half = int(reference["half"])
        window, _ = patch_at(image, seed, max(patch.shape[1], patch.shape[0]) // 2)
        if window is None:
            return None
        window = cv2.resize(window, (patch.shape[1], patch.shape[0]))
        template = np.ascontiguousarray(patch.astype(np.float32))
        current = np.ascontiguousarray(window.astype(np.float32))
        warp = np.eye(2, 3, dtype=np.float32)
        motion = cv2.MOTION_EUCLIDEAN if not self.multiscale else cv2.MOTION_EUCLIDEAN
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        try:
            cc, warp = cv2.findTransformECC(template, current, warp, motion, criteria, None, 5)
        except cv2.error:
            return None
        tx, ty = float(warp[0, 2]), float(warp[1, 2])
        # ECC 的位移符号取决于 warp 方向，两个方向都验证一次，取与模板更吻合的那个
        options = [seed + np.array([tx, ty]), seed - np.array([tx, ty])]
        best = max(options, key=lambda point: self._verify(image, point, reference))
        score = self._verify(image, best, reference)
        return RefineCandidate(
            method="ecc",
            center=best,
            dx=float(best[0] - reference["center"][0]),
            dy=float(best[1] - reference["center"][1]),
            score=score,
            weight=max(0.1, min(1.0, abs(float(cc)))) * 0.95,
            note=f"ECC 相关 {float(cc):.4f}",
        )

    def _lk_candidate(
        self,
        image: np.ndarray,
        reference_image: np.ndarray,
        reference: dict[str, Any],
    ) -> RefineCandidate | None:
        cv2 = self.cv2
        patch = reference["patch"]
        if patch is None:
            return None
        corners = cv2.goodFeaturesToTrack(
            patch, maxCorners=self.lk_corners, qualityLevel=0.01, minDistance=4, blockSize=7
        )
        if corners is None or len(corners) < 8:
            return None
        # goodFeaturesToTrack 给的是 patch 内坐标，加上窗口原点即整帧坐标
        points = (corners.reshape(-1, 2) + reference["origin"]).reshape(-1, 1, 2).astype(np.float32)
        total = len(points)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        forward, status_f, _ = cv2.calcOpticalFlowPyrLK(
            reference_image, image, points, None, winSize=(21, 21), maxLevel=3, criteria=criteria
        )
        if forward is None:
            return None
        backward, status_b, _ = cv2.calcOpticalFlowPyrLK(
            image, reference_image, forward, None, winSize=(21, 21), maxLevel=3, criteria=criteria
        )
        if backward is None:
            return None
        valid = (status_f.reshape(-1) == 1) & (status_b.reshape(-1) == 1)
        if int(valid.sum()) < 6:
            return None
        fb_error = np.linalg.norm(
            (points.reshape(-1, 2) - backward.reshape(-1, 2))[valid], axis=1
        )
        median_fb = float(np.median(fb_error))
        keep = fb_error <= max(1.0, median_fb * 2.0)
        displacements = (forward.reshape(-1, 2) - points.reshape(-1, 2))[valid][keep]
        if len(displacements) < 4:
            return None
        shift = np.median(displacements, axis=0)
        estimate = reference["center"] + shift
        score = self._verify(image, estimate, reference)
        ratio = _clip01(len(displacements) / max(1.0, float(total)))
        return RefineCandidate(
            method="lk-pyramid",
            center=estimate,
            dx=float(shift[0]),
            dy=float(shift[1]),
            score=score,
            weight=_clip01(1.0 - median_fb / 4.0) * (0.6 + 0.4 * ratio),
            note=f"内点 {len(displacements)} 个，正反向误差 {median_fb:.3f}px",
        )

    def _feature_candidate(
        self, image: np.ndarray, reference: dict[str, Any]
    ) -> RefineCandidate | None:
        cv2 = self.cv2
        descriptors = reference.get("descriptors")
        keypoints = reference.get("keypoints")
        if descriptors is None or keypoints is None or len(keypoints) < 6:
            return None
        patch = reference["patch"]
        half = int(reference["half"])
        window, origin = patch_at(image, reference["center"], int(max(half + 8, half * 2.6)))
        if window is None:
            return None
        bgr = cv2.cvtColor(window, cv2.COLOR_GRAY2BGR)
        cur_keypoints, cur_descriptors = self._detector.detectAndCompute(bgr, None)
        if cur_descriptors is None or len(cur_keypoints) < 6:
            return None
        norm = cv2.NORM_L2 if self.feature_backend == "sift" else cv2.NORM_HAMMING
        matcher = cv2.BFMatcher(norm)
        try:
            raw = matcher.knnMatch(descriptors, cur_descriptors, k=2)
        except cv2.error:
            return None
        ratio = 0.75 if self.feature_backend == "sift" else 0.78
        good = [pair[0] for pair in raw if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
        if len(good) < 6:
            return None
        src = np.float32([keypoints[m.queryIdx].pt for m in good])
        dst = np.float32([cur_keypoints[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.995
        )
        if matrix is None:
            return None
        inlier_count = int(inliers.sum()) if inliers is not None else 0
        if inlier_count < 5:
            return None
        anchor = np.array(
            [patch.shape[1] * 0.5, patch.shape[0] * 0.5, 1.0], dtype=np.float64
        )
        mapped = matrix @ anchor
        estimate = np.asarray(mapped[:2], dtype=np.float64) + origin
        score = self._verify(image, estimate, reference)
        ratio_inliers = _clip01(inlier_count / max(1.0, float(len(good))))
        return RefineCandidate(
            method=f"feature-ransac-{self.feature_backend}",
            center=estimate,
            dx=float(estimate[0] - reference["center"][0]),
            dy=float(estimate[1] - reference["center"][1]),
            score=score,
            weight=_clip01(ratio_inliers) * min(1.0, inlier_count / 20.0),
            note=f"匹配 {len(good)} 个，RANSAC 内点 {inlier_count} 个",
        )

    # -- 主入口 ----------------------------------------------------------
    def refine(
        self,
        frame: int,
        ref_frame: int,
        ref_center: Sequence[float],
        size: Sequence[float] | None = None,
        expect_center: Sequence[float] | None = None,
        shift_limit_px: float | None = None,
    ) -> RefineResult:
        """在当前帧上把 ``ref_center`` 精校到亚像素级。

        Args:
            frame: 目标帧。
            ref_frame: 可信参考帧（通常是关键帧）。
            ref_center: 参考帧上的中心（代理坐标）。
            size: 框尺寸，用于估计模板大小；点跟踪时可为 ``None``。
            expect_center: 当前跟踪给出的中心，用来限定搜索窗并减少歧义。
            shift_limit_px: 覆盖默认修正量上限。上层检测到「坐标停滞」时会放宽到
                半个背景周期以内做重新捕获；常规精修保持默认的紧上限，避免被周期
                纹理拽走（历史现象：40px 上限会把点拽到 24px 周期的网格上）。
        """
        self.calls += 1
        frame = int(frame)
        ref_frame = int(ref_frame)
        if frame == ref_frame:
            center = np.asarray(ref_center, dtype=np.float64)
            return RefineResult(ok=True, center=center, method="identity", score=1.0, rounds=0)
        reference = self._reference(ref_frame, ref_center, size)
        if reference["patch"] is None:
            return RefineResult(ok=False, reason="参考帧区域过小或越界，无法建立精校模板")
        expect = np.asarray(
            expect_center if expect_center is not None else ref_center, dtype=np.float64
        )
        image = self.gray(frame)
        reference_image = self.gray(ref_frame)

        candidates: list[RefineCandidate] = []
        candidates.extend(self._template_candidates(image, reference, expect))
        seed = max(candidates, key=lambda item: item.score).center if candidates else expect
        ecc = self._ecc_candidate(image, reference, seed)
        if ecc is not None:
            candidates.append(ecc)
        lk = self._lk_candidate(image, reference_image, reference)
        if lk is not None:
            candidates.append(lk)
        feature = self._feature_candidate(image, reference)
        if feature is not None:
            candidates.append(feature)

        finite = [item for item in candidates if np.all(np.isfinite(item.center))]
        if not finite:
            return RefineResult(
                ok=False, reason="六种方法均未给出有效候选", candidates=candidates
            )

        best = max(finite, key=lambda item: (item.score, item.weight))
        if best.score < self.min_score:
            return RefineResult(
                ok=False,
                method=best.method,
                score=best.score,
                reason=f"最佳候选相关仅 {best.score:.3f}，低于阈值 {self.min_score:.2f}",
                candidates=candidates,
            )
        # 亚像素精修的物理上限：只吃「轻微漂移」，大位移必须交给上层重配关键帧。
        # 旧逻辑 max(12.0, half*ratio) 在 48x40 框上会放出 40px 修正量，实测把锁定点
        # 拽到 24px 周期的背景网格上（真值验收 err 从 0.8px 恶化到 10px 量级）。
        max_shift = min(
            max(2.5, float(reference["half"]) * 0.18),
            max(2.5, float(reference["half"]) * self.max_shift_ratio),
        )
        if shift_limit_px is not None:
            # 停滞重新捕获：上限放宽，但仍封在传入值以内（调用方按「半个纹理周期」估）。
            max_shift = max(max_shift, min(float(shift_limit_px), max(2.5, float(reference["half"]) * self.max_shift_ratio)))
        if math.hypot(best.dx, best.dy) > max_shift:
            return RefineResult(
                ok=False,
                method=best.method,
                score=best.score,
                reason=f"修正量 {math.hypot(best.dx, best.dy):.1f}px 超出上限 {max_shift:.1f}px",
                candidates=candidates,
            )

        # 相近候选按权重融合，进一步压掉单方法抖动
        near = [item for item in finite if np.linalg.norm(item.center - best.center) <= 2.0]
        weights = np.array([max(1e-3, item.weight) for item in near], dtype=np.float64)
        centers = np.array([item.center for item in near], dtype=np.float64)
        fused = (centers * weights[:, None]).sum(axis=0) / weights.sum()

        rounds = 0
        for _ in range(max(0, self.subpixel_rounds - 1)):
            again = self._template_candidates(image, reference, fused)
            if not again:
                break
            local_best = max(again, key=lambda item: item.score)
            if local_best.score + 1e-6 < best.score - 0.02:
                break
            fused = local_best.center
            best = local_best
            rounds += 1

        dx = float(fused[0] - reference["center"][0])
        dy = float(fused[1] - reference["center"][1])
        self.successes += 1
        self.total_shift += math.hypot(dx, dy)
        self.max_shift = max(self.max_shift, math.hypot(dx, dy))
        return RefineResult(
            ok=True,
            center=fused,
            dx=dx,
            dy=dy,
            method=best.method if len(near) == 1 else f"{best.method}+fuse{len(near)}",
            score=best.score,
            rounds=rounds,
            candidates=candidates,
        )

    def summary(self) -> dict[str, Any]:
        mean_shift = self.total_shift / self.successes if self.successes else 0.0
        return {
            "calls": int(self.calls),
            "successes": int(self.successes),
            "mean_shift_px": round(mean_shift, 4),
            "max_shift_px": round(self.max_shift, 4),
            "feature_backend": self.feature_backend,
            "subpixel_rounds": self.subpixel_rounds,
            "ecc_enabled": self.ecc_enabled,
        }


def _clip01(value: float) -> float:
    return float(0.0 if value < 0.0 else 1.0 if value > 1.0 else value)


__all__ = ["RefineCandidate", "RefineResult", "Refiner"]

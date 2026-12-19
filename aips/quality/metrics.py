"""九类逐帧跟踪质量指标（纯 OpenCV / NumPy 实现，不依赖任何视觉大模型）。

九类指标与实现的对应关系
------------------------
==================================  ==================================================
指标                                 实现方式
==================================  ==================================================
1. 模型可见性预测                     解析式代理：框在画面内的占比 + 模板相关 + 内点率
2. 正反向跟踪误差                     金字塔 LK 前向跟踪再反向回算，取中位像素误差
3. 局部图像相似度                     关键帧模板与当前搜索窗的 ``TM_CCOEFF_NORMED`` 峰值
4. 特征点匹配数量                     关键帧 patch ↔ 当前窗的特征匹配（SIFT 优先，退化 ORB）
5. RANSAC 内点比例                    对上一步的匹配做 ``estimateAffinePartial2D`` + RANSAC
6. 目标点运动突变                     当前速度与局部中位速度之差的像素模长
7. 辅助点运动一致性                   辅助点位移与主点位移的中位差异（像素）
8. 与可信关键帧一致性                 模板/特征给出的估计中心与当前中心的距离（像素）
9. 镜头切换检测                       相邻帧直方图相关 + 归一化绝对差
==================================  ==================================================

红线：这里只做“测量”，不改坐标；任何修正动作都在 :mod:`aips.quality.controller`
与 :mod:`aips.refine` / :mod:`aips.recover` 里完成。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

# 指标字段名（报告与 UI 都按这个顺序展示）
METRIC_KEYS: tuple[str, ...] = (
    "visibility",
    "fb_error",
    "ncc",
    "feature_count",
    "inlier_ratio",
    "motion_jump",
    "aux_consistency",
    "keyframe_consistency",
    "scene_cut",
)

METRIC_LABELS: dict[str, str] = {
    "visibility": "模型可见性预测",
    "fb_error": "正反向跟踪误差",
    "ncc": "局部图像相似度",
    "feature_count": "特征点匹配数量",
    "inlier_ratio": "RANSAC 内点比例",
    "motion_jump": "目标点运动突变",
    "aux_consistency": "辅助点运动一致性",
    "keyframe_consistency": "与可信关键帧一致性",
    "scene_cut": "镜头切换检测",
}

# 身份一致性权重：只保留「这一帧的坐标是不是同一个目标」的外观证据，
# 剔除 motion_jump / aux_consistency / fb_error / keyframe_consistency / scene_cut 这类
# 依赖历史位置的连续性指标——它们在坐标被「冻结」时会虚假变好，不能用来判断重定位是否成立。
IDENTITY_WEIGHTS: dict[str, float] = {
    "visibility": 0.24,
    "ncc": 0.30,
    "inlier_ratio": 0.28,
    "feature_count": 0.18,
}

# 综合可信度的权重（合计 1.0），缺项时按可用项归一化
SCORE_WEIGHTS: dict[str, float] = {
    "visibility": 0.16,
    "fb_error": 0.14,
    "ncc": 0.16,
    "inlier_ratio": 0.14,
    "feature_count": 0.08,
    "motion_jump": 0.10,
    "aux_consistency": 0.08,
    "keyframe_consistency": 0.08,
    "scene_cut": 0.06,
}


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return float(low if value < low else high if value > high else value)


def _finite(value: Any) -> float | None:
    """``None`` / ``NaN`` / ``inf`` 统一成 ``None``，避免污染报告 JSON。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


# ---------------------------------------------------------------- 几何


@dataclass(frozen=True)
class ProxyGeometry:
    """源分辨率与代理分辨率之间的换算关系。"""

    src_width: int
    src_height: int
    scale: float  # 源像素 × scale = 代理像素

    @property
    def width(self) -> int:
        return max(1, int(round(self.src_width * self.scale)))

    @property
    def height(self) -> int:
        return max(1, int(round(self.src_height * self.scale)))

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    @property
    def diag(self) -> float:
        return float(math.hypot(self.width, self.height))

    def to_proxy(self, point: Sequence[float]) -> np.ndarray:
        return np.asarray(point, dtype=np.float64) * self.scale

    def to_source(self, point: Sequence[float]) -> np.ndarray:
        return np.asarray(point, dtype=np.float64) / self.scale if self.scale else np.asarray(
            point, dtype=np.float64
        )

    @classmethod
    def build(cls, src_width: int, src_height: int, proxy_short_side: int) -> "ProxyGeometry":
        src_width = max(1, int(src_width))
        src_height = max(1, int(src_height))
        short = min(src_width, src_height)
        limit = int(proxy_short_side or 0)
        if limit <= 0 or short <= limit:
            return cls(src_width, src_height, 1.0)
        return cls(src_width, src_height, float(limit) / float(short))

    def as_dict(self) -> dict[str, Any]:
        return {
            "src_width": self.src_width,
            "src_height": self.src_height,
            "proxy_width": self.width,
            "proxy_height": self.height,
            "proxy_scale": round(float(self.scale), 4),
        }


def make_gray_reader(video: Any, geometry: ProxyGeometry) -> Callable[[int], np.ndarray]:
    """返回 ``f(index) -> 代理灰度帧``，复用底座的帧缓存（只读，勿原地修改）。"""
    import cv2

    from stable.trackers.frames import converted_frames

    scale = geometry.scale

    def _to_gray(rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if scale < 0.999:
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return gray

    reader = converted_frames(video, _to_gray)
    reader.geometry = geometry  # type: ignore[attr-defined]
    return reader


# ---------------------------------------------------------------- 单帧指标


@dataclass
class FrameMetrics:
    """单帧的九类原始指标（单位：像素 / 比例 / 计数，均为代理分辨率下的量）。"""

    frame: int
    visibility: float | None = None
    fb_error: float | None = None
    ncc: float | None = None
    feature_count: int | None = None
    inlier_ratio: float | None = None
    motion_jump: float | None = None
    aux_consistency: float | None = None
    keyframe_consistency: float | None = None
    scene_cut: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"frame": int(self.frame)}
        for key in METRIC_KEYS:
            value = getattr(self, key)
            if isinstance(value, float):
                data[key] = round(float(value), 4)
            elif isinstance(value, int):
                data[key] = int(value)
            else:
                data[key] = None
        if self.extras:
            data["extras"] = _jsonable(self.extras)
        return data


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.ndarray):
        return [float(v) for v in value.reshape(-1)]
    if isinstance(value, float):
        return round(value, 4) if math.isfinite(value) else None
    return value


def _patch(
    image: np.ndarray, center: Sequence[float], half: int
) -> tuple[np.ndarray | None, np.ndarray]:
    """以 ``center`` 为中心截取 ``(2*half)`` 见方窗口，返回 ``(窗口, 左上角坐标)``。"""
    height, width = image.shape[:2]
    cx = int(round(float(center[0])))
    cy = int(round(float(center[1])))
    half = int(max(4, half))
    x0 = max(0, min(width - 1, cx - half))
    y0 = max(0, min(height - 1, cy - half))
    x1 = max(x0 + 1, min(width, cx + half))
    y1 = max(y0 + 1, min(height, cy + half))
    window = image[y0:y1, x0:x1]
    if window.shape[0] < 8 or window.shape[1] < 8:
        return None, np.array([x0, y0], dtype=np.float64)
    return np.ascontiguousarray(window), np.array([x0, y0], dtype=np.float64)


def patch_at(
    image: np.ndarray, center: Sequence[float], half: int
) -> tuple[np.ndarray | None, np.ndarray]:
    """公开的取窗助手，供 :mod:`aips.refine` / :mod:`aips.recover` 复用。"""
    return _patch(image, center, half)


def subpixel_peak(surface: np.ndarray, peak: Sequence[int]) -> np.ndarray:
    """公开的亚像素峰位拟合，供精校/恢复引擎复用。"""
    return _subpixel_peak(surface, peak)


def _subpixel_peak(surface: np.ndarray, peak: Sequence[int]) -> np.ndarray:
    """对相关面峰值做二次曲面拟合，得到亚像素峰位。"""
    px, py = int(peak[0]), int(peak[1])
    out = np.array([float(px), float(py)], dtype=np.float64)
    height, width = surface.shape[:2]
    peak_value = float(surface[py, px])
    if 0 < px < width - 1:
        left, right = float(surface[py, px - 1]), float(surface[py, px + 1])
        denom = left - 2.0 * peak_value + right
        if abs(denom) > 1e-6:
            out[0] = px + 0.5 * (left - right) / denom
    if 0 < py < height - 1:
        up, down = float(surface[py - 1, px]), float(surface[py + 1, px])
        denom = up - 2.0 * peak_value + down
        if abs(denom) > 1e-6:
            out[1] = py + 0.5 * (up - down) / denom
    return out


class MetricEvaluator:
    """逐帧测量九类指标；关键帧由调用方（控制器）在可信帧上重置。"""

    def __init__(
        self,
        geometry: ProxyGeometry,
        gray: Callable[[int], np.ndarray],
        points: np.ndarray,
        sizes: np.ndarray | None = None,
        *,
        main_index: int = 0,
        options: dict[str, Any] | None = None,
    ) -> None:
        import cv2

        self.cv2 = cv2
        self.geometry = geometry
        self.gray = gray
        self.points = np.asarray(points, dtype=np.float64)
        self.sizes = None if sizes is None else np.asarray(sizes, dtype=np.float64)
        self.main_index = int(main_index)
        opts = dict(options or {})
        self.search_padding = float(opts.get("search_padding", 2.2))
        self.default_radius = int(opts.get("point_radius", 28))
        self.max_features = int(opts.get("max_features", 400))
        # 特征模板最小半边长：保证小框也有足够纹理做 SIFT/ORB 匹配
        self.feature_radius = int(max(16, opts.get("feature_radius", 40)))

        self.keyframe: dict[str, Any] | None = None
        self.feature_backend = "sift" if hasattr(cv2, "SIFT_create") else "orb"
        self._detector = self._build_detector()
        self._scene_prev: tuple[int, np.ndarray] | None = None

    # -- 关键帧 ----------------------------------------------------------
    def _build_detector(self) -> Any:
        cv2 = self.cv2
        if self.feature_backend == "sift" and hasattr(cv2, "SIFT_create"):
            return cv2.SIFT_create(nfeatures=self.max_features)
        return cv2.ORB_create(nfeatures=self.max_features)

    def set_keyframe(self, frame: int, center: Sequence[float], size: Sequence[float] | None = None) -> dict[str, Any]:
        """以 ``frame/center/size`` 建立参考模板，后续指标的比对基准就是它。"""
        image = self.gray(int(frame))
        center = np.asarray(center, dtype=np.float64)
        half = self.half_of(size)
        patch, origin = _patch(image, center, half)
        # 特征模板独立取窗：框很小时也要保证足够纹理，否则 SIFT/ORB 特征数会掉到 0
        feat_half = int(max(half, self.feature_radius))
        feat_patch, feat_origin = _patch(image, center, feat_half)
        keyframe: dict[str, Any] = {
            "frame": int(frame),
            "center": center.copy(),
            "size": None if size is None else np.asarray(size, dtype=np.float64).copy(),
            "half": int(half),
            "patch": patch,
            "origin": origin,
            "feature_half": int(feat_half),
            "feature_origin": feat_origin,
            "keypoints": None,
            "descriptors": None,
        }
        if feat_patch is not None and self._detector is not None:
            gray_patch = (
                self.cv2.cvtColor(feat_patch, self.cv2.COLOR_GRAY2BGR)
                if feat_patch.ndim == 2
                else feat_patch
            )
            keypoints, descriptors = self._detector.detectAndCompute(gray_patch, None)
            if descriptors is not None and len(keypoints) >= 4:
                keyframe["keypoints"] = keypoints
                keyframe["descriptors"] = descriptors
        self.keyframe = keyframe
        return keyframe

    def half_of(self, size: Sequence[float] | None) -> int:
        """框/点对应的模板半边长（代理像素）。"""
        if size is not None:
            values = [float(v) for v in np.asarray(size, dtype=np.float64).reshape(-1) if np.isfinite(v)]
            if values:
                return int(max(8, min(80, max(values) * 0.5 + 4)))
        return int(max(8, self.default_radius))

    def center_at(self, frame: int) -> np.ndarray | None:
        """主点在 ``frame`` 的代理坐标；无效返回 ``None``。"""
        if not (0 <= int(frame) < self.points.shape[1]):
            return None
        point = self.points[self.main_index, int(frame)]
        if not np.all(np.isfinite(point)):
            return None
        return np.asarray(point, dtype=np.float64)

    def size_at(self, frame: int) -> np.ndarray | None:
        if self.sizes is None:
            return None
        if not (0 <= int(frame) < self.sizes.shape[1]):
            return None
        values = self.sizes[self.main_index, int(frame)]
        return None if not np.all(np.isfinite(values)) else np.asarray(values, dtype=np.float64)

    # -- 九类指标 --------------------------------------------------------
    def evaluate(self, frame: int) -> FrameMetrics:
        frame = int(frame)
        metrics = FrameMetrics(frame=frame)
        keys = self.cv2

        current = self.gray(frame)
        previous = self.gray(frame - 1) if frame >= 1 else None
        center = self.center_at(frame)
        size = self.size_at(frame)
        half = self.half_of(size)

        metrics.scene_cut = self._scene_cut(previous, current)
        if center is not None:
            metrics.ncc, metrics.keyframe_consistency, tm_center = self._template_metrics(
                current, center, half
            )
            if tm_center is not None:
                metrics.extras["template_center"] = tm_center.tolist()
            match = self._feature_metrics(current, center, half)
            matched_count = match.get("count")
            metrics.feature_count = None if matched_count is None else int(matched_count)
            metrics.inlier_ratio = match.get("inlier_ratio")
            if match.get("shift") is not None:
                metrics.extras["feature_shift"] = match["shift"].tolist()
                metrics.extras["feature_center"] = (match["center"]).tolist()
            if previous is not None:
                metrics.fb_error = self._fb_error(previous, current, center, half)
        metrics.motion_jump = self._motion_jump(frame, half)
        metrics.aux_consistency = self._aux_consistency(frame)
        metrics.visibility = self._visibility(current.shape[:2], center, size, metrics)
        metrics.extras["feature_backend"] = self.feature_backend
        return metrics

    def _scene_cut(self, previous: np.ndarray | None, current: np.ndarray) -> float | None:
        if previous is None:
            return None
        cv2 = self.cv2
        small_prev = cv2.resize(previous, (96, 96), interpolation=cv2.INTER_AREA)
        small_cur = cv2.resize(current, (96, 96), interpolation=cv2.INTER_AREA)
        hist_prev = cv2.calcHist([small_prev], [0], None, [32], [0, 256])
        hist_cur = cv2.calcHist([small_cur], [0], None, [32], [0, 256])
        cv2.normalize(hist_prev, hist_prev)
        cv2.normalize(hist_cur, hist_cur)
        corr = float(cv2.compareHist(hist_prev, hist_cur, cv2.HISTCMP_CORREL))
        corr = _clip((corr + 1.0) * 0.5)
        mad = float(np.mean(np.abs(small_prev.astype(np.float32) - small_cur.astype(np.float32))) / 255.0)
        return _clip(0.65 * (1.0 - corr) + 0.35 * min(1.0, mad / 0.18))

    def _template_metrics(
        self, image: np.ndarray, center: np.ndarray, half: int
    ) -> tuple[float | None, float | None, np.ndarray | None]:
        keyframe = self.keyframe
        if keyframe is None or keyframe.get("patch") is None:
            return None, None, None
        reference = keyframe["patch"]
        search_half = int(max(half + 6, half * self.search_padding))
        window, origin = _patch(image, center, search_half)
        if window is None or window.shape[0] < reference.shape[0] or window.shape[1] < reference.shape[1]:
            return None, None, None
        surface = self.cv2.matchTemplate(window, reference, self.cv2.TM_CCOEFF_NORMED)
        if surface.size == 0:
            return None, None, None
        _, max_value, _, max_location = self.cv2.minMaxLoc(surface)
        peak = _subpixel_peak(surface, max_location)
        ref_center = np.array(
            [reference.shape[1] * 0.5, reference.shape[0] * 0.5], dtype=np.float64
        )
        estimated = origin + peak + ref_center
        distance = float(np.linalg.norm(estimated - center))
        return _clip(max_value), distance, estimated

    def _feature_metrics(
        self, image: np.ndarray, center: np.ndarray, half: int
    ) -> dict[str, Any]:
        cv2 = self.cv2
        keyframe = self.keyframe
        empty = {"count": None, "inlier_ratio": None, "shift": None, "center": None}
        if keyframe is None or keyframe.get("descriptors") is None:
            return empty
        descriptors = keyframe["descriptors"]
        keypoints = keyframe["keypoints"]
        if descriptors is None or keypoints is None or len(keypoints) < 4:
            return empty
        feat_half = int(keyframe.get("feature_half", max(half, self.feature_radius)))
        search_half = int(max(feat_half + 6, feat_half * self.search_padding))
        window, origin = _patch(image, center, search_half)
        if window is None:
            return empty
        gray_window = cv2.cvtColor(window, cv2.COLOR_GRAY2BGR) if window.ndim == 2 else window
        cur_keypoints, cur_descriptors = self._detector.detectAndCompute(gray_window, None)
        if cur_descriptors is None or len(cur_keypoints) < 4:
            return {"count": 0, "inlier_ratio": None, "shift": None, "center": None}
        if self.feature_backend == "sift":
            matcher = cv2.BFMatcher(cv2.NORM_L2)
            ratio = 0.75
        else:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
            ratio = 0.78
        try:
            raw = matcher.knnMatch(descriptors, cur_descriptors, k=2)
        except cv2.error:
            return empty
        good = []
        for pair in raw:
            if len(pair) < 2:
                continue
            first, second = pair[0], pair[1]
            if first.distance < ratio * second.distance:
                good.append(first)
        if len(good) < 4:
            return {"count": len(good), "inlier_ratio": None, "shift": None, "center": None}
        src = np.float32([keypoints[m.queryIdx].pt for m in good])
        dst = np.float32([cur_keypoints[m.trainIdx].pt for m in good])
        matrix, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.995
        )
        inlier_ratio = None
        shift = None
        estimated_center = None
        if matrix is not None:
            count = int(inliers.sum()) if inliers is not None else 0
            inlier_ratio = _clip(count / max(1, len(good)))
            feat_origin = keyframe.get("feature_origin", keyframe["origin"])
            anchor = np.array(
                [
                    keyframe["center"][0] - feat_origin[0],
                    keyframe["center"][1] - feat_origin[1],
                    1.0,
                ],
                dtype=np.float64,
            )
            mapped = matrix @ anchor
            estimated_center = np.asarray(mapped[:2], dtype=np.float64) + origin
            shift = estimated_center - np.asarray(center, dtype=np.float64)
        return {
            "count": len(good),
            "inlier_ratio": inlier_ratio,
            "shift": shift,
            "center": estimated_center,
        }

    def _fb_error(
        self, previous: np.ndarray, current: np.ndarray, center: np.ndarray, half: int
    ) -> float | None:
        cv2 = self.cv2
        patch, _ = _patch(previous, center, half)
        current_patch, _ = _patch(current, center, half)
        if patch is None or current_patch is None:
            return None
        corners = cv2.goodFeaturesToTrack(
            patch, maxCorners=64, qualityLevel=0.01, minDistance=4, blockSize=7
        )
        if corners is None or len(corners) < 6:
            return None
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        forward, status_f, _ = cv2.calcOpticalFlowPyrLK(
            patch, current_patch, corners, None, winSize=(15, 15), maxLevel=2, criteria=criteria
        )
        if forward is None:
            return None
        backward, status_b, _ = cv2.calcOpticalFlowPyrLK(
            current_patch, patch, forward, None, winSize=(15, 15), maxLevel=2, criteria=criteria
        )
        if backward is None:
            return None
        valid = (status_f.reshape(-1) == 1) & (status_b.reshape(-1) == 1)
        if int(valid.sum()) < 4:
            return None
        errors = np.linalg.norm(
            (corners.reshape(-1, 2) - backward.reshape(-1, 2))[valid], axis=1
        )
        return float(np.median(errors))

    def _motion_jump(self, frame: int, half: int) -> float | None:
        series = self.points[:, :, :]
        main = series[self.main_index]
        if frame < 2:
            return None
        indexes = [i for i in range(max(0, frame - 4), frame) if np.all(np.isfinite(main[i]))]
        if not np.all(np.isfinite(main[frame])) or len(indexes) < 2:
            return None
        steps = np.array([main[i] - main[i - 1] for i in indexes if i >= 1 and np.all(np.isfinite(main[i - 1]))])
        if steps.size == 0:
            return None
        median_step = np.median(steps, axis=0)
        current_step = main[frame] - main[frame - 1]
        if not np.all(np.isfinite(current_step)):
            return None
        return float(np.linalg.norm(current_step - median_step))

    def _aux_consistency(self, frame: int) -> float | None:
        if frame < 1 or self.points.shape[0] < 2:
            return None
        main = self.points[self.main_index]
        if not (np.all(np.isfinite(main[frame])) and np.all(np.isfinite(main[frame - 1]))):
            return None
        main_step = main[frame] - main[frame - 1]
        diffs = []
        for index in range(self.points.shape[0]):
            if index == self.main_index:
                continue
            row = self.points[index]
            if not (np.all(np.isfinite(row[frame])) and np.all(np.isfinite(row[frame - 1]))):
                continue
            diffs.append(np.linalg.norm((row[frame] - row[frame - 1]) - main_step))
        if len(diffs) < 2:
            return None
        return float(np.median(np.asarray(diffs, dtype=np.float64)))

    def _visibility(
        self,
        shape: tuple[int, int],
        center: np.ndarray | None,
        size: np.ndarray | None,
        metrics: FrameMetrics,
    ) -> float | None:
        if center is None:
            return 0.0
        height, width = shape
        half_w = float(size[0]) * 0.5 if size is not None else float(self.default_radius)
        half_h = float(size[1]) * 0.5 if size is not None else float(self.default_radius)
        x0, x1 = center[0] - half_w, center[0] + half_w
        y0, y1 = center[1] - half_h, center[1] + half_h
        inside_w = max(0.0, min(x1, width) - max(x0, 0.0))
        inside_h = max(0.0, min(y1, height) - max(y0, 0.0))
        inside = _clip((inside_w * inside_h) / max(1.0, (x1 - x0) * (y1 - y0)))
        ncc_term = _clip(((metrics.ncc if metrics.ncc is not None else 0.4) - 0.2) / 0.75)
        inlier_term = _clip((metrics.inlier_ratio if metrics.inlier_ratio is not None else 0.2) / 0.6)
        return _clip(0.34 * inside + 0.36 * ncc_term + 0.30 * inlier_term)


# ---------------------------------------------------------------- 综合评分


def _subs(metrics: FrameMetrics, geometry: ProxyGeometry) -> dict[str, float | None]:
    """把九类原始指标归一化成 0-1 子分（1 表示最好），缺项为 ``None``。"""
    diag = max(1.0, geometry.diag)
    fb_bad = 2.0
    jump_bad = max(3.0, 0.02 * diag)
    kf_bad = max(4.0, 0.02 * diag)
    aux_bad = max(3.0, 0.015 * diag)

    subs: dict[str, float | None] = {
        "visibility": None if metrics.visibility is None else _clip(metrics.visibility),
        "fb_error": None if metrics.fb_error is None else _clip(1.0 - metrics.fb_error / (fb_bad * 2.0)),
        "ncc": None if metrics.ncc is None else _clip((metrics.ncc - 0.20) / 0.75),
        "feature_count": None if metrics.feature_count is None else _clip(metrics.feature_count / 16.0),
        "inlier_ratio": None if metrics.inlier_ratio is None else _clip(metrics.inlier_ratio / 0.60),
        "motion_jump": None if metrics.motion_jump is None else _clip(1.0 - metrics.motion_jump / (jump_bad * 2.0)),
        "aux_consistency": None
        if metrics.aux_consistency is None
        else _clip(1.0 - metrics.aux_consistency / (aux_bad * 2.0)),
        "keyframe_consistency": None
        if metrics.keyframe_consistency is None
        else _clip(1.0 - metrics.keyframe_consistency / (kf_bad * 2.0)),
        "scene_cut": None if metrics.scene_cut is None else _clip(1.0 - metrics.scene_cut),
    }

    return subs


def score_frame(metrics: FrameMetrics, geometry: ProxyGeometry) -> tuple[float, dict[str, float]]:
    """把九类指标折算成 0-1 综合可信度与各项子分。

    子分全部归一化到 0-1（1 表示最好）；缺项不参与加权，权重按可用项重新归一。
    """
    fb_bad = 2.0
    jump_bad = max(3.0, 0.02 * max(1.0, geometry.diag))
    subs = _subs(metrics, geometry)

    total_weight = 0.0
    acc = 0.0
    for key, weight in SCORE_WEIGHTS.items():
        value = subs.get(key)
        if value is None:
            continue
        acc += weight * float(value)
        total_weight += weight
    confidence = acc / total_weight if total_weight > 0 else 0.0

    # 硬约束：单项明显异常时直接压低综合分，避免"其它项都好"掩盖故障
    caps: list[tuple[bool, float]] = [
        (metrics.fb_error is not None and metrics.fb_error > fb_bad * 3.0, 0.45),
        (metrics.ncc is not None and metrics.ncc < 0.30, 0.40),
        (metrics.feature_count is not None and metrics.feature_count < 4, 0.50),
        (metrics.motion_jump is not None and metrics.motion_jump > jump_bad * 3.0, 0.45),
        (metrics.keyframe_consistency is not None and metrics.keyframe_consistency > 10.0, 0.62),
        (metrics.scene_cut is not None and metrics.scene_cut > 0.60, 0.42),
        (metrics.visibility is not None and metrics.visibility < 0.25, 0.50),
    ]
    for active, cap in caps:
        if active:
            confidence = min(confidence, cap)

    scores = {k: (None if v is None else round(float(v), 4)) for k, v in subs.items()}
    return round(_clip(confidence), 4), scores


def identity_score(metrics: FrameMetrics, geometry: ProxyGeometry) -> float:
    """只按「外观身份证据」打分，用于判断重定位候选是否真的是同一个目标。

    与 :func:`score_frame` 的区别：不使用 motion_jump / aux_consistency / fb_error /
    keyframe_consistency / scene_cut。坐标一旦被冻结（遮挡外推、失败区间保位），
    这些连续性指标会错误地给出接近 1 的分，从而掩盖「真目标在别处」的事实；
    身份分只看当前坐标处的局部相似度、特征内点与可见性，能够把两者区分开。
    """
    subs = _subs(metrics, geometry)
    total_weight = 0.0
    acc = 0.0
    for key, weight in IDENTITY_WEIGHTS.items():
        value = subs.get(key)
        if value is None:
            continue
        acc += weight * float(value)
        total_weight += weight
    score = acc / total_weight if total_weight > 0 else 0.0
    # 身份侧硬约束：外观明显不匹配就不算同一个目标
    caps: list[tuple[bool, float]] = [
        (metrics.ncc is not None and metrics.ncc < 0.30, 0.40),
        (metrics.feature_count is not None and metrics.feature_count < 4, 0.50),
        (metrics.visibility is not None and metrics.visibility < 0.25, 0.50),
    ]
    for active, cap in caps:
        if active:
            score = min(score, cap)
    return round(_clip(score), 4)


__all__ = [
    "METRIC_KEYS",
    "METRIC_LABELS",
    "SCORE_WEIGHTS",
    "IDENTITY_WEIGHTS",
    "identity_score",
    "FrameMetrics",
    "MetricEvaluator",
    "ProxyGeometry",
    "make_gray_reader",
    "patch_at",
    "score_frame",
    "subpixel_peak",
]

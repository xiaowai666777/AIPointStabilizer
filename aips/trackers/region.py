"""CPU 框选区域跟踪插件：矩形区域特征跟踪 + 区域锚点锁定。

设计目标
--------
操作员在画面上拉一个矩形框住"要锁住的东西"（人脸、Logo、屏幕、车头），
本插件按 Stable 的 **box 跟踪契约**（``tracks_boxes = True``）从
``Query.w/h``（``Query.position`` 为框中心）出发，逐帧输出**框中心**与**框尺寸**，
并把置信度归一化到 ``[0, 1]``，越界/失配帧 ``visible = False``。

三路特征互补，全部只依赖 OpenCV / NumPy（无 torch、无 GPU）：

1. **金字塔 LK 光流**（``cv2.calcOpticalFlowPyrLK``）：在框内铺一层网格点，
   取位移中位数作为下一帧框中心的**预测值**；中位数 + MAD 剔除外点，
   内点比例作为该帧的"运动一致性"证据。
2. **多尺度灰度归一化互相关**（``cv2.TM_CCOEFF_NORMED``）：以预测位置为中心开
   搜索窗，在若干尺度因子上把模板缩放后逐尺匹配，得到**精定位**、**尺度比**
   和"外观相似度"。这一步是框尺寸变化的唯一来源。
3. **ORB 特征重定位**（``cv2.ORB`` + BFMatcher + ``estimateAffinePartial2D``）：
   当互相关掉到重定位阈值以下（快速运动、部分遮挡、光照跳变），用上一帧框内
   的 ORB 特征在整帧上重新找回来，得到中心、尺度与内点率，用于**恢复**而不依赖
   模板记忆，避免"错一次就一路错下去"。

可选 **ECC 亚像素精修**（``cv2.findTransformECC``，MOTION_TRANSLATION）在互相关
已经足够高时把中心修到亚像素；精修结果只在"确实让互相关变好"时才采纳，
避免 ECC 在弱纹理区域把位置推歪（符号/收敛问题在这里被实证兜住）。

状态机（coast / lost）
----------------------
- 连续失配不超过 ``max_coast`` 帧：用 LK 预测值"滑行"，``visible = False``、
  ``confidence = 0``，下游求解器会按 ``min_confidence`` 当缺失处理；
- 超出滑行预算：本轮方向**提前结束**，后续帧保持 ``NaN/0/False``（符合契约
  "未覆盖帧置 NaN/0/False"），不再凭空编造位置。

契约提醒
--------
- ``track`` 只做一次单遍、不做多锚点合并（合并属于 ``stable.trackers.merge``）；
- ``T`` 轴始终是**绝对帧号**；
- ``confidence`` 必须有限且已归一化；
- ``progress`` 必须是可容忍 no-op 的回调，按"帧步数"而不是"锚点数"上报。

额外能力（AIPS 专用，不属于 Stable 契约）：构造时可设置 ``on_frame`` 回调，
逐帧回吐 ``(绝对帧号, 置信度)``，供 UI 做"逐帧置信度曲线"；跟踪结束后
``self.stats`` 里有覆盖率、均值置信度、尺度变化、重定位次数等统计。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np

from stable.core.errors import TrackerError
from stable.core.types import Query, TrackResult
from stable.core.video import VideoSource
from stable.trackers.base import Direction, ProgressCallback, TrackerPlugin, noop_progress
from stable.trackers.frames import converted_frames
from stable.trackers.progress import RunProgress, planned_steps

__all__ = ["RegionTrackTracker", "tracker_options_from_profile"]

# 框尺寸相对锚点尺寸允许的变化范围：超出即认为是"跟丢了另一个东西"而不是尺度变化。
_MIN_SCALE = 0.45
_MAX_SCALE = 2.4


def _cv2() -> Any:
    """延迟导入 OpenCV。

    Returns:
        已导入的 ``cv2`` 模块。

    Raises:
        TrackerError: OpenCV 未安装时。
    """
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - 仅在缺依赖的环境触发
        raise TrackerError(
            "RegionTrackTracker 需要 opencv-python；请安装 stable-tracker[video] 或 opencv-python"
        ) from exc
    return cv2


def _clip01(value: float) -> float:
    """把任意浮点裁到 ``[0, 1]``，并把 NaN/inf 归零。"""
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


class _RegionState:
    """一次跟踪方向（前向或后向）里的可变状态。"""

    __slots__ = ("center", "size", "anchor_size", "template", "coast", "last_gray")

    def __init__(self, center: np.ndarray, size: np.ndarray, template: np.ndarray) -> None:
        """用锚点帧的中心、尺寸与模板初始化状态。"""
        self.center = center
        self.size = size
        self.anchor_size = size.copy()
        self.template = template
        self.coast = 0
        self.last_gray: np.ndarray | None = None


class RegionTrackTracker(TrackerPlugin):
    """矩形区域特征跟踪器（CPU，无需 GPU）。

    参数全部来自 :class:`aips.quality.QualityProfile`（见
    :func:`tracker_options_from_profile`），三档质量因此真实生效：

    Args:
        thr_continue: 采纳匹配并**更新模板**所需的互相关分数下限。
        thr_subpixel: 触发亚像素精修（ECC）所需的互相关分数下限。
        thr_rematch: 判定"跟丢"的重定位阈值；低于它才启用 ORB 全局重定位。
        scale_range: 单帧尺度搜索的半径（0.10 表示 ±10%）。
        scale_steps: 尺度搜索的档数；``multiscale=False`` 时自动压到 3 档。
        search_padding: 局部搜索窗相对框尺寸的外扩比例。
        template_update: 模板与最新匹配块的混合系数（仅高置信帧更新）。
        max_coast: 允许连续失配的滑行帧数。
        subpixel_rounds: ECC 精修的迭代轮次上限（0 表示不精修）。
        ecc_enabled: 是否启用 ECC 亚像素精修。
        multiscale: 是否启用多尺度搜索（强力档开启）。
        lk_max_corners: 光流网格的单边点数（网格为 ``n x n``）。
        point_radius: 点查询（非框）时模板半径，patch 边长为 ``2r+1``。
        point_search_radius: 点查询时搜索窗在模板外的外扩像素。
        min_inliers: 判定光流预测可用所需的最小内点数。
        proxy_short_side: 代理分辨率短边（像素）。跟踪在缩小的灰度帧上做，
            结果再折回源分辨率——这是三档质量里 ``proxy_short_side`` 的真实落点，
            既决定耗时也决定小目标的可用性。``0`` 表示不缩放（全分辨率跟踪）。

    Note:
        对外的 ``TrackResult`` 始终是**源视频像素坐标**（底层求解器按
        ``frame_size = (video.width, video.height)`` 消费），代理缩放只在内部发生。
    """

    name = "aips_region"
    display_name = "区域特征跟踪（CPU 框选）"
    requires_gpu = False
    license = "MIT"
    tracks_boxes = True

    def __init__(
        self,
        *,
        thr_continue: float = 0.72,
        thr_subpixel: float = 0.50,
        thr_rematch: float = 0.34,
        scale_range: float = 0.10,
        scale_steps: int = 9,
        search_padding: float = 0.45,
        template_update: float = 0.10,
        max_coast: int = 3,
        subpixel_rounds: int = 2,
        ecc_enabled: bool = True,
        multiscale: bool = False,
        lk_max_corners: int = 3,
        point_radius: int = 12,
        point_search_radius: int = 22,
        min_inliers: int = 4,
        proxy_short_side: int = 480,
    ) -> None:
        """创建跟踪器；参数含义见类文档。"""
        super().__init__()
        self.thr_continue = float(thr_continue)
        self.thr_subpixel = float(thr_subpixel)
        self.thr_rematch = float(thr_rematch)
        self.scale_range = max(0.0, float(scale_range))
        self.scale_steps = max(1, int(scale_steps))
        self.search_padding = max(0.05, float(search_padding))
        self.template_update = _clip01(template_update)
        self.max_coast = max(0, int(max_coast))
        self.subpixel_rounds = max(0, int(subpixel_rounds))
        self.ecc_enabled = bool(ecc_enabled)
        self.multiscale = bool(multiscale)
        self.lk_max_corners = max(2, int(lk_max_corners))
        self.point_radius = max(3, int(point_radius))
        self.point_search_radius = max(4, int(point_search_radius))
        self.min_inliers = max(2, int(min_inliers))
        self.proxy_short_side = max(0, int(proxy_short_side))

        # AIPS 专用（非 Stable 契约）：逐帧置信度回调与运行统计
        self.on_frame: Callable[[int, float], None] | None = None
        self.stats: dict[str, Any] = {}

    # -- 生命周期 --------------------------------------------------------

    @classmethod
    def is_available(cls) -> bool:
        """OpenCV 可导入即视为可用（插件只依赖它）。"""
        try:
            import cv2  # noqa: F401
        except ImportError:
            return False
        return True

    @classmethod
    def unavailable_reason(cls) -> str | None:
        """不可用时给出可操作的原因。"""
        if cls.is_available():
            return None
        return "缺少 opencv-python，请 pip install opencv-python"

    # -- 主入口 ----------------------------------------------------------

    def track(
        self,
        video: VideoSource,
        queries: list[Query],
        frame_range: tuple[int, int],
        direction: Direction = "bidir",
        progress: ProgressCallback = noop_progress,
    ) -> TrackResult:
        """跟踪全部锚点（框查询按区域跟踪，点查询按角点小模板跟踪）。

        Args:
            video: 视频源。
            queries: 锚点列表；带 ``w/h`` 的按矩形区域跟踪，其余按点跟踪。
            frame_range: ``(start, end)`` 半开绝对帧区间。
            direction: ``"fwd"`` / ``"bwd"`` / ``"bidir"``。
            progress: 进度回调，按帧步数上报，末尾补 ``1.0``。

        Returns:
            :class:`TrackResult`，``N = len(queries)``，``T = video.frame_count``。

        Raises:
            TrackerError: 区间非法、锚点越界、框太靠近边界无法建模板、或 OpenCV 缺失。
        """
        cv2 = _cv2()
        if not self.is_prepared:
            self.prepare("cpu")

        n_frames = int(video.frame_count)
        start, end = int(frame_range[0]), int(frame_range[1])
        if direction not in ("fwd", "bwd", "bidir"):
            raise TrackerError(f"未知的跟踪方向 {direction!r}")
        if end <= start:
            raise TrackerError(f"frame_range 不能为空，收到 [{start}, {end})")
        if start < 0 or end > n_frames:
            raise TrackerError(f"frame_range [{start}, {end}) 超出片段长度 T={n_frames}")
        if not queries:
            return TrackResult.empty(0, n_frames)

        has_box = any(query.has_box for query in queries)
        points = np.full((len(queries), n_frames, 2), np.nan, dtype=np.float32)
        confidence = np.zeros((len(queries), n_frames), dtype=np.float32)
        visible = np.zeros((len(queries), n_frames), dtype=bool)
        sizes = np.full((len(queries), n_frames, 2), np.nan, dtype=np.float32) if has_box else None

        # 代理分辨率：内部一律在缩小后的灰度帧上算，结束时再折回源像素坐标
        scale = self._proxy_scale(video.width, video.height)
        work_queries = queries if scale >= 0.999 else [
            Query(
                frame=query.frame,
                x=query.x * scale,
                y=query.y * scale,
                w=None if query.w is None else max(4.0, query.w * scale),
                h=None if query.h is None else max(4.0, query.h * scale),
            )
            for query in queries
        ]

        def _to_gray(rgb: Any) -> np.ndarray:
            gray_frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            if scale < 0.999:
                gray_frame = cv2.resize(gray_frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            return gray_frame

        gray = converted_frames(video, _to_gray)
        reporter = RunProgress(progress, total=planned_steps(work_queries, (start, end), direction))

        per_query: list[dict[str, Any]] = []
        for qi, query in enumerate(work_queries):
            if not start <= query.frame < end:
                raise TrackerError(
                    f"锚点帧 {query.frame} 必须落在 frame_range [{start}, {end}) 内"
                )
            anchor_gray = gray(query.frame)
            center, size, template = self._initial_state(cv2, anchor_gray, query)

            points[qi, query.frame] = center.astype(np.float32)
            confidence[qi, query.frame] = 1.0
            visible[qi, query.frame] = True
            if sizes is not None and query.has_box:
                sizes[qi, query.frame] = size.astype(np.float32)

            stats = {"rematches": 0, "coasted": 0, "lost_at": None, "accepted": 1}
            # 前向 / 后向各自从锚点帧出发，使用同一份锚点模板（契约：不做合并）
            if direction in ("fwd", "bidir"):
                self._run_direction(
                    cv2,
                    gray,
                    qi,
                    _RegionState(center.copy(), size.copy(), template.copy()),
                    reporter.steps(range(query.frame + 1, end)),
                    points,
                    confidence,
                    visible,
                    sizes,
                    query.has_box,
                    stats,
                )
            if direction in ("bwd", "bidir"):
                self._run_direction(
                    cv2,
                    gray,
                    qi,
                    _RegionState(center.copy(), size.copy(), template.copy()),
                    reporter.steps(range(query.frame - 1, start - 1, -1)),
                    points,
                    confidence,
                    visible,
                    sizes,
                    query.has_box,
                    stats,
                )
            per_query.append(stats)

        progress(1.0, "done")
        self.stats = self._summarise(per_query, confidence, visible, sizes, n_frames, start, end)
        if scale < 0.999:
            inv = 1.0 / scale
            points = points * inv
            if sizes is not None:
                sizes = sizes * inv
            # 统计里的框尺寸也折回源像素，避免 UI/报告出现"代理坐标"尺寸
            for key in ("box_size_first", "box_size_last"):
                if key in self.stats:
                    self.stats[key] = [round(float(v) * inv, 2) for v in self.stats[key]]
        # 生效参数无条件回写，便于 UI/报告核对三档是否真实落到跟踪器上
        self.stats["proxy_scale"] = round(float(scale), 4)
        self.stats["proxy_short_side"] = int(self.proxy_short_side) if self.proxy_short_side > 0 else None
        self.stats["options"] = {
            "thr_continue": round(self.thr_continue, 3),
            "thr_subpixel": round(self.thr_subpixel, 3),
            "thr_rematch": round(self.thr_rematch, 3),
            "max_coast": int(self.max_coast),
            "subpixel_rounds": int(self.subpixel_rounds),
            "scale_steps": int(self.scale_steps),
            "search_padding": round(float(self.search_padding), 3),
            "ecc_enabled": bool(self.ecc_enabled),
            "multiscale": bool(self.multiscale),
            "template_update": round(float(self.template_update), 3),
        }
        return TrackResult(
            points=points, confidence=confidence, visible=visible, sizes=sizes
        )

    def _proxy_scale(self, width: int, height: int) -> float:
        """代理分辨率相对源分辨率的缩放系数（``1.0`` 表示不缩放）。"""
        if self.proxy_short_side <= 0:
            return 1.0
        short = min(int(width), int(height))
        if short <= 0 or short <= self.proxy_short_side:
            return 1.0
        return float(self.proxy_short_side) / float(short)

    # -- 锚点初始化 ------------------------------------------------------

    def _initial_state(
        self, cv2: Any, anchor_gray: np.ndarray, query: Query
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """从锚点帧截出模板，返回 ``(中心, 尺寸, 模板)``。

        Raises:
            TrackerError: 锚点太靠近画面边界、模板无法截取时。
        """
        height, width = anchor_gray.shape[:2]
        center = np.array([float(query.x), float(query.y)], dtype=np.float64)
        if query.has_box:
            size = np.array([float(query.w), float(query.h)], dtype=np.float64)
        else:
            side = float(2 * self.point_radius + 1)
            size = np.array([side, side], dtype=np.float64)

        template = self._extract_patch(cv2, anchor_gray, center, size)
        if template is None:
            raise TrackerError(
                f"frame {query.frame} 上的锚点 {tuple(center)}（尺寸 {tuple(size)}）"
                f"太靠近画面边界（{width}x{height}），无法截取跟踪模板"
            )
        return center, size, template

    def _extract_patch(
        self, cv2: Any, gray: np.ndarray, center: np.ndarray, size: np.ndarray
    ) -> np.ndarray | None:
        """返回以 ``center`` 为中心、``size`` 为尺寸的 ``float32`` 模板；越界返回 None。"""
        height, width = gray.shape[:2]
        half_w = max(1.0, size[0] / 2.0)
        half_h = max(1.0, size[1] / 2.0)
        x0 = int(math.floor(center[0] - half_w))
        y0 = int(math.floor(center[1] - half_h))
        x1 = int(math.ceil(center[0] + half_w))
        y1 = int(math.ceil(center[1] + half_h))
        if x0 < 0 or y0 < 0 or x1 > width or y1 > height or x1 - x0 < 4 or y1 - y0 < 4:
            return None
        patch = gray[y0:y1, x0:x1].astype(np.float32)
        if patch.size == 0:
            return None
        return patch

    # -- 单方向跟踪 ------------------------------------------------------

    def _run_direction(
        self,
        cv2: Any,
        gray: Callable[[int], np.ndarray],
        qi: int,
        state: _RegionState,
        indices: Iterable[int],
        points: np.ndarray,
        confidence: np.ndarray,
        visible: np.ndarray,
        sizes: np.ndarray | None,
        is_box: bool,
        stats: dict[str, Any],
    ) -> None:
        """沿 ``indices`` 逐帧推进；失配超过滑行预算即提前结束（其余帧留 NaN）。"""
        scale_candidates = self._scale_candidates(is_box)
        for index in indices:
            frame_gray = gray(index)
            height, width = frame_gray.shape[:2]

            # 1) 光流预测：绿色通道下的金字塔 LK，取位移中位数
            predicted = state.center
            lk_ratio = 0.0
            lk_scale = 1.0
            if state.last_gray is not None:
                predicted, lk_ratio, lk_scale = self._lk_predict(
                    cv2, state.last_gray, frame_gray, state.center, state.size
                )

            # 2) 多尺度归一化互相关：局部精定位 + 尺度比
            ncc_score, ncc_center, ncc_ratio = self._match_region(
                cv2, frame_gray, state.template, predicted, state.size, scale_candidates
            )

            # 3) ORB 全局重定位：只在互相关掉到重定位阈值以下时启用
            orb: dict[str, Any] | None = None
            if ncc_score < self.thr_rematch and state.last_gray is not None:
                orb = self._orb_relocate(
                    cv2, state.last_gray, frame_gray, state.center, state.size
                )
                if orb is not None and orb["score"] > ncc_score:
                    stats["rematches"] += 1

            accepted = False
            center = predicted
            size = state.size.copy()
            score = ncc_score
            if ncc_score >= self.thr_rematch:
                accepted = True
                center = np.asarray(ncc_center, dtype=np.float64)
                if self.multiscale:
                    # 强力档：尺度取多尺度搜索的最优档（本身已限制在搜索半径内）
                    scale_factor = float(ncc_ratio)
                else:
                    # 快速/均衡档：光流展布尺度为主、互相关尺度档为辅
                    scale_factor = 0.6 * lk_scale + 0.4 * ncc_ratio
                # 单帧尺度变化阻尼到 ±2%：真实变焦一帧内不会跳更多，防止乘性漂移失控
                scale_factor = float(np.clip(scale_factor, 0.98, 1.02))
                # 累积尺度相对锚点尺寸夹在 [0.6, 1.8]：超出说明已经跟错目标
                proposed = state.size * scale_factor
                low = state.anchor_size * _MIN_SCALE / 0.75
                high = state.anchor_size * _MAX_SCALE / 1.34
                size = np.clip(proposed, low, high)
                score = ncc_score
            elif orb is not None:
                accepted = True
                center = np.asarray(orb["center"], dtype=np.float64)
                size = state.size * orb["scale"]
                score = float(orb["score"])

            # 尺寸守卫：变化过大说明跟错了目标，宁可判丢也不放大错框
            anchor_ref = state.size
            if accepted:
                ratio = float(size[0] / max(1e-6, anchor_ref[0]))
                if not (_MIN_SCALE <= ratio <= _MAX_SCALE):
                    accepted = False

            if not accepted:
                state.coast += 1
                stats["coasted"] += 1
                points[qi, index] = predicted.astype(np.float32)
                confidence[qi, index] = 0.0
                visible[qi, index] = False
                if is_box and sizes is not None:
                    sizes[qi, index] = state.size.astype(np.float32)
                self._emit(index, 0.0)
                state.last_gray = frame_gray
                if state.coast > self.max_coast:
                    stats["lost_at"] = index
                    break
                continue

            # 4) ECC 亚像素精修：仅在高置信帧，且只在让互相关变好时采纳
            if self.ecc_enabled and score >= self.thr_subpixel:
                refined = self._ecc_refine(cv2, frame_gray, state.template, center, size)
                if refined is not None:
                    center = refined

            # 5) 边界守卫：框中心跑到画面外就直接判丢
            if not (
                0.0 <= center[0] < width and 0.0 <= center[1] < height
            ):
                state.coast += 1
                stats["coasted"] += 1
                points[qi, index] = state.center.astype(np.float32)
                confidence[qi, index] = 0.0
                visible[qi, index] = False
                self._emit(index, 0.0)
                state.last_gray = frame_gray
                if state.coast > self.max_coast:
                    stats["lost_at"] = index
                    break
                continue

            conf = _clip01(0.72 * score + 0.28 * lk_ratio)
            state.center = center
            state.size = size
            state.coast = 0
            stats["accepted"] += 1
            points[qi, index] = center.astype(np.float32)
            confidence[qi, index] = conf
            visible[qi, index] = True
            if is_box and sizes is not None:
                sizes[qi, index] = size.astype(np.float32)

            # 6) 模板自适应：只在高置信帧轻微混入，避免被遮挡帧污染；
            #    尺寸漂移超过 6% 时把旧模板重采样到新尺寸，保证模板与框同尺度
            if score >= self.thr_continue and self.template_update > 0.0:
                fresh = self._extract_patch(cv2, frame_gray, center, size)
                if fresh is not None:
                    if fresh.shape == state.template.shape:
                        state.template = (
                            (1.0 - self.template_update) * state.template
                            + self.template_update * fresh
                        )
                    elif fresh.shape[0] >= 6 and fresh.shape[1] >= 6:
                        resized = cv2.resize(
                            state.template, (fresh.shape[1], fresh.shape[0]),
                            interpolation=cv2.INTER_LINEAR,
                        )
                        state.template = (
                            (1.0 - self.template_update) * resized
                            + self.template_update * fresh
                        )
            self._emit(index, conf)
            state.last_gray = frame_gray

    def _emit(self, index: int, conf: float) -> None:
        """把逐帧置信度回吐给 AIPS 侧（UI 曲线用），回调异常一律吞掉。"""
        callback = self.on_frame
        if callback is None:
            return
        try:
            callback(int(index), float(conf))
        except Exception:  # noqa: BLE001 - 回调失败不能影响跟踪
            pass

    # -- 特征步骤 --------------------------------------------------------

    def _scale_candidates(self, is_box: bool) -> tuple[float, ...]:
        """返回本轮的尺度搜索候选（点查询与快速档只用 3 档）。"""
        if not is_box:
            return (1.0,)
        if not self.multiscale:
            steps = 3
        else:
            steps = self.scale_steps
        if steps <= 1 or self.scale_range <= 0.0:
            return (1.0,)
        return tuple(float(v) for v in np.linspace(1.0 - self.scale_range, 1.0 + self.scale_range, steps))

    def _lk_predict(
        self,
        cv2: Any,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        center: np.ndarray,
        size: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        """金字塔 LK 光流：返回 ``(预测中心, 内点比例, 尺度比)``。

        在上一帧框内铺 ``n x n`` 网格点，追踪到当前帧：位移取中位数得到
        中心预测，点云展布（到质心的均方根距离）之比得到**尺度比**。
        MAD 之外的位移视为外点剔除，内点比例作为运动一致性证据。
        """
        height, width = prev_gray.shape[:2]
        n = self.lk_max_corners
        half_w = max(2.0, size[0] * 0.32)
        half_h = max(2.0, size[1] * 0.32)
        xs = np.linspace(center[0] - half_w, center[0] + half_w, n)
        ys = np.linspace(center[1] - half_h, center[1] + half_h, n)
        grid = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
        inside = (
            (grid[:, 0] >= 2)
            & (grid[:, 0] <= width - 3)
            & (grid[:, 1] >= 2)
            & (grid[:, 1] <= height - 3)
        )
        grid = grid[inside]
        if grid.shape[0] < 3:
            return center, 0.0, 1.0

        # LK 只接受 CV_8U（opencv 5.x 会断言 depth==CV_8U），必须传原 uint8 灰度
        prev_f = np.ascontiguousarray(prev_gray, dtype=np.uint8)
        cur_f = np.ascontiguousarray(cur_gray, dtype=np.uint8)
        try:
            moved, status, _err = cv2.calcOpticalFlowPyrLK(
                prev_f,
                cur_f,
                grid.reshape(-1, 1, 2),
                None,
                winSize=(21, 21),
                maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
            )
        except Exception:  # noqa: BLE001 - 光流失败时退化为"不动"
            return center, 0.0, 1.0
        if moved is None or status is None:
            return center, 0.0, 1.0

        ok = status.reshape(-1).astype(bool)
        if ok.sum() < self.min_inliers:
            return center, 0.0, 1.0
        prev_pts = grid[ok].astype(np.float64)
        cur_pts = moved.reshape(-1, 2)[ok].astype(np.float64)
        deltas = cur_pts - prev_pts
        median = np.median(deltas, axis=0)
        deviation = np.linalg.norm(deltas - median, axis=1)
        mad = float(np.median(deviation))
        keep = deviation <= max(1.5, 3.0 * mad + 0.5)
        inliers = int(keep.sum())
        if inliers < self.min_inliers:
            return center, 0.0, 1.0
        shift = np.median(deltas[keep], axis=0)
        ratio = _clip01(inliers / float(grid.shape[0]))

        # 尺度比：内点点云展布之比（刚体近似），单帧限制在 ±8% 内防止噪声放大
        scale = 1.0
        prev_in = prev_pts[keep]
        cur_in = cur_pts[keep]
        if len(prev_in) >= 3:
            prev_spread = float(
                np.sqrt(np.mean(np.sum((prev_in - prev_in.mean(axis=0)) ** 2, axis=1)))
            )
            cur_spread = float(
                np.sqrt(np.mean(np.sum((cur_in - cur_in.mean(axis=0)) ** 2, axis=1)))
            )
            if prev_spread > 1.5 and cur_spread > 1e-6:
                scale = float(np.clip(cur_spread / prev_spread, 0.92, 1.08))
        return center + shift, ratio, scale

    def _match_region(
        self,
        cv2: Any,
        gray: np.ndarray,
        template: np.ndarray,
        predicted: np.ndarray,
        size: np.ndarray,
        scale_candidates: tuple[float, ...],
    ) -> tuple[float, np.ndarray, float]:
        """多尺度灰度归一化互相关匹配。

        Returns:
            ``(最佳分数, 最佳中心, 最佳尺度比)``；搜索窗完全越界时返回 ``(0, predicted, 1)``。
        """
        height, width = gray.shape[:2]
        th, tw = template.shape[:2]
        pad_x = int(max(6.0, self.search_padding * size[0]))
        pad_y = int(max(6.0, self.search_padding * size[1]))
        x0 = max(0, int(round(predicted[0] - tw / 2.0)) - pad_x)
        y0 = max(0, int(round(predicted[1] - th / 2.0)) - pad_y)
        x1 = min(width, int(round(predicted[0] + tw / 2.0)) + pad_x)
        y1 = min(height, int(round(predicted[1] + th / 2.0)) + pad_y)
        if x1 - x0 < tw or y1 - y0 < th:
            return 0.0, predicted, 1.0
        window = gray[y0:y1, x0:x1].astype(np.float32)

        best_score = -1.0
        best_center = predicted
        best_ratio = 1.0
        for ratio in scale_candidates:
            if abs(ratio - 1.0) < 1e-6:
                tpl = template
            else:
                new_w = max(4, int(round(tw * ratio)))
                new_h = max(4, int(round(th * ratio)))
                if new_w > window.shape[1] or new_h > window.shape[0]:
                    continue
                tpl = cv2.resize(template, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            if tpl.shape[0] > window.shape[0] or tpl.shape[1] > window.shape[1]:
                continue
            try:
                result = cv2.matchTemplate(window, tpl, cv2.TM_CCOEFF_NORMED)
                _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result)
            except Exception:  # noqa: BLE001 - 退化模板（全平）时跳过该尺度
                continue
            if not math.isfinite(max_val):
                continue
            score = _clip01(max_val)
            if score > best_score:
                best_score = score
                best_center = np.array(
                    [x0 + max_loc[0] + tpl.shape[1] / 2.0, y0 + max_loc[1] + tpl.shape[0] / 2.0],
                    dtype=np.float64,
                )
                best_ratio = float(ratio)
        if best_score < 0.0:
            return 0.0, predicted, 1.0
        return best_score, best_center, best_ratio

    def _orb_relocate(
        self,
        cv2: Any,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        center: np.ndarray,
        size: np.ndarray,
    ) -> dict[str, Any] | None:
        """ORB 特征全局重定位：上一帧框内特征 → 当前帧整帧匹配 → 相似变换。

        Returns:
            ``{"center", "scale", "score"}`` 或 ``None``（特征不足/拟合失败）。
        """
        height, width = prev_gray.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)
        x0 = max(0, int(round(center[0] - size[0] / 2.0)))
        y0 = max(0, int(round(center[1] - size[1] / 2.0)))
        x1 = min(width, int(round(center[0] + size[0] / 2.0)))
        y1 = min(height, int(round(center[1] + size[1] / 2.0)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        mask[y0:y1, x0:x1] = 255

        try:
            orb = cv2.ORB_create(nfeatures=400, fastThreshold=12)
            kp_prev, des_prev = orb.detectAndCompute(prev_gray, mask)
            if des_prev is None or len(kp_prev) < 6:
                return None
            kp_cur, des_cur = orb.detectAndCompute(cur_gray, None)
            if des_cur is None or len(kp_cur) < 8:
                return None
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            knn = matcher.knnMatch(des_prev, des_cur, k=2)
        except Exception:  # noqa: BLE001 - ORB 不可用时安静退化为"无法重定位"
            return None

        good: list[Any] = []
        for pair in knn:
            if len(pair) < 2:
                continue
            first, second = pair[0], pair[1]
            if first.distance < 0.78 * max(1e-6, second.distance):
                good.append(first)
        if len(good) < 8:
            return None

        src = np.float32([kp_prev[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp_cur[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        try:
            matrix, inliers = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=2000, confidence=0.995
            )
        except Exception:  # noqa: BLE001
            return None
        if matrix is None:
            return None
        inlier_mask = np.ones(len(good), dtype=bool) if inliers is None else inliers.reshape(-1).astype(bool)
        inlier_ratio = _clip01(float(inlier_mask.sum()) / float(len(good)))
        if inlier_mask.sum() < 6:
            return None

        scale = float(math.hypot(float(matrix[0, 0]), float(matrix[1, 0])))
        if not math.isfinite(scale) or scale <= 0.05:
            return None
        mapped = matrix @ np.array([center[0], center[1], 1.0], dtype=np.float64)
        score = _clip01(inlier_ratio * min(1.0, len(good) / 40.0) * 1.6)
        return {"center": mapped[:2], "scale": scale, "score": score}

    def _ecc_refine(
        self,
        cv2: Any,
        gray: np.ndarray,
        template: np.ndarray,
        center: np.ndarray,
        size: np.ndarray,
    ) -> np.ndarray | None:
        """ECC 平移精修：只在精修后互相关变好时返回新中心，否则 ``None``。"""
        if self.subpixel_rounds <= 0:
            return None
        height, width = gray.shape[:2]
        th, tw = template.shape[:2]
        x0 = int(round(center[0] - tw / 2.0))
        y0 = int(round(center[1] - th / 2.0))
        if x0 < 0 or y0 < 0 or x0 + tw > width or y0 + th > height:
            return None
        window = gray[y0 : y0 + th, x0 : x0 + tw].astype(np.float32)
        if float(np.std(window)) < 1e-3 or float(np.std(template)) < 1e-3:
            return None

        try:
            warp = np.eye(2, 3, dtype=np.float32)
            criteria = (
                cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                min(50, 10 * self.subpixel_rounds),
                1e-4,
            )
            _cc, warp = cv2.findTransformECC(
                template, window, warp, cv2.MOTION_TRANSLATION, criteria, None, 3
            )
        except Exception:  # noqa: BLE001 - ECC 不收敛就放弃这一帧的精修
            return None

        dx = float(warp[0, 2])
        dy = float(warp[1, 2])
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return None
        if abs(dx) > max(2.0, size[0] * 0.2) or abs(dy) > max(2.0, size[1] * 0.2):
            return None

        # 实证守卫：精修后必须真的更容易匹配上，否则保持原中心（防 ECC 符号/收敛问题）
        candidate = np.array([center[0] - dx, center[1] - dy], dtype=np.float64)
        before = self._local_ncc(cv2, gray, template, center)
        after = self._local_ncc(cv2, gray, template, candidate)
        if after <= before + 1e-4:
            return None
        return candidate

    def _local_ncc(
        self, cv2: Any, gray: np.ndarray, template: np.ndarray, center: np.ndarray
    ) -> float:
        """在 ``center`` 处直接切块与模板做一次互相关，用于精修前后对比。"""
        height, width = gray.shape[:2]
        th, tw = template.shape[:2]
        x0 = int(round(center[0] - tw / 2.0))
        y0 = int(round(center[1] - th / 2.0))
        if x0 < 0 or y0 < 0 or x0 + tw > width or y0 + th > height:
            return -1.0
        patch = gray[y0 : y0 + th, x0 : x0 + tw].astype(np.float32)
        if float(np.std(patch)) < 1e-3:
            return -1.0
        try:
            result = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
            return float(result[0, 0])
        except Exception:  # noqa: BLE001
            return -1.0

    # -- 统计 ------------------------------------------------------------

    def _summarise(
        self,
        per_query: list[dict[str, Any]],
        confidence: np.ndarray,
        visible: np.ndarray,
        sizes: np.ndarray | None,
        n_frames: int,
        start: int,
        end: int,
    ) -> dict[str, Any]:
        """汇总覆盖率、均值置信度、尺度漂移与重定位次数，供报告与 UI 使用。"""
        span = max(1, end - start)
        coverage = float(visible.any(axis=0)[start:end].sum()) / float(span)
        conf_span = confidence[:, start:end]
        mean_conf = float(conf_span[conf_span > 0].mean()) if (conf_span > 0).any() else 0.0
        summary: dict[str, Any] = {
            "tracker": self.name,
            "queries": len(per_query),
            "frame_range": [int(start), int(end)],
            "frame_coverage": round(coverage, 4),
            "mean_confidence": round(mean_conf, 4),
            "rematches": int(sum(item.get("rematches", 0) for item in per_query)),
            "coasted_frames": int(sum(item.get("coasted", 0) for item in per_query)),
            "lost_at": [item.get("lost_at") for item in per_query],
            "per_query_accepted": [int(item.get("accepted", 0)) for item in per_query],
        }
        if sizes is not None and sizes.size:
            finite = np.zeros((0, 2), dtype=np.float32)
            for row in sizes:
                candidate = row[np.isfinite(row[:, 0])]
                if candidate.size:
                    finite = candidate
                    break
            if finite.size:
                summary["box_size_first"] = [round(float(v), 2) for v in finite[0]]
                summary["box_size_last"] = [round(float(v), 2) for v in finite[-1]]
                summary["box_scale_change"] = round(
                    float(np.mean(finite[-1] / np.maximum(finite[0], 1e-6))), 4
                )
        return summary


def tracker_options_from_profile(profile: Any) -> dict[str, Any]:
    """把三档质量配置翻译成 :class:`RegionTrackTracker` 的构造参数。

    Args:
        profile: :class:`aips.quality.QualityProfile` 实例。

    Returns:
        可直接 ``RegionTrackTracker(**options)`` 的字典。
    """
    return {
        "thr_continue": float(profile.thr_continue),
        "thr_subpixel": float(profile.thr_subpixel),
        "thr_rematch": float(profile.thr_rematch),
        "ecc_enabled": bool(profile.ecc_enabled),
        "multiscale": bool(profile.multiscale),
        "subpixel_rounds": int(profile.subpixel_rounds),
        "scale_steps": max(5, int(profile.subpixel_rounds) * 4 + 1),
        "search_padding": 0.35 + 0.10 * float(profile.subpixel_rounds),
        "max_coast": 2 if profile.name == "fast" else (3 if profile.name == "balanced" else 4),
        "proxy_short_side": int(profile.proxy_short_side),
    }

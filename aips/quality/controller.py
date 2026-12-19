"""跟踪质量控制中枢：九类指标→0-1 可信度→七级策略闭环。

这是第三批的核心。``metrics.py`` 只负责「量」，本模块负责「判」和「修」：
每一帧先算综合可信度，再按阈值落到七级之一，并真正执行对应的补救动作
（而不是只在报告里写个标签）。

七级策略与触发条件
==================  ==================================================  ====================================
等级                含义                                                执行动作
==================  ==================================================  ====================================
``continue``        正常，无需干预                                       沿用跟踪结果；到关键帧间隔则在可信帧重设关键帧
``subpixel``        轻微漂移，尚未脱靶                                   金字塔LK + 模板 + ECC + RANSAC 亚像素精修
``keyframe``        明显漂移，旧关键帧已失效                              重定位并重配关键帧，后续指标换基座
``occluded``        短暂遮挡，目标不可见                                  记录不可见 + 速度衰减外推；继续尝试双向恢复
``relocalize``      目标重出，特征重匹配成功                              特征重匹配（ALIKED→SIFT→ORB→TAPIR）接回轨迹
``switch``          主跟踪器在异常片段上持续失败                          切备用跟踪器重算该片段
``failed``          全失败，无法自动修复                                  标记失败区间并给出人工修正提示
==================  ==================================================  ====================================

设计约束：
1. 七级按「代价从低到高」单向升级，任意一帧只会落在一级上（互斥），
2. 只有 ``failed`` 会留下失败区间，其余等级都必须产出可用坐标；
3. 所有补救动作都会被记录下来（方法、位移量、内点、前后可信度），
   因此报告里能看出「到底改了什么」，不会出现只改标签不修坐标的情况；
4. 纯 CPU、无 torch 可完整运行；深度路径不可用时降级到 SIFT/ORB 并注明。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from aips.quality.metrics import (
    METRIC_KEYS,
    METRIC_LABELS,
    FrameMetrics,
    MetricEvaluator,
    ProxyGeometry,
    identity_score,
    make_gray_reader,
    score_frame,
)
from aips.quality.profiles import QualityProfile
from aips.recover import RecoverEngine
from aips.refine import Refiner

# -- 七级 ----------------------------------------------------------------

LEVEL_CONTINUE = "continue"
LEVEL_SUBPIXEL = "subpixel"
LEVEL_KEYFRAME = "keyframe"
LEVEL_OCCLUDED = "occluded"
LEVEL_RELOCALIZE = "relocalize"
LEVEL_SWITCH = "switch"
LEVEL_FAILED = "failed"

LEVELS: tuple[str, ...] = (
    LEVEL_CONTINUE,
    LEVEL_SUBPIXEL,
    LEVEL_KEYFRAME,
    LEVEL_OCCLUDED,
    LEVEL_RELOCALIZE,
    LEVEL_SWITCH,
    LEVEL_FAILED,
)

LEVEL_LABELS: dict[str, str] = {
    LEVEL_CONTINUE: "正常继续",
    LEVEL_SUBPIXEL: "亚像素校正",
    LEVEL_KEYFRAME: "重配关键帧",
    LEVEL_OCCLUDED: "短暂遮挡",
    LEVEL_RELOCALIZE: "重匹配重定位",
    LEVEL_SWITCH: "切换备用跟踪器",
    LEVEL_FAILED: "失败待人工修正",
}

LEVEL_HINTS: dict[str, str] = {
    LEVEL_CONTINUE: "指标正常，沿用跟踪结果",
    LEVEL_SUBPIXEL: "轻微漂移，已在亚像素级精校回关键帧",
    LEVEL_KEYFRAME: "明显漂移，已重定位并以当前帧重配关键帧",
    LEVEL_OCCLUDED: "目标短暂不可见，正在有限预测并等待重出",
    LEVEL_RELOCALIZE: "目标重出，已通过特征重匹配接回轨迹",
    LEVEL_SWITCH: "主跟踪器在该片段持续失败，已切换备用跟踪器重算",
    LEVEL_FAILED: "所有路径均失败，该片段需人工修正",
}

GRADE_HIGH = "high"
GRADE_WATCH = "watch"
GRADE_LOW = "low"
GRADE_LOST = "lost"

GRADE_LABELS: dict[str, str] = {
    GRADE_HIGH: "高可信",
    GRADE_WATCH: "可接受",
    GRADE_LOW: "低可信",
    GRADE_LOST: "不可信",
}

# -- 报告结构 ------------------------------------------------------------


@dataclass
class FrameDecision:
    """单帧状态机结论。"""

    frame: int
    level: str
    grade: str
    confidence: float
    visible: bool
    source: str
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame": int(self.frame),
            "level": self.level,
            "level_label": LEVEL_LABELS.get(self.level, self.level),
            "grade": self.grade,
            "grade_label": GRADE_LABELS.get(self.grade, self.grade),
            "confidence": round(float(self.confidence), 4),
            "visible": bool(self.visible),
            "source": self.source,
            "reasons": list(self.reasons),
        }


@dataclass
class ControlResult:
    """控制器输出。``points`` 已折回源像素，可直接交给求解/平滑环节。"""

    points: np.ndarray
    confidence: np.ndarray
    visible: np.ndarray
    sizes: np.ndarray | None
    frames: list[FrameDecision]
    frame_range: tuple[int, int]
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    relocalizations: list[dict[str, Any]] = field(default_factory=list)
    refine_events: list[dict[str, Any]] = field(default_factory=list)
    switch_events: list[dict[str, Any]] = field(default_factory=list)
    occlusion_intervals: list[dict[str, Any]] = field(default_factory=list)
    failure_intervals: list[dict[str, Any]] = field(default_factory=list)
    metrics_sample: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    refiner: dict[str, Any] = field(default_factory=dict)
    recover: dict[str, Any] = field(default_factory=dict)

    @property
    def confidence_curve(self) -> list[float]:
        return [round(float(item.confidence), 4) for item in self.frames]

    @property
    def level_curve(self) -> list[str]:
        return [item.level for item in self.frames]

    def summary(self) -> dict[str, Any]:
        """写进 pipeline 报告的紧凑结构。"""
        return {
            "frame_range": list(self.frame_range),
            "stats": dict(self.stats),
            "levels": {
                level: {
                    "label": LEVEL_LABELS[level],
                    "hint": LEVEL_HINTS[level],
                    "count": int(self.stats.get("levels", {}).get(level, 0)),
                }
                for level in LEVELS
            },
            "confidence_curve": self.confidence_curve,
            "level_curve": self.level_curve,
            "keyframes": list(self.keyframes),
            "relocalizations": list(self.relocalizations),
            "refine_events": list(self.refine_events),
            "switch_events": list(self.switch_events),
            "occlusion_intervals": list(self.occlusion_intervals),
            "failure_intervals": list(self.failure_intervals),
            "metrics_sample": list(self.metrics_sample),
            "refiner": dict(self.refiner),
            "recover": dict(self.recover),
            "warnings": list(self.warnings),
        }


@dataclass
class _State:
    """逐帧状态机的可变状态。"""

    keyframe_frame: int
    keyframe_center: np.ndarray
    keyframe_size: np.ndarray | None
    last_center: np.ndarray | None = None
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    coast: int = 0
    occluded: bool = False
    occluded_from: int | None = None
    failed_from: int | None = None
    last_switch_at: int = -10**9
    switch_marks: list[dict[str, Any]] = field(default_factory=list)
    # 重定位重试退避：连续失败次数与上次尝试帧。失败区间里每帧都跑一次
    # 全图 SIFT/ORB 特征匹配是纯浪费（实测94 帧失败区间× 单次级1s
    # 报quality 阶段顶到 200s），因此挡1,2,3  帧的间隔逐步退避。
    recover_tries: int = 0
    last_recover_at: int = -10**9
    # 停滞计数：主跟踪器坐标连续不动的帧数（详见run() 中的停滞检测）。
    stall: int = 0


class QualityController:
    """九类指标 + 七级策略的逐帧控制器。"""

    # 身份分达到该值即认为「画面里这块确实是目标本身」，与位置轨迹无关。
    # relocalize（重出重定位）与切换备用跟踪器的采纳都以它为绝对证据门槛。
    IDENTITY_ACCEPT = 0.55
    # 低纹理目标的纯外观证据门槛（仅在特征证据不可用、即特征点< 4 时启用）
    APPEARANCE_NCC = 0.65
    APPEARANCE_VISIBILITY = 0.60

    # 主跟踪器自身失效、但目标仍在画面里的外观证据门槛：达到它就有理由立刻
    # 换备用跟踪器重算异常片段，而不必先耗完遮挡容忍窗口。
    SWITCH_EVIDENCE = 0.45

    # 失败区间内的重定位重试退避上限（帧）。连结n 次未命中后隔 min(n, 该值 帧再试。
    RECOVER_RETRY_MAX = 8
    # 锚定校准：以用户锁定的起始帧为「不可污染」的外观参照，周期性复核当前点。
    # 滚动关键帧会继承漂移——真值验收实测：目标漂到相邻 24px 周期纹理后，
    # 各项指标自洽、综合可信度仍有 0.95+，单帧误已5~14px 一路带到底。
    ANCHOR_GAP = 12
    ANCHOR_SCORE = 0.72
    # 遮挡期外推：速度按帧指数衰减，且单帧步长不超过目标短边的该比例。
    # 常数速度外推在合成真值场景里 15 帧累计漂 15px（err 份0.8px 恶化切20px），
    # 衰减后同场景累计级1.2 倍单帧速度，遮挡期不再越推越远。
    COAST_VELOCITY_DECAY = 0.55
    COAST_STEP_LIMIT = 0.12

    def __init__(
        self,
        profile: QualityProfile,
        *,
        metric_options: dict[str, Any] | None = None,
        refine_options: dict[str, Any] | None = None,
        recover_options: dict[str, Any] | None = None,
        backup_trackers: Sequence[str] | None = None,
        max_switches: int = 6,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.profile = profile
        self.metric_options = dict(metric_options or {})
        self.refine_options = dict(refine_options or {})
        self.recover_options = dict(recover_options or {})
        self.backup_trackers = tuple(
            backup_trackers if backup_trackers is not None else ("template", "correlation", "lk", "orb")
        )
        self.max_switches = int(max_switches)
        self.logger = logger or (lambda message: None)

        # 运行期上下文（run 内初始化，
        self._geometry: ProxyGeometry | None = None
        self._points: np.ndarray | None = None
        self._sizes: np.ndarray | None = None
        self._confidence: np.ndarray | None = None
        self._visible: np.ndarray | None = None
        self._evaluator: MetricEvaluator | None = None
        self._main = 0
        # 最近一次「可信」位置（继续/精校档），恢复链路以它为搜索基准
        self._trusted: dict[str, Any] | None = None
        # 逐帧「外观已验证可信」标记：只有这些帧的局部图才能当重定位参考模板。
        # 缺失该标记时不区分真假地把关键帧转到当前帧，会把被遮挡全黑帧当成模束
        # （实测症状：参考图特征效0，SIFT/ORB 永远 0 对匹配，relocalize 恒为 0）。
        self._verified: np.ndarray | None = None

    # -- 对外入口 --------------------------------------------------------
    def run(
        self,
        video: Any,
        queries: Sequence[Any],
        result: Any,
        *,
        frame_range: Sequence[int] | None = None,
        progress: Callable[..., None] | None = None,
        main_index: int = 0,
    ) -> ControlResult:
        """对一次跟踪结果做质量控制。

        Args:
            video: ``VideoSource``。
            queries: 传给跟踪器的查询（切换备用跟踪器时复用）。
            result: 跟踪器的 ``TrackResult``。
            frame_range: 只处理该区间；默认全片。
            progress: 进度回调，接可``fraction`` 或``(done, total)``。
            main_index: 作为「目标点」的索引，其余点充当辅助点。
        """
        points_src = np.asarray(result.points, dtype=np.float64)
        if points_src.ndim != 3 or points_src.shape[2] != 2:
            raise ValueError(f"points 形状应为 [N, T, 2]，实际{points_src.shape}")
        n_points, n_frames = points_src.shape[0], points_src.shape[1]

        geometry = ProxyGeometry.build(
            getattr(video, "width", 0) or 1,
            getattr(video, "height", 0) or 1,
            self.profile.proxy_short_side,
        )
        self._geometry = geometry
        scale = float(geometry.scale)
        self._points = points_src * scale
        sizes_src = None if getattr(result, "sizes", None) is None else np.asarray(result.sizes, dtype=np.float64)
        self._sizes = None if sizes_src is None else sizes_src * scale
        self._confidence = np.array(result.confidence, dtype=np.float64, copy=True)
        self._visible = np.array(result.visible, dtype=bool, copy=True)
        self._verified = np.zeros(int(n_frames), dtype=bool)
        self._main = int(main_index) if 0 <= int(main_index) < n_points else 0

        start, end = self._resolve_range(frame_range, n_frames)
        if end <= start:
            raise ValueError(f"frame_range 非法：{(start, end)}")

        gray = make_gray_reader(video, geometry)
        self._evaluator = MetricEvaluator(
            geometry,
            gray,
            self._points,
            self._sizes,
            main_index=self._main,
            options=self.metric_options,
        )
        refiner = Refiner(
            geometry,
            gray,
            {
                "subpixel_rounds": self.profile.subpixel_rounds,
                "ecc_enabled": self.profile.ecc_enabled,
                "multiscale": self.profile.multiscale,
                # 亚像素精校的修正量上限：max(12px, 模板半宽 × 2)。
                # 默认 3.0 会把 47px 的越级跳变当成「亚像素修正」采纳（实测
                # mean_shift 10.9px / max 47.9px，等于把锁点拽离目标），
                # 收紧切2.0 后只有方向一致的小幅漂移才会被精校拉回，
                # 大位移仍交由「明显漂移→重配关键帧」处理。
                "max_shift_ratio": 2.0,
                **self.refine_options,
            },
        )
        recover = RecoverEngine(geometry, gray, self.recover_options, video=video)

        fps = float(getattr(video, "fps", 0.0) or 0.0) or 30.0
        max_coast = int(
            max(3, min(self.profile.buffer_frames, round(self.profile.rerelocalize_seconds * fps)))
        )

        # 关键帧：优先取区间首帧，若其坐标缺失则退到最近的有限帧
        kf_frame = self._first_finite(start, end)
        kf_center = np.array(self._points[self._main, kf_frame], dtype=np.float64)
        kf_size = self._size_at(kf_frame)
        self._evaluator.set_keyframe(kf_frame, kf_center, kf_size)

        state = _State(
            keyframe_frame=kf_frame,
            keyframe_center=kf_center,
            keyframe_size=kf_size,
            last_center=None,
            velocity=np.zeros(2, dtype=np.float64),
        )
        self._anchor_frame: int | None = int(kf_frame)
        self._anchor_center = np.asarray(kf_center, dtype=np.float64).copy()
        self._anchor_check = int(kf_frame)

        decisions: list[FrameDecision] = []
        keyframes: list[dict[str, Any]] = [
            {
                "frame": int(kf_frame),
                "center": [round(float(v), 3) for v in kf_center],
                "reason": "初始关键帧",
                "index": 0,
            }
        ]
        relocalizations: list[dict[str, Any]] = []
        refine_events: list[dict[str, Any]] = []
        switch_events: list[dict[str, Any]] = []
        occlusion_intervals: list[dict[str, Any]] = []
        failure_intervals: list[dict[str, Any]] = []
        warnings: list[str] = []
        metrics_sample: list[dict[str, Any]] = []

        total = end - start
        sample_stride = max(1, int(math.ceil(total / 4000.0)))
        recent: list[np.ndarray] = []

        for f in range(start, end):
            size = self._size_at(f)
            center_now = self._point_at(f)
            base = center_now
            if base is None or not np.all(np.isfinite(base)):
                base = self._predict(state)

            metrics, confidence, subs = self._probe(f, base)
            assert self._geometry is not None
            identity = identity_score(metrics, self._geometry)
            tracker_gap = bool(
                center_now is None
                or not np.all(np.isfinite(center_now))
                or not bool(self._visible[self._main, f])
            )
            if tracker_gap and f != kf_frame and identity < self.IDENTITY_ACCEPT:
                # 跟踪器自身判定缺失不可见时，几何预测再漂亮也不能算「正常。
                cap = max(0.05, float(self.profile.thr_rematch) * 0.75)
                if confidence > cap:
                    confidence = cap
                if metrics.visibility is not None:
                    metrics.visibility = min(float(metrics.visibility), 0.15)
            # 目标重出：跟踪器仍报缺失，但外观证据（相似度/内点/特征数）已经确认
            # 这一帧的画面块就是目标本身——这正是「短暂离开后重新进入画面」，
            # 必须起relocalize 收口，不能继续按不可见压可信度。
            reappear = bool(
                tracker_gap
                and f != kf_frame
                and state.occluded
                and identity >= self.IDENTITY_ACCEPT
            )
            reasons: list[str] = []
            source = "tracker" if center_now is not None and np.all(np.isfinite(center_now)) else "predict"
            center_final = base
            level = LEVEL_CONTINUE

            if f == kf_frame:
                confidence = max(confidence, 0.99)
                reasons.append("锚点/关键帧所在帧")
                source = "anchor"
            elif reappear:
                level, center_final, confidence, source = self._relocalize_reappear(
                    f,
                    state,
                    base,
                    size,
                    metrics,
                    identity,
                    confidence,
                    dict(
                        refiner=refiner,
                        recover=recover,
                        warnings=warnings,
                        relocs=relocalizations,
                        switches=switch_events,
                        occlusions=occlusion_intervals,
                        failures=failure_intervals,
                        keyframes=keyframes,
                        max_coast=max_coast,
                        end=end,
                    ),
                    reasons,
                )
            else:
                # 停滞检测：主跟踪器给出的坐标连续不动、可信度又不够高，说明点已不在目标上。
                # 真值场景实测：遮挡重出后坐标卡在(271.7,141.0) 长达 30 帧，conf 0.620
                # 反复落在 [thr_subpixel, thr_continue)，精校因修正量上限拒绝执行，于是每帧
                # 都把错误坐标存成「可信」，点永久冻结、relocalize 再也不触发。
                # 这里把这类帧强制降级到遮挡重定位链路。
                moved = 0.0
                if (
                    state.last_center is not None
                    and center_final is not None
                    and np.all(np.isfinite(center_final))
                ):
                    moved = float(
                        np.linalg.norm(
                            np.asarray(center_final, dtype=np.float64)
                            - np.asarray(state.last_center, dtype=np.float64)
                        )
                    )
                if moved < 0.35:
                    state.stall += 1
                else:
                    state.stall = 0
                # 连续 2 帧坐标几乎不动即视为停滞：真值场景里目标本身是抖动的，
                # 「点完全不动」只有两种可能——目标恰好静止，或跟踪器卡住。
                # 后者交给下面的重新捕获精修去证伪，前者精修会给出 0 位移、被判失败后
                # 保持原坐标并进入正常的遮挡重定位链路，代价可控。
                stalled = state.stall >= 2
                if stalled:
                    reasons.append(
                        f"跟踪停滞：连续{state.stall} 帧坐标几乎不动（{moved:.2f}px）"
                        f"，可信度 {confidence:.3f}，尝试放宽窗口重新捕获",
                    )
                    # 停滞重新捕获：把修正量上限放宽到「半个目标尺寸」以内再精修一次。
                    # 常规精修只吃 3.6px 以内的轻微漂移，而停滞往往明5~20px 的
                    # 慢漂移，靠常规精修永远修不回来（真值验收实测：卡在错误位置
                    # 5~13 帧、单帧误已5~17px）。
                    ref_box = size if size is not None else state.keyframe_size
                    half = 0.0
                    if ref_box is not None:
                        arr = np.asarray(ref_box, dtype=np.float64).reshape(-1)
                        if arr.size and np.any(np.isfinite(arr)):
                            half = float(np.nanmax(arr)) * 0.5
                    limit = max(3.0, half * 0.6)
                    rescued, conf_try, detail, shift = self._do_refine(
                        f, state, center_final, size, refiner, shift_limit=limit
                    )
                    if rescued is not None and shift > 0.5:
                        center_final = rescued
                        confidence = float(conf_try)
                        reasons.append(f"停滞重新捕获：{detail}（窗口上限 {limit:.1f}px）")
                        refine_events.append(
                            {
                                "frame": int(f),
                                "method": "reacquire",
                                "shift_px": round(float(shift), 4),
                                "confidence": round(float(confidence), 4),
                                "note": detail,
                            }
                        )
                        self._mark_verified(f, confidence, metrics)
                        state.coast = 0
                        state.stall = 0
                        stalled = False
                        source = "refiner"
                    else:
                        reasons.append(f"停滞重新捕获未成功：{detail}")
                if confidence >= self.profile.thr_continue and not stalled:
                    reasons.append(f"综合可信度{confidence:.3f} ≥{self.profile.thr_continue:.2f}")
                    self._store(f, center_final, confidence, True)
                    self._trusted = {
                        "frame": int(f),
                        "center": np.asarray(center_final, dtype=np.float64).copy(),
                        "size": None if size is None else np.asarray(size, dtype=np.float64).copy(),
                    }
                    self._mark_verified(f, confidence, metrics)
                    state.coast = 0
                    if state.occluded:
                        self._close_occlusion(state, f, occlusion_intervals)
                    # 关键帧按间隔刷新，保证「与可信关键帧一致性」这项指标不会一路漂
                    if f - state.keyframe_frame >= max(5, int(self.profile.keyframe_interval / 2)):
                        keyframes.append(self._rotate_keyframe(state, f, center_final, size, "定期刷新"))
                elif confidence >= self.profile.thr_subpixel and not stalled:
                    level = LEVEL_SUBPIXEL
                    reasons.append(
                        f"综合可信度{confidence:.3f} 落在 [{self.profile.thr_subpixel:.2f}, {self.profile.thr_continue:.2f})"
                    )
                    center_final, confidence, detail, shift = self._do_refine(
                        f, state, center_final, size, refiner
                    )
                    reasons.append(detail)
                    refine_events.append(
                        {
                            "frame": int(f),
                            "method": detail.split(" ")[0],
                            "shift_px": round(float(shift), 4),
                            "confidence": round(float(confidence), 4),
                            "note": detail,
                        }
                    )
                    self._store(f, center_final, confidence, True)
                    source = "refiner"
                    self._mark_verified(f, confidence, metrics)
                    state.coast = 0
                    if state.occluded:
                        self._close_occlusion(state, f, occlusion_intervals)
                elif confidence >= self.profile.thr_rematch and not stalled:
                    level = LEVEL_KEYFRAME
                    reasons.append(
                        f"综合可信度{confidence:.3f} 落在 [{self.profile.thr_rematch:.2f}, {self.profile.thr_subpixel:.2f})"
                    )
                    recovered, confidence, notes = self._do_recover(
                        f, state, base, size, recover, relocalizations
                    )
                    if recovered is not None:
                        center_final = recovered
                    reasons.extend(notes)
                    keyframes.append(self._rotate_keyframe(state, f, center_final, size, "明显漂移后重配"))
                    self._store(f, center_final, confidence, True)
                    source = "recover" if recovered is not None else "tracker"
                    state.coast = 0
                    if state.occluded:
                        self._close_occlusion(state, f, occlusion_intervals)
                else:
                    # 低可信/ 不可见：遮挡 →重定位→切换 →失败
                    level, center_final, confidence, source = self._escalate(
                        f,
                        state,
                        base,
                        size,
                        confidence,
                        metrics,
                        dict(
                            refiner=refiner,
                            recover=recover,
                            video=video,
                            queries=queries,
                            relocs=relocalizations,
                            switches=switch_events,
                            occlusions=occlusion_intervals,
                            failures=failure_intervals,
                            keyframes=keyframes,
                            max_coast=max_coast,
                            end=end,
                            warnings=warnings,
                        ),
                        reasons,
                    )

            # 锚定校准：以「用户锁定的起始帧」为不可污染的外观参照，周期性在当前点
            # 附近做一次模板复核。滚动关键帧会继承漂移（自洽的错），只有回到起点锚点
            # 才能证伪它；只在可见、非遮挡/失败/重定位帧上做，避免打扰恢复链路。
            if (
                self._anchor_frame is not None
                and level not in (LEVEL_OCCLUDED, LEVEL_FAILED, LEVEL_RELOCALIZE, LEVEL_SWITCH)
                and center_final is not None
                and np.all(np.isfinite(center_final))
                and f - self._anchor_check >= self.ANCHOR_GAP
            ):
                self._anchor_check = f
                box = size if size is not None else kf_size
                half = 0.0
                if box is not None:
                    arr = np.asarray(box, dtype=np.float64).reshape(-1)
                    if arr.size and np.any(np.isfinite(arr)):
                        half = float(np.nanmax(arr)) * 0.5
                limit = max(6.0, half * 0.75)
                anchored = refiner.refine(
                    f,
                    self._anchor_frame,
                    self._anchor_center,
                    box,
                    expect_center=center_final,
                    shift_limit_px=limit,
                )
                if bool(anchored.ok) and float(anchored.score) >= self.ANCHOR_SCORE:
                    pull = float(
                        np.linalg.norm(
                            np.asarray(anchored.center, dtype=np.float64)
                            - np.asarray(center_final, dtype=np.float64)
                        )
                    )
                    if pull > 2.0:
                        center_final = np.asarray(anchored.center, dtype=np.float64)
                        refine_events.append(
                            {
                                "frame": int(f),
                                "method": "anchor",
                                "shift_px": round(pull, 4),
                                "confidence": round(float(confidence), 4),
                                "note": (
                                    f"锚定校准：与起始锚点相关 {float(anchored.score):.2f} "
                                    f"回拉 {pull:.1f}px"
                                ),
                            }
                        )
                        reasons.append(
                            f"锚定校准回拉 {pull:.1f}px（相关{float(anchored.score):.2f}，窗可{limit:.1f}px）"
                        )
                        self._store(f, center_final, confidence, True)
                        source = "anchor"
            confidence = float(min(1.0, max(0.0, confidence)))
            grade = self._grade(confidence)
            visible_flag = bool(center_final is not None and np.all(np.isfinite(center_final)))
            if level in (LEVEL_OCCLUDED, LEVEL_FAILED):
                visible_flag = False
            decisions.append(
                FrameDecision(
                    frame=f,
                    level=level,
                    grade=grade,
                    confidence=confidence,
                    visible=visible_flag,
                    source=source,
                    reasons=reasons,
                )
            )
            if center_final is not None and np.all(np.isfinite(center_final)):
                recent.append(np.asarray(center_final, dtype=np.float64))
                if len(recent) > 4:
                    recent.pop(0)
                if len(recent) >= 2:
                    state.velocity = (recent[-1] - recent[-2]) * 0.8
                state.last_center = recent[-1]
            if f % sample_stride == 0:
                record = metrics.as_dict()
                record["confidence"] = round(confidence, 4)
                record["level"] = level
                record["subs"] = {key: subs.get(key) for key in METRIC_KEYS}
                metrics_sample.append(record)
            self._emit(progress, f - start + 1, total)

        # 收尾：未闭合的遮挡失败区间
        if state.occluded and state.occluded_from is not None:
            occlusion_intervals.append(
                {
                    "start": int(state.occluded_from),
                    "end": int(end - 1),
                    "frames": int(end - state.occluded_from),
                    "affected": RELATIVE_TAIL,
                }
            )
            state.occluded = False
        if state.failed_from is not None:
            if failure_intervals and failure_intervals[-1].get("start") == int(state.failed_from):
                failure_intervals[-1]["end"] = int(end - 1)
                failure_intervals[-1]["frames"] = int(end - state.failed_from)
                failure_intervals[-1]["reason"] = "连续低可信且重定位/备用跟踪均未恢复，区间结束时仍未恢复"
            else:
                failure_intervals.append(
                    {
                        "start": int(state.failed_from),
                        "end": int(end - 1),
                        "frames": int(end - state.failed_from),
                        "reason": "区间结束时仍未恢复",
                        "action": LEVEL_HINTS[LEVEL_FAILED],
                    }
                )
            state.failed_from = None

        if failure_intervals:
            warnings.append(
                f"存在 {len(failure_intervals)} 段失败区间，需要手动修正："
                + "、".join(f"[{item['start']}-{item['end']}]" for item in failure_intervals)
            )

        result_points = self._points / scale if scale else self._points
        result_conf = np.clip(np.asarray(self._confidence, dtype=np.float32), 0.0, 1.0)
        result_conf = np.nan_to_num(result_conf, nan=0.0, posinf=1.0, neginf=0.0)
        stats = self._build_stats(decisions, keyframes, relocalizations, refine_events, switch_events,
                                  occlusion_intervals, failure_intervals)
        return ControlResult(
            points=result_points.astype(np.float32),
            confidence=result_conf,
            visible=np.asarray(self._visible, dtype=bool),
            sizes=None if sizes_src is None else np.asarray(sizes_src, dtype=np.float32),
            frames=decisions,
            frame_range=(start, end),
            keyframes=keyframes,
            relocalizations=relocalizations,
            refine_events=refine_events,
            switch_events=switch_events,
            occlusion_intervals=occlusion_intervals,
            failure_intervals=failure_intervals,
            metrics_sample=metrics_sample,
            warnings=warnings,
            stats=stats,
            refiner=refiner.summary(),
            recover=recover.summary(),
        )

    # -- 七级中的补救动作 ------------------------------------------------
    def _do_refine(
        self,
        frame: int,
        state: _State,
        center: np.ndarray | None,
        size: np.ndarray | None,
        refiner: Refiner,
        shift_limit: float | None = None,
    ) -> tuple[np.ndarray | None, float, str, float]:
        if center is None:
            return None, 0.0, "无可用起点，跳过精校", 0.0
        _, conf_before, _ = self._probe(frame, center)
        result = refiner.refine(
            frame,
            state.keyframe_frame,
            state.keyframe_center,
            size if size is not None else state.keyframe_size,
            expect_center=center,
            shift_limit_px=shift_limit,
        )
        shift = float(math.hypot(result.dx, result.dy)) if result.ok else 0.0
        if not result.ok:
            self._store(frame, center, conf_before, True)
            return center, conf_before, f"精校未采用（{result.reason}）", 0.0
        _, conf_after, _ = self._probe(frame, result.center)
        if conf_after <= conf_before + 1e-4:
            self._store(frame, center, conf_before, True)
            return center, conf_before, (
                f"{result.method} 精校后可信度 {conf_after:.3f} 未提升（原{conf_before:.3f} "
            ), 0.0
        self._store(frame, result.center, conf_after, True)
        return result.center, conf_after, (
            f"{result.method} 精校 {shift:.2f}px，可信度 {conf_before:.3f}→{conf_after:.3f}"
        ), shift

    def _do_recover(
        self,
        frame: int,
        state: _State,
        expect: np.ndarray | None,
        size: np.ndarray | None,
        recover: RecoverEngine,
        relocs: list[dict[str, Any]],
    ) -> tuple[np.ndarray | None, float, list[str]]:
        notes: list[str] = []
        # 记账：本帧真的发起了一次重定位尝试（供失败区间退避使用）
        state.recover_tries += 1
        state.last_recover_at = int(frame)
        metrics_before, conf_before, _ = self._probe(frame, expect)
        result = recover.recover(
            frame,
            state.keyframe_frame,
            state.keyframe_center,
            expect_center=expect,
            size=size if size is not None else state.keyframe_size,
        )
        if not result.ok:
            self._store(frame, expect, conf_before, True)
            notes.append(f"重定位失败（{result.reason}）")
            return None, conf_before, notes
        metrics_after, conf_after, _ = self._probe(frame, result.center)
        assert self._geometry is not None
        # 判定口径修正：坐标被冻结/外推时，motion_jump、keyframe_consistency、fb_error 等
        # 「连续性」指标会因为坐标几乎不动而虚高，直接拿综合可信度比较，会让真正命中的
        # 特征重匹配永远通不过（历史现象：ORB/SIFT 命中 96 次、relocalize 恒为 0）。
        # 因此这里改用「身份分」——只取局部相似度、内点比例、特征数、可见性这于
        # 与历史位置无关的外观证据，判断候选坐标是不是同一个目标。
        id_before = identity_score(metrics_before, self._geometry)
        id_after = identity_score(metrics_after, self._geometry)
        # 采纳判据：绝对外观证据+ 不允许明显变差。
        # 早期版本要求 id_after >= id_before + 0.02，对「目标原位重新出现」这类最常见场景
        # 永远不成立（候选坐标与冻结坐标重合，身份分相等），导致 ORB/SIFT 命中上百次考
        # relocalize 恒为 0。改为：身份分本身足够高，= IDENTITY_ACCEPT）即认定是同一目标，
        # 但若候选让身份分变差超过0.02 则不采纳，避免把画面里别的相似块当成目标。
        accepted = (
            id_after >= max(float(self.profile.thr_rematch), self.IDENTITY_ACCEPT)
            and id_after >= id_before - 0.02
        )
        if not accepted:
            self._store(frame, expect, conf_before, True)
            notes.append(
                f"重定位路径{result.path} 命中但未通过身份校验"
                f"（身份分 {id_before:.3f}→{id_after:.3f}，综合可信度 {conf_before:.3f}→{conf_after:.3f}），保持原坐标"
            )
            return None, conf_before, notes
        self._store(frame, result.center, conf_after, True)
        state.recover_tries = 0
        relocs.append(
            {
                "frame": int(frame),
                "path": result.path,
                "score": round(float(result.score), 4),
                "reason": result.reason,
                "confidence_before": round(float(conf_before), 4),
                "confidence_after": round(float(conf_after), 4),
                "identity_before": round(float(id_before), 4),
                "identity_after": round(float(id_after), 4),
                "center_before": None if expect is None else [round(float(v), 2) for v in np.asarray(expect, dtype=np.float64)],
                "center_after": [round(float(v), 2) for v in np.asarray(result.center, dtype=np.float64)],
                "attempts": [item.as_dict() for item in result.attempts],
            }
        )
        notes.append(
            f"重定位成功（路径 {result.path}，{result.reason}），"
            f"身份分 {id_before:.3f}→{id_after:.3f}，综合可信度 {conf_before:.3f}→{conf_after:.3f}）"
        )
        return result.center, conf_after, notes

    def _escalate(
        self,
        frame: int,
        state: _State,
        base: np.ndarray | None,
        size: np.ndarray | None,
        confidence: float,
        metrics: FrameMetrics,
        ctx: dict[str, Any],
        reasons: list[str],
    ) -> tuple[str, np.ndarray | None, float, str]:
        """低可信帧的完整升级链：遮挡→重定位→切换备用 →失败。"""
        refiner: Refiner = ctx["refiner"]
        recover: RecoverEngine = ctx["recover"]
        warnings: list[str] = ctx["warnings"]
        reasons.append(
            f"综合可信度{confidence:.3f} < 重配阈值{self.profile.thr_rematch:.2f}"
        )
        if metrics.ncc is not None and metrics.ncc < 0.30:
            reasons.append(f"局部相似度仅{metrics.ncc:.3f}")
        if metrics.scene_cut is not None and metrics.scene_cut > 0.6:
            reasons.append(f"疑似镜头切换（{metrics.scene_cut:.2f}）")

        if state.occluded_from is None and state.failed_from is None:
            state.occluded_from = frame
            state.occluded = True
        state.coast += 1

        # 1) 有限预测：目标不可见时不做无依据外推，只做衰减预测；
        #    超出容忍后冻结在最后可信位置，并把参考关键帧回退到可信帧，
        #    避免「参考图本身被遮挡/ 搜索位置一路漂走」导致永久恢复不了。
        #    注意：只要当前关键帧本身没通过外观验证（例如切换备用跟踪器后把关键帧
        #    转到了被遮挡帧），第一帧就要回退，不能等超出 coast 容忍。
        if not self._is_verified(state.keyframe_frame):
            restored_early = self._restore_trusted_keyframe(state)
        else:
            restored_early = False
        if state.coast > ctx["max_coast"]:
            restored = self._restore_trusted_keyframe(state) or restored_early
            prediction = self._frozen_center(state)
            reason_pred = (
                f"第{state.coast} 帧仍不可见，冻结在最后可信位置做全局特征搜索"
                + ("，参考关键帧已回退到可信帧" if restored else "")
            )
        else:
            prediction = self._predict(state)
            if prediction is not None:
                reason_pred = f"第{state.coast} 帧不可见，按速度衰减外推"
            else:
                reason_pred = "无历史速度，无法外推"
        reasons.append(reason_pred)

        # 2) 特征重匹配（双向）：成功即接回
        #    失败区间内做重试退避：连续 n 次未命中后隔 min(n, RECOVER_RETRY_MAX) 帧再试。
        #    否则 90 多帧的失败区间会每帧跑一遍全回SIFT/ORB 特征匹配，
        #    实测报8.8s 视频的quality 阶段拖到 200s，而命中率依然明0。
        retry_gap = min(self.RECOVER_RETRY_MAX, max(1, int(state.recover_tries)))
        skip_recover = (
            state.failed_from is not None
            and state.recover_tries > 0
            and frame - state.last_recover_at < retry_gap
        )
        if skip_recover:
            notes = [
                f"重定位退避中（已连续 {state.recover_tries} 次未命中，第 "
                f"{state.last_recover_at + retry_gap} 帧再试）"
            ]
            recovered, conf_rec = None, 0.0
        else:
            recovered, conf_rec, notes = self._do_recover(
                frame, state, prediction if prediction is not None else base, size, recover, ctx["relocs"]
            )
        if recovered is not None and conf_rec >= self.profile.thr_rematch:
            self._close_occlusion(state, frame, ctx["occlusions"])
            ctx["keyframes"].append(self._rotate_keyframe(state, frame, recovered, size, "重定位后重配"))
            reasons.extend(notes)
            return LEVEL_RELOCALIZE, recovered, conf_rec, "recover"
        reasons.extend(notes)

        # 3) 备用跟踪器重算异常片段
        #    须先耗尽遮挡容忍，或外观证据表明目标其实还在画面里（主跟踪器自己丢了，
        #    而不是目标不见了）——后者没有理由再等遮挡容忍窗口，等待只会让轨迹越飘越远。
        segment_frames = max(8, int(self.profile.segment_frames / 8))
        cool_down = max(10, segment_frames * 2)
        appearance_alive = False
        if self._geometry is not None:
            appearance_alive = float(identity_score(metrics, self._geometry)) >= self.SWITCH_EVIDENCE
        if (
            (state.coast > ctx["max_coast"] or appearance_alive)
            and len(ctx["switches"]) < self.max_switches
            and frame - state.last_switch_at >= cool_down
            and not self._is_hard_cut(metrics)
        ):
            adoption = self._switch_backup(
                state,
                frame,
                ctx["video"],
                ctx["queries"],
                ctx["end"],
                segment_frames,
                size,
                reliability=confidence,
            )
            adopted_center = None if adoption is None else adoption.get("center")
            if adoption is not None and adopted_center is not None:
                state.last_switch_at = frame
                state.occluded = False
                if state.occluded_from is not None and frame - state.occluded_from > 0:
                    ctx["occlusions"].append(
                        {
                            "start": int(state.occluded_from),
                            "end": int(frame - 1),
                            "frames": int(frame - state.occluded_from),
                            "affected": "切换前不可见片段",
                        }
                    )
                    state.occluded_from = None
                elif state.occluded_from is not None:
                    state.occluded_from = None
                switch_record = adoption.pop("record")
                switch_record["adopted"] = True
                ctx["switches"].append(switch_record)
                _, conf_sw, _ = self._probe(frame, adopted_center)
                self._store(frame, adopted_center, conf_sw, True)
                reasons.append(
                    f"备用跟踪器{adoption.get('name')} 接管该片段，可信度{confidence:.3f}→{conf_sw:.3f}"
                )
                ctx["keyframes"].append(
                    self._rotate_keyframe(state, frame, adopted_center, size, "切换后重配")
                )
                return LEVEL_SWITCH, adopted_center, conf_sw, "backup"
            # 未接管也要留档：否则报告重switch 恒为 0，无法区分「没试过」和「试了没用」。
            # 同时推进 last_switch_at，避免失败区间里每帧都重跑一遍备用跟踪器。
            state.last_switch_at = frame
            record = None if adoption is None else adoption.get("record")
            fail_record: dict[str, Any] = {
                "frame": int(frame),
                "adopted": False,
                "reason": "备用跟踪器不可用或片段重算无有效坐标"
                if adoption is None
                else f"备用跟踪器{adoption.get('name')} 重算未改善当前帧",
                "candidates": list(self.backup_trackers),
                "segment": [int(frame), int(min(ctx["end"], frame + segment_frames))],
            }
            if isinstance(record, dict):
                for key in ("name", "segment", "frames", "reason_note"):
                    if key in record:
                        fail_record[key] = record[key]
            ctx["switches"].append(fail_record)
            if adoption is not None:
                reasons.append(
                    f"备用跟踪器{adoption.get('name')} 已重算片段但未改善当前帧"
                )

        # 4) 遮挡但仍在容忍范围内
        if state.coast <= ctx["max_coast"]:
            keep = prediction if prediction is not None else base
            self._store(frame, keep, max(confidence, 0.0), False)
            return LEVEL_OCCLUDED, keep, confidence, "predict"

        # 5) 全失败
        if state.failed_from is None:
            state.failed_from = frame
            warnings.append(
                f"第{frame} 帧起连续 {state.coast} 帧无法恢复，标记失败区间，建议手动修正该片段"
            )
        keep = prediction if prediction is not None else base
        self._store(frame, keep, confidence, False)
        if state.occluded_from is not None and frame - state.occluded_from > 0:
            ctx["occlusions"].append(
                {
                    "start": int(state.occluded_from),
                    "end": int(frame - 1),
                    "frames": int(max(0, frame - state.occluded_from)),
                    "affected": "转入失败区间前的不可见片段",
                }
            )
        state.occluded_from = None
        state.occluded = False
        self._record_failure(frame, ctx["failures"])
        return LEVEL_FAILED, keep, confidence, "predict"

    def _switch_backup(
        self,
        state: _State,
        frame: int,
        video: Any,
        queries: Sequence[Any],
        end: int,
        segment_frames: int,
        size: np.ndarray | None,
        reliability: float | None = None,
    ) -> dict[str, Any] | None:
        """在异常片段上换一个跟踪器重算；返回接管结果或 ``None``。"""
        segment_end = min(int(end), int(frame) + int(segment_frames))
        # 片段起点先按当前帧占位；确定种子帧（可信关键帧）后再改为从种子帧重算。
        segment = (int(frame), segment_end)
        geometry = self._geometry
        if geometry is None:
            return None
        try:
            from stable.core.types import Query
            from stable.trackers.registry import registry as tracker_registry

            tracker_registry.discover()
        except Exception as exc:  # noqa: BLE001 - 底座不可用则放弃切换
            self.logger(f"备用跟踪器注册表不可用：{exc}")
            return None

        base_center = self._point_at(frame)
        if base_center is None or not np.all(np.isfinite(base_center)):
            base_center = self._predict(state)
        if base_center is None:
            return None
        # 「重算异常片段」的起点不能是已经被判定不可信的当前估计：以它为种子，
        # 备用跟踪器只会沿着同一条错位轨迹再走一遍，永远无法确认真目标。
        # 因此优先用最近一个通过外观验证的可信关键帧作为种子帧，从那里正向重算。
        seed_frame = int(frame)
        seed_center = np.asarray(base_center, dtype=np.float64)
        keyframe_frame = int(getattr(state, "keyframe_frame", -1))
        keyframe_center = getattr(state, "keyframe_center", None)
        # 优先用异常发生前最近一个通过外观验证的帧当种子（离故障点最近，
        # 备用跟踪器只需跨过很短的失效间隙就能接上）；只有连最近可信帧都找不到
        # 时才退回到可信关键帧。
        nearest = self._nearest_verified(int(frame), lower=max(0, int(getattr(state, "keyframe_frame", 0))))
        if nearest is not None:
            seed_frame = int(nearest)
            seed_center = np.asarray(self._point_at(seed_frame), dtype=np.float64)
        elif (
            0 <= keyframe_frame < int(frame)
            and keyframe_center is not None
            and self._is_verified(keyframe_frame)
        ):
            candidate = np.asarray(keyframe_center, dtype=np.float64)
            if np.all(np.isfinite(candidate)):
                seed_frame = keyframe_frame
                seed_center = candidate
        segment = (int(seed_frame), segment_end)
        source_center = np.asarray(geometry.to_source(seed_center), dtype=np.float64)
        query = Query(
            frame=int(seed_frame),
            x=float(source_center[0]),
            y=float(source_center[1]),
            w=None if size is None else float(size[0] / geometry.scale),
            h=None if size is None else float(size[1] / geometry.scale),
        )

        attempts: list[dict[str, Any]] = []
        best: dict[str, Any] | None = None
        for name in self.backup_trackers:
            try:
                plugin = tracker_registry.create(name, device="cpu", prepare=True, options=None)
                tracked = plugin.track(video, [query], segment, direction="fwd")
            except Exception as exc:  # noqa: BLE001 - 单个备用跟踪器失败不影响其它
                attempts.append({"name": name, "ok": False, "note": str(exc)[:200]})
                continue
            points = np.asarray(tracked.points, dtype=np.float64)[0] * geometry.scale
            conf = np.asarray(tracked.confidence, dtype=np.float64)[0]
            visible = np.asarray(tracked.visible, dtype=bool)[0]
            finite = np.all(np.isfinite(points), axis=1)
            if not finite.any():
                attempts.append({"name": name, "ok": False, "note": "全部帧坐标无效"})
                continue
            mean_conf = float(np.nanmean(np.where(finite, conf, np.nan)))
            attempts.append(
                {
                    "name": name,
                    "ok": True,
                    "mean_confidence": round(mean_conf, 4),
                    "usable_frames": int(finite.sum()),
                }
            )
            if best is None or mean_conf > best["mean_confidence"]:
                best = {
                    "name": name,
                    "mean_confidence": mean_conf,
                    "points": points,
                    "confidence": conf,
                    "visible": visible,
                    "usable": finite,
                }

        if best is None:
            self.logger(f"第{frame} 帧备用跟踪器全部失败：{attempts}")
            return None
        assert self._points is not None and self._confidence is not None and self._visible is not None

        usable_idx = np.flatnonzero(best["usable"])
        points = best["points"]
        total = int(self._points.shape[1])
        seg_len = int(segment_end - segment[0])
        # 备用跟踪器的索引口径并不统一：template / correlation 这类返回的是
        # 整段视频长度（total）的数组，下标即绝对帧号；LK / KLT 等只返回请求片
        # 段，下标是相对片段起点的偏移。长度等于总帧数时按绝对帧号解释，否则挡
        # 相对偏移解释，避免把绝对帧号当偏移用（既会越界，也会让坐标整体错位）。
        if len(points) == total and seg_len != total:
            basis = 0
        else:
            basis = int(segment[0])
        usable_idx = np.asarray(
            [int(i) for i in usable_idx if frame <= basis + int(i) < segment_end],
            dtype=int,
        )
        if usable_idx.size == 0:
            self.logger(f"第{frame} 帧备用跟踪器 {best['name']} 在片段内没有可用帧，不采纳")
            return None
        target_idx = int(frame) - basis
        k0 = int(usable_idx[0])
        # 当前帧坐标：部分备用跟踪器在种子帧就返回 NaN（首帧无解），
        # 旧逻辑直接判「未改善」丢弃，导致 switch 永远无法触发。
        # 这里改为用最早可用帧 + 前向速度回推当前帧坐标。
        center_now = np.asarray(points[k0], dtype=np.float64)
        warmed = max(0, int(k0 - target_idx))
        if warmed > 0:
            if usable_idx.size >= 2:
                k1 = int(usable_idx[1])
                step = (np.asarray(points[k1], dtype=np.float64) - center_now) / float(max(1, k1 - k0))
                center_now = center_now - step * float(warmed)
            self.logger(
                f"第{frame} 帧备用跟踪器 {best['name']} 前{warmed} 帧无解，按速度回推当前帧坐标"
            )
        center_now = self._clamp(center_now)

        # 采纳判据校准：备用跟踪器（template / correlation 等）自报置信度大多是常数 1.0，
        # 拿它跟主路径比较等于必然通过/必然失败的噪声。这里改用同一套九类指标。
        # 在同一批帧上分别探测「主路径坐标」和「备用坐标」的可信度，按实测差值决策。
        current = self._confidence[self._main, frame : segment_end]
        current_mean = float(np.mean(current)) if current.size else 0.0
        probe_offsets = [int(v) for v in usable_idx[:3]]
        comparables: list[dict[str, Any]] = []
        for off in probe_offsets:
            probe_frame = int(basis + off)
            if not (0 <= probe_frame < total):
                continue
            before = float(self._confidence[self._main, probe_frame])
            _, after, _ = self._probe_soft(probe_frame, np.asarray(points[off], dtype=np.float64))
            comparables.append(
                {
                    "frame": int(probe_frame),
                    "main_confidence": round(before, 4),
                    "backup_confidence": round(after, 4),
                }
            )
        metrics_now, conf_now, _ = self._probe_soft(frame, center_now)
        id_now = (
            float(identity_score(metrics_now, self._geometry))
            if self._geometry is not None
            else 0.0
        )
        comparables.append(
            {
                "frame": int(frame),
                "main_confidence": round(float(self._confidence[self._main, frame]), 4),
                "backup_confidence": round(float(conf_now), 4),
                "identity": round(id_now, 4),
                "source": "current",
            }
        )
        backup_mean = float(np.mean([item["backup_confidence"] for item in comparables]))
        main_mean = float(np.mean([item["main_confidence"] for item in comparables]))
        ref = max(main_mean, 0.0 if reliability is None else float(reliability))
        # 采纳判据里必须加一道「外观身份」硬约束：遮挡期间备用跟踪器给出的往往明
        # 冻结坐标附近的平坦区域，实测可信度约 0.50 而主路径 0.25，纯比较差值会误采级
        # （实测症状：遮挡片段里切了备用跟踪器，但切到的坐标其实不是目标）。
        # 只有身份分达切IDENTITY_ACCEPT，才说明备用坐标上确实是目标本身。
        appearance = self._appearance_evidence(metrics_now, id_now)
        if not appearance["ok"]:
            self.logger(
                f"第{frame} 帧备用跟踪器 {best['name']} 坐标外观身份分{id_now:.3f} "
                f"< {self.IDENTITY_ACCEPT:.2f}，无法确认是目标本体，不采纳"
                f"种子帧{seed_frame}；探测明细{appearance['detail']}"
            )
            return None
        # 身份证据优先：坐标已通过外观身份校验（低纹理目标走纯外观双门槛）后，
        # 不再要求「实测综合可信度必须超过主路径」——主路径的可信度里混入了
        # motion_jump / fb_error 这类连续性项，在坐标漂移时反而可能虚高，用它当
        # 否决票会把正确坐标挡在门外（实测：第 156 帧备用坐标外观通过，但实测
        # 可信度0.450 与主路径 0.450 持平被拒）。改为只要求不显著更差。
        if conf_now < float(self.profile.thr_rematch):
            self.logger(
                f"第{frame} 帧备用跟踪器 {best['name']} 实测可信度{conf_now:.3f} "
                f"低于重配阈值{float(self.profile.thr_rematch):.2f}，不采纳"
            )
            return None
        if backup_mean < ref - 0.05:
            self.logger(
                f"第{frame} 帧备用跟踪器 {best['name']} 实测可信度{backup_mean:.3f} "
                f"显著低于基准 {ref:.3f}（主路径 {main_mean:.3f}、自报 {best['mean_confidence']:.3f}），不采纳"
            )
            return None

        # 采纳：把片段的坐标置信度可见性替换为备用跟踪器的输出，
        # 自报置信度不可信，改用上面的九类指标实测值作为该片段的置信度。
        probed = {int(item["frame"]): float(item["backup_confidence"]) for item in comparables}
        for target in range(int(frame), int(segment_end)):
            idx = int(target) - basis
            if idx < 0 or idx >= len(points):
                continue
            if not best["usable"][idx]:
                continue
            self._points[self._main, target] = np.asarray(points[idx], dtype=np.float64)
            self._confidence[self._main, target] = float(probed.get(int(target), backup_mean))
            self._visible[self._main, target] = True
        record = {
            "frame": int(frame),
            "segment": [int(segment[0]), int(segment[1])],
            "seed_frame": int(seed_frame),
            "recomputed_frames": int(segment[1] - segment[0]),
            "tracker": best["name"],
            "reason": (
                f"主跟踪器在异常片段自报置信度 {main_mean:.3f}/综合可信度"
                f"{0.0 if reliability is None else float(reliability):.3f} 已持续低于重配阈值，"
                f"{best['name']} 重算后实测可信度 {backup_mean:.3f}"
            ),
            "confidence_before": round(float(reliability if reliability is not None else main_mean), 4),
            "confidence_after": round(float(conf_now), 4),
            "main_confidence_mean": round(main_mean, 4),
            "backup_confidence_mean": round(backup_mean, 4),
            "tracker_self_reported_confidence": round(float(best["mean_confidence"]), 4),
            "self_report_ignored": True,
            "identity_evidence": round(float(id_now), 4),
            "identity_mode": str(appearance["mode"]),
            "identity_detail": str(appearance["detail"]),
            "warmup_frames": int(warmed),
            "comparisons": comparables,
            "previous_mean_confidence": round(current_mean, 4),
            "attempts": attempts,
        }
        return {"name": best["name"], "record": record, "center": center_now}

    # -- 小工关----------------------------------------------------------
    def _resolve_range(self, frame_range: Sequence[int] | None, n_frames: int) -> tuple[int, int]:
        if frame_range is None:
            return 0, n_frames
        start = max(0, int(frame_range[0]))
        end = min(n_frames, int(frame_range[1]))
        return start, end

    def _first_finite(self, start: int, end: int) -> int:
        assert self._points is not None
        for f in range(start, end):
            if np.all(np.isfinite(self._points[self._main, f])):
                return f
        return start

    def _point_at(self, frame: int) -> np.ndarray | None:
        assert self._points is not None
        value = self._points[self._main, frame]
        return np.asarray(value, dtype=np.float64) if np.all(np.isfinite(value)) else None

    def _size_at(self, frame: int) -> np.ndarray | None:
        if self._sizes is None:
            return None
        value = self._sizes[self._main, frame]
        return None if not np.all(np.isfinite(value)) else np.asarray(value, dtype=np.float64)

    def _relocalize_reappear(
        self,
        frame: int,
        state: _State,
        base: np.ndarray | None,
        size: np.ndarray | None,
        metrics: FrameMetrics,
        identity: float,
        confidence: float,
        ctx: dict[str, Any],
        reasons: list[str],
    ) -> tuple[str, np.ndarray | None, float, str]:
        """目标短暂离开后重新进入画面：外观证据确认目标回来了，收口到 relocalize。"""
        reasons.append(
            f"目标重出：外观身份分 {identity:.3f} ≥{self.IDENTITY_ACCEPT:.2f} "
            "画面块已确认为目标本身（跟踪器仍报缺失）"
        )
        recovered, conf_after, notes = self._do_recover(
            frame, state, base, size, ctx["recover"], ctx["relocs"]
        )
        reasons.extend(notes)
        if recovered is not None:
            center = recovered
            final_confidence = float(max(conf_after, min(1.0, confidence)))
            source = "recover"
        else:
            center = base
            final_confidence = float(confidence)
            source = "appearance"
            # 特征重匹配未命中，但外观已确认：仍算一次成功的重出重定位，保留证据
            ctx["relocs"].append(
                {
                    "frame": int(frame),
                    "path": "appearance",
                    "score": round(float(identity), 4),
                    "reason": "目标重出：外观身份分达标，沿用冻结/预测坐标接回",
                    "confidence_before": round(float(confidence), 4),
                    "confidence_after": round(float(final_confidence), 4),
                    "identity_before": round(float(identity), 4),
                    "identity_after": round(float(identity), 4),
                    "center_before": None,
                    "center_after": None
                    if center is None
                    else [round(float(v), 2) for v in np.asarray(center, dtype=np.float64)],
                }
            )
        self._store(frame, center, final_confidence, True)
        self._mark_verified(frame, final_confidence, metrics)
        self._close_occlusion(state, frame, ctx["occlusions"])
        state.coast = 0
        ctx["keyframes"].append(
            self._rotate_keyframe(state, frame, center, size, "重定位后重配")
        )
        reasons.append(
            f"重出重定位完成（路径 {source}，综合可信度 {confidence:.3f}→{final_confidence:.3f} "
        )
        return LEVEL_RELOCALIZE, center, final_confidence, source

    def _predict(self, state: _State) -> np.ndarray | None:
        """遮挡期有限外推：速度逐帧指数衰减 + 单帧步长封顶。

        目标不可见时没有任何依据支撑匀速外推，旧实现 ```last_center + velocity``
        在 15 帧遮挡上累计位移 12px 以上，重出后必须靠重定位拉回，等于白送误差。
        """
        if state.last_center is None:
            return None
        velocity = np.asarray(state.velocity, dtype=np.float64)
        steps = max(1, int(state.coast))
        step = velocity * (float(self.COAST_VELOCITY_DECAY) ** steps)
        size = state.keyframe_size
        if size is not None:
            side = float(min(abs(size[0]), abs(size[1])))
            limit = max(0.4, side * float(self.COAST_STEP_LIMIT))
            norm = float(np.linalg.norm(step))
            if norm > limit:
                step = step * (limit / norm)
        return state.last_center + step

    def _frozen_center(self, state: _State) -> np.ndarray | None:
        """超出遮挡容忍后冻结在最后可信位置：不再按速度外推，避免搜索窗口越漂越远。"""
        trusted = getattr(self, "_trusted", None)
        if trusted is not None:
            return np.asarray(trusted["center"], dtype=np.float64)
        return state.last_center

    def _restore_trusted_keyframe(self, state: _State) -> bool:
        """关键帧若落在失效区间内（参考图本身被遮挡），回退到最近的可信关键帧。"""
        trusted = getattr(self, "_trusted", None)
        if trusted is None:
            return False
        if trusted["frame"] == state.keyframe_frame:
            return False
        state.keyframe_frame = int(trusted["frame"])
        state.keyframe_center = np.asarray(trusted["center"], dtype=np.float64)
        state.keyframe_size = (
            None
            if trusted.get("size") is None
            else np.asarray(trusted["size"], dtype=np.float64)
        )
        return True

    def _probe(
        self, frame: int, center: np.ndarray | None
    ) -> tuple[FrameMetrics, float, dict[str, float]]:
        assert self._points is not None and self._evaluator is not None and self._geometry is not None
        value = None if center is None else np.asarray(center, dtype=np.float64)
        if value is None or not np.all(np.isfinite(value)):
            self._points[self._main, frame] = np.nan
        else:
            self._points[self._main, frame] = self._clamp(value)
        self._evaluator.points[self._main, frame] = self._points[self._main, frame]
        metrics = self._evaluator.evaluate(frame)
        confidence, subs = score_frame(metrics, self._geometry)
        return metrics, float(confidence), subs

    def _probe_soft(
        self, frame: int, center: np.ndarray | None
    ) -> tuple[FrameMetrics, float, dict[str, float]]:
        """只读取证用的探测：算完指标立刻还原该帧坐标/置信度/可见性，不产生副作用。

        切换备用跟踪器时需要「同一帧上主路径与候选坐标谁更可信」的实测对比，
        但又不能污染主流程状态，因此单独提供这个可回滚的入口。
        """
        assert self._points is not None and self._confidence is not None and self._visible is not None
        saved_point = np.array(self._points[self._main, frame], dtype=np.float64, copy=True)
        saved_conf = float(self._confidence[self._main, frame])
        saved_visible = bool(self._visible[self._main, frame])
        metrics, confidence, subs = self._probe(frame, center)
        self._points[self._main, frame] = saved_point
        self._confidence[self._main, frame] = saved_conf
        self._visible[self._main, frame] = saved_visible
        if self._evaluator is not None:
            self._evaluator.points[self._main, frame] = saved_point
        return metrics, confidence, subs

    def _clamp(self, center: np.ndarray) -> np.ndarray:
        assert self._geometry is not None
        width, height = float(self._geometry.width), float(self._geometry.height)
        return np.array(
            [min(max(center[0], 0.0), width - 1.0), min(max(center[1], 0.0), height - 1.0)],
            dtype=np.float64,
        )

    def _store(self, frame: int, center: np.ndarray | None, confidence: float, visible: bool) -> None:
        assert self._points is not None and self._confidence is not None and self._visible is not None
        if center is not None and np.all(np.isfinite(center)):
            self._points[self._main, frame] = self._clamp(np.asarray(center, dtype=np.float64))
        self._confidence[self._main, frame] = float(min(1.0, max(0.0, confidence)))
        self._visible[self._main, frame] = bool(visible)

    def _mark_verified(self, frame: int, confidence: float, metrics: FrameMetrics) -> None:
        """标记「该帧局部图可直接当重定位参考模板」。

        只有外观证据齐全（特征点数够、局部相似度高、综合可信度过精校线）的帧才配当
        模板；被遮挡、黑场、纯色帧必须排除，否则重定位会拿着一片空白去找目标。
        """
        if self._verified is None or not (0 <= int(frame) < int(self._verified.size)):
            return
        features = 0.0 if metrics.feature_count is None else float(metrics.feature_count)
        ncc = None if metrics.ncc is None else float(metrics.ncc)
        visibility = None if metrics.visibility is None else float(metrics.visibility)
        if float(confidence) < float(self.profile.thr_subpixel):
            return
        if features >= 8.0 and (ncc is None or ncc >= 0.50):
            self._verified[int(frame)] = True
            return
        # 低纹理目标（本机真实素材参考图常年只有 0~5 个特征点）走不到上面的分支，
        # 会让「可信帧」永远为空：既无法轮换关键帧，也无法给备用跟踪器提供种子帧。
        # 这类场景改用纯外观证据，要求更严格的相似度与可见性双门槛。
        if (
            features < 8.0
            and ncc is not None
            and ncc >= self.APPEARANCE_NCC
            and visibility is not None
            and visibility >= self.APPEARANCE_VISIBILITY
        ):
            self._verified[int(frame)] = True

    def _appearance_evidence(self, metrics: Any, identity: float) -> dict[str, Any]:
        """判断备用坐标是否可认定为「目标本体」。

        首选证据是综合身份分（可见性 + 局部相似度 + 特征内点 + 特征数量）。
        但对低纹理目标（本机实测参考图仅 5 个特征点时），特征项会触发
        ``feature_count < 4 →上限 0.50`` 的硬约束，身份分被永久压在采纳门槛以下，
        此时备用跟踪器无论多准都无法被采纳（实测症状：快速运动片段中 template/orb
        找到了正确位置，身份分恒不足 0.500 而被拒）。这种场景下特征证据本身不可用，
        因此退化为「纯外观证据」判定，并要求更严格的相似度与可见性双门槛。
        """
        detail = {
            "ncc": None if metrics.ncc is None else round(float(metrics.ncc), 4),
            "visibility": None if metrics.visibility is None else round(float(metrics.visibility), 4),
            "feature_count": None if metrics.feature_count is None else round(float(metrics.feature_count), 2),
            "inlier_ratio": None if metrics.inlier_ratio is None else round(float(metrics.inlier_ratio), 4),
        }
        if float(identity) >= float(self.IDENTITY_ACCEPT):
            return {"ok": True, "mode": "identity", "detail": detail}
        feature_poor = metrics.feature_count is not None and float(metrics.feature_count) < 4.0
        ncc_ok = metrics.ncc is not None and float(metrics.ncc) >= self.APPEARANCE_NCC
        vis_ok = metrics.visibility is not None and float(metrics.visibility) >= self.APPEARANCE_VISIBILITY
        if feature_poor and ncc_ok and vis_ok:
            return {"ok": True, "mode": "appearance", "detail": detail}
        return {"ok": False, "mode": "rejected", "detail": detail}

    def _nearest_verified(self, frame: int, lower: int = 0) -> int | None:
        """返回 ``frame`` 之前（含）最近一个通过外观验证的帧号。"""
        if self._verified is None:
            return None
        start = int(min(frame, len(self._verified) - 1))
        stop = max(0, int(lower))
        for idx in range(start, stop - 1, -1):
            if 0 <= idx < len(self._verified) and bool(self._verified[idx]):
                return int(idx)
        return None

    def _is_verified(self, frame: int | None) -> bool:
        if self._verified is None or frame is None:
            return False
        return bool(0 <= int(frame) < int(self._verified.size) and self._verified[int(frame)])

    def _rotate_keyframe(
        self,
        state: _State,
        frame: int,
        center: np.ndarray | None,
        size: np.ndarray | None,
        reason: str,
    ) -> dict[str, Any]:
        assert self._evaluator is not None
        if center is None or not np.all(np.isfinite(center)):
            center = state.keyframe_center
        # 只允许「外观已验证可信」的帧当关键帧：否则被遮挡黑场帧会被当成模板，
        # 后续重定位拿着空白参考图去匹配，特征数恒不0，永远无法重定位。
        if not self._is_verified(frame) and state.keyframe_frame is not None:
            return {
                "frame": int(state.keyframe_frame),
                "center": [round(float(v), 3) for v in np.asarray(state.keyframe_center, dtype=np.float64)],
                "reason": f"{reason}被拒绝：第{int(frame)} 帧外观未验证可信，保留原关键帧",
                "skipped_frame": int(frame),
            }
        state.keyframe_frame = int(frame)
        state.keyframe_center = np.asarray(center, dtype=np.float64)
        state.keyframe_size = size if size is not None else state.keyframe_size
        self._evaluator.set_keyframe(state.keyframe_frame, state.keyframe_center, state.keyframe_size)
        return {
            "frame": int(frame),
            "center": [round(float(v), 3) for v in state.keyframe_center],
            "reason": reason,
        }

    def _close_occlusion(self, state: _State, frame: int, occlusions: list[dict[str, Any]]) -> None:
        if state.occluded_from is None or frame - state.occluded_from <= 0:
            state.occluded_from = None
            state.occluded = False
            state.coast = 0
            return
        occlusions.append(
            {
                "start": int(state.occluded_from),
                "end": int(frame - 1),
                "frames": int(max(0, frame - state.occluded_from)),
                "affected": "短暂遮挡段落",
            }
        )
        state.occluded_from = None
        state.occluded = False
        state.coast = 0

    def _record_failure(self, frame: int, failures: list[dict[str, Any]]) -> None:
        if failures and failures[-1].get("end", -2) == frame - 1:
            failures[-1]["end"] = int(frame)
            failures[-1]["frames"] = int(failures[-1]["end"] - failures[-1]["start"] + 1)
            return
        failures.append(
            {
                "start": int(frame),
                "end": int(frame),
                "frames": 1,
                "reason": "连续低可信且重定位/备用跟踪均未恢复",
                "action": "请手动指定该区间的目标位置后重新导出",
            }
        )

    def _is_hard_cut(self, metrics: FrameMetrics) -> bool:
        """镜头切换时切跟踪器没有意义，先跳过。"""
        return metrics.scene_cut is not None and metrics.scene_cut > 0.85

    def _grade(self, confidence: float) -> str:
        if confidence >= self.profile.thr_continue:
            return GRADE_HIGH
        if confidence >= self.profile.thr_subpixel:
            return GRADE_WATCH
        if confidence >= self.profile.thr_rematch:
            return GRADE_LOW
        return GRADE_LOST

    def _build_stats(
        self,
        decisions: list[FrameDecision],
        keyframes: list[dict[str, Any]],
        relocalizations: list[dict[str, Any]],
        refine_events: list[dict[str, Any]],
        switch_events: list[dict[str, Any]],
        occlusion_intervals: list[dict[str, Any]],
        failure_intervals: list[dict[str, Any]],
    ) -> dict[str, Any]:
        levels = {level: 0 for level in LEVELS}
        grades = {grade: 0 for grade in GRADE_LABELS}
        confidences = [item.confidence for item in decisions]
        for item in decisions:
            levels[item.level] = levels.get(item.level, 0) + 1
            grades[item.grade] = grades.get(item.grade, 0) + 1
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        low = int(grades.get(GRADE_LOW, 0)) + int(grades.get(GRADE_LOST, 0))
        total = max(1, len(decisions))
        return {
            "profile": self.profile.name,
            "profile_label": self.profile.label,
            "frames": len(decisions),
            "thresholds": {
                "continue": self.profile.thr_continue,
                "subpixel": self.profile.thr_subpixel,
                "rematch": self.profile.thr_rematch,
            },
            "levels": levels,
            "grades": grades,
            "mean_confidence": round(mean_conf, 4),
            "min_confidence": round(min(confidences), 4) if confidences else 0.0,
            "p05_confidence": round(float(np.percentile(confidences, 5)), 4) if confidences else 0.0,
            "low_ratio": round(low / total, 4),
            "keyframe_count": len(keyframes) - 1,
            "relocalization_count": len(relocalizations),
            "refine_count": len(refine_events),
            "switch_count": len(switch_events),
            "occlusion_count": len(occlusion_intervals),
            "failure_count": len(failure_intervals),
            "failure_frames": int(sum(item["frames"] for item in failure_intervals)),
            "metric_keys": list(METRIC_KEYS),
            "metric_labels": dict(METRIC_LABELS),
        }

    @staticmethod
    def _emit(progress: Callable[..., None] | None, done: int, total: int) -> None:
        if progress is None:
            return
        try:
            progress(done / max(1, total))
            return
        except TypeError:
            pass
        try:
            progress(done, total)
        except TypeError:
            pass


RELATIVE_TAIL = "区间结束仍未闭合的遮挡段落"


def level_table() -> list[dict[str, str]]:
    """七级策略的说明表，供 UI 与文档复用。"""
    return [
        {"level": level, "label": LEVEL_LABELS[level], "hint": LEVEL_HINTS[level]} for level in LEVELS
    ]


__all__ = [
    "ControlResult",
    "FrameDecision",
    "GRADE_LABELS",
    "LEVELS",
    "LEVEL_CONTINUE",
    "LEVEL_FAILED",
    "LEVEL_HINTS",
    "LEVEL_KEYFRAME",
    "LEVEL_LABELS",
    "LEVEL_OCCLUDED",
    "LEVEL_RELOCALIZE",
    "LEVEL_SUBPIXEL",
    "LEVEL_SWITCH",
    "QualityController",
    "level_table",
]


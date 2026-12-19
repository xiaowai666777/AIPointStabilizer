"""Tracking Quality Controller（无大模型环境下的本地可靠性决策）。

输入 9 类指标：模型可见性预测 / 正反向误差 / 局部图像相似度 / 特征匹配数 /
RANSAC 内点比例 / 目标运动突变 / 辅助点运动一致性 / 与可信关键帧一致性 /
镜头切换检测。

输出：动作 + 置信度 + 触发原因（供日志与前端展示，不暴露模型细节）。

设计红线：
- 可见性分数仅作为一项输入（权重 0.15），并参与上限约束，
  绝不直接当作绝对跟踪置信度；
- 置信度不足时不得静默继续，必须落到可执行的校正/恢复动作上。
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.tracking import types as T
from app.tracking.types import FrameMetrics, QualityParams


@dataclass
class QualityDecision:
    decision: str
    confidence: float
    reasons: list[str] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "decision": self.decision,
            "confidence": round(self.confidence, 4),
            "reasons": self.reasons,
            "scores": {k: round(v, 4) for k, v in self.scores.items()},
        }


def _down(v: float | None, ok: float, bad: float) -> float | None:
    """越小越好的指标 → 0~1 分数。"""
    if v is None:
        return None
    if bad <= ok:
        return 1.0 if v <= ok else 0.0
    if v <= ok:
        return 1.0
    if v >= bad:
        return 0.0
    return 1.0 - (v - ok) / (bad - ok)


def _up(v: float | None, bad: float, ok: float) -> float | None:
    """越大越好的指标 → 0~1 分数。"""
    if v is None:
        return None
    if v >= ok:
        return 1.0
    if v <= bad:
        return 0.0
    return (v - bad) / (ok - bad)


class QualityController:
    """纯本地、纯算法（不依赖任何大模型）的跟踪质量控制。"""

    CONTINUE_THR = 0.72
    SUBPIXEL_THR = 0.50
    REMATCH_THR = 0.34

    def __init__(self, params: QualityParams):
        self.p = params
        self._hist: list[float] = []

    # ------------------------------------------------------------------
    def evaluate(self, m: FrameMetrics, *, consecutive_bad: int = 0) -> QualityDecision:
        p = self.p
        reasons: list[str] = []
        scores: dict[str, float] = {}

        s_fb = _down(m.fb_error, p.fb_ok, p.fb_bad)
        s_ncc = _up(m.ncc, p.ncc_bad, p.ncc_ok)
        s_inl_ratio = _up(m.inlier_ratio, p.inlier_ratio_bad, p.inlier_ratio_ok)
        s_inl_cnt = _up(float(m.inlier_count), float(p.min_inliers), float(p.min_inliers + 4))
        s_jump = _down(m.motion_jump, p.motion_jump_px, p.motion_jump_px * 3.0)
        s_aux = _down(m.aux_consistency, p.aux_consistency_px, p.aux_consistency_px * 2.5)
        s_kf = _down(m.keyframe_consistency, 3.0, 10.0)
        s_cut = _down(m.scene_cut, 0.35, 0.75)
        s_vis = None if m.visibility is None else max(0.0, min(1.0, float(m.visibility)))

        for name, s in (
            ("fb", s_fb), ("ncc", s_ncc), ("inlier_ratio", s_inl_ratio), ("inlier_count", s_inl_cnt),
            ("motion_jump", s_jump), ("aux_consistency", s_aux), ("keyframe", s_kf), ("scene_cut", s_cut),
            ("visibility", s_vis),
        ):
            if s is not None:
                scores[name] = s

        parts: list[tuple[float, float]] = []
        if s_fb is not None:
            parts.append((s_fb, 0.30))
        if s_ncc is not None:
            parts.append((s_ncc, 0.30))
        if s_inl_ratio is not None and s_inl_cnt is not None:
            parts.append(((0.65 * s_inl_ratio + 0.35 * s_inl_cnt), 0.22))
        elif s_inl_ratio is not None:
            parts.append((s_inl_ratio, 0.22))
        if s_jump is not None:
            parts.append((s_jump, 0.08))
        if s_aux is not None:
            parts.append((s_aux, 0.06))
        if s_kf is not None:
            parts.append((s_kf, 0.04))
        if s_vis is not None:
            parts.append((s_vis, 0.15))  # 仅作一项输入，绝不单独定权

        if not parts:
            return QualityDecision(T.RELOCALIZE, 0.0, ["无可用指标"], scores)

        wsum = sum(w for _, w in parts)
        conf = sum(s * w for s, w in parts) / wsum

        # ---- 硬约束（上限裁剪）：单项极端异常时不允许"整体看起来还行"
        if m.fb_error is not None and m.fb_error > p.fb_bad:
            conf = min(conf, 0.45)
            reasons.append(f"正反向误差过大({m.fb_error:.2f}px)")
        if m.ncc is not None and m.ncc < p.ncc_bad:
            conf = min(conf, 0.40)
            reasons.append(f"局部相似度低({m.ncc:.2f})")
        if m.inlier_count < p.min_inliers or m.inlier_ratio < p.inlier_ratio_bad:
            conf = min(conf, 0.50)
            reasons.append(f"特征内点不足({m.inlier_count}/{m.inlier_ratio:.0%})")
        if m.motion_jump is not None and m.motion_jump > p.motion_jump_px * 3.0:
            conf = min(conf, 0.45)
            reasons.append(f"运动突变({m.motion_jump:.1f}px/帧)")
        if m.keyframe_consistency is not None and m.keyframe_consistency > 10.0:
            conf = min(conf, 0.62)
            reasons.append(f"偏离可信关键帧({m.keyframe_consistency:.1f}px)")
        if m.scene_cut > 0.6:
            conf = min(conf, 0.42)
            reasons.append(f"疑似镜头切换({m.scene_cut:.2f})")
        if s_vis is not None and s_vis < 0.25:
            conf = min(conf, 0.50)
            reasons.append("模型可见性预测偏低(仅参考)")
        if consecutive_bad >= 3:
            conf = min(conf, 0.45)
            reasons.append(f"连续 {consecutive_bad} 帧异常")

        conf = max(0.0, min(1.0, conf))

        # ---- 动作决策
        occl_like = (
            m.ncc is not None
            and m.ncc < max(p.ncc_bad, 0.45)
            and m.inlier_ratio >= p.inlier_ratio_bad
            and m.inlier_count >= p.min_inliers
        )
        scene_like = m.scene_cut > 0.6

        if scene_like:
            decision = T.RELOCALIZE
            reasons.append("镜头切换/画面剧变 → 关键帧重定位")
        elif conf >= self.CONTINUE_THR:
            decision = T.CONTINUE
            reasons.append("指标稳定，持续锁定")
        elif conf >= self.SUBPIXEL_THR:
            decision = T.SUBPIXEL
            reasons.append("轻微漂移 → 亚像素校正")
        elif occl_like and not scene_like:
            decision = T.OCCLUDED
            reasons.append("目标局部不可见但周边运动一致 → 遮挡记录 + 有限预测")
        elif conf >= self.REMATCH_THR:
            decision = T.KEYFRAME_REMATCH
            reasons.append("明显漂移 → 关键帧重新匹配")
        else:
            decision = T.RELOCALIZE
            reasons.append("多指标同时失效 → 特征重定位")

        return QualityDecision(decision, conf, reasons, scores)

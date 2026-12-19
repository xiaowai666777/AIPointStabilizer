"""跟踪核心数据结构。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# 决策动作
CONTINUE = "continue"
SUBPIXEL = "subpixel_correct"
KEYFRAME_REMATCH = "keyframe_rematch"
OCCLUDED = "occluded_predict"
RELOCALIZE = "relocalize"
FALLBACK = "fallback_tracker"
FAILED = "failed"

# 帧状态
ST_TRACKING = "tracking"
ST_SUBPIXEL = "subpixel_locked"
ST_REMATCHED = "rematched"
ST_PREDICTED = "predicted"
ST_RELOCALIZED = "relocalized"
ST_FALLBACK = "fallback"
ST_LOW_CONF = "low_confidence"
ST_FAILED = "failed"


@dataclass
class QualityParams:
    """画质档位对应阈值（由真实视频标定，见 docs/QUALITY_TUNING.md）。"""

    level: str
    patch: int                    # 亚像素配准模板尺寸
    win_size: int                 # LK 窗口
    max_level: int                # LK 金字塔层数
    ecc_patch: int                # ECC 模板尺寸
    ecc_iters: int
    fb_ok: float                  # 正反向误差可接受
    fb_bad: float                 # 正反向误差不可接受
    ncc_ok: float                 # 模板相似度可接受
    ncc_bad: float                # 模板相似度不可接受
    inlier_ratio_ok: float
    inlier_ratio_bad: float
    min_inliers: int
    motion_jump_px: float         # 单帧位移突变阈值
    aux_consistency_px: float
    max_predict_frames: int       # 遮挡期最大预测帧数
    rematch_every: int            # 周期性关键帧一致性校验间隔（0=关闭）
    use_ecc: bool = True
    use_sift: bool = True


LEVEL_PARAMS: dict[str, QualityParams] = {
    # 快速：单金字塔低层 + 仅模板匹配亚像素，最快
    "fast": QualityParams(
        level="fast", patch=25, win_size=15, max_level=2, ecc_patch=40, ecc_iters=20,
        fb_ok=1.5, fb_bad=4.0, ncc_ok=0.72, ncc_bad=0.45,
        inlier_ratio_ok=0.55, inlier_ratio_bad=0.25, min_inliers=4,
        motion_jump_px=45.0, aux_consistency_px=3.5, max_predict_frames=18,
        rematch_every=45, use_ecc=False, use_sift=True,
    ),
    # 均衡：LK + 模板 + ECC 融合（默认）
    "balanced": QualityParams(
        level="balanced", patch=33, win_size=21, max_level=3, ecc_patch=56, ecc_iters=35,
        fb_ok=1.2, fb_bad=3.2, ncc_ok=0.78, ncc_bad=0.50,
        inlier_ratio_ok=0.62, inlier_ratio_bad=0.30, min_inliers=5,
        motion_jump_px=32.0, aux_consistency_px=2.5, max_predict_frames=24,
        rematch_every=30, use_ecc=True, use_sift=True,
    ),
    # 强力：更大窗口 / 更深金字塔 / 更严阈值 / ECC 高迭代 / 更频繁关键帧校验
    "strong": QualityParams(
        level="strong", patch=41, win_size=27, max_level=4, ecc_patch=72, ecc_iters=60,
        fb_ok=0.9, fb_bad=2.4, ncc_ok=0.82, ncc_bad=0.55,
        inlier_ratio_ok=0.68, inlier_ratio_bad=0.35, min_inliers=6,
        motion_jump_px=24.0, aux_consistency_px=2.0, max_predict_frames=30,
        rematch_every=20, use_ecc=True, use_sift=True,
    ),
}


@dataclass
class FrameMetrics:
    """单帧全部可靠性指标（Quality Controller 输入）。"""

    fb_error: float | None = None
    ncc: float | None = None
    ecc_cc: float | None = None
    lk_err: float | None = None
    inlier_count: int = 0
    inlier_ratio: float = 0.0
    motion_jump: float | None = None
    aux_consistency: float | None = None
    keyframe_consistency: float | None = None
    scene_cut: float = 0.0
    visibility: float | None = None  # AI 模型可见性预测（阶段一为 None）
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "fb_error": _r(self.fb_error),
            "ncc": _r(self.ncc),
            "ecc_cc": _r(self.ecc_cc),
            "lk_err": _r(self.lk_err),
            "inlier_count": self.inlier_count,
            "inlier_ratio": _r(self.inlier_ratio),
            "motion_jump": _r(self.motion_jump),
            "aux_consistency": _r(self.aux_consistency),
            "keyframe_consistency": _r(self.keyframe_consistency),
            "scene_cut": _r(self.scene_cut),
            "visibility": _r(self.visibility),
        }
        if self.extra:
            d["extra"] = self.extra
        return d


def _r(v: float | None, nd: int = 4) -> float | None:
    if v is None:
        return None
    try:
        return round(float(v), nd)
    except Exception:
        return None


@dataclass
class FrameRecord:
    """单帧单点结果。"""

    frame: int
    point_index: int
    x: float | None
    y: float | None
    status: str
    decision: str
    confidence: float
    metrics: dict[str, Any] = field(default_factory=dict)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "f": self.frame,
            "i": self.point_index,
            "x": None if self.x is None else round(float(self.x), 4),
            "y": None if self.y is None else round(float(self.y), 4),
            "st": self.status,
            "d": self.decision,
            "c": round(float(self.confidence), 4),
            "m": self.metrics,
            "n": self.note,
        }


@dataclass
class LKStepResult:
    points_cur: np.ndarray          # (N,2) float32
    status: np.ndarray              # (N,) uint8 1=ok
    fb_error: np.ndarray            # (N,)
    lk_err: np.ndarray              # (N,)


@dataclass
class GlobalModel:
    matrix: np.ndarray | None       # 2x3 相似变换 prev→cur
    inliers: np.ndarray             # bool mask over aux points
    inlier_count: int
    inlier_ratio: float
    residual: float

    def apply(self, pt: np.ndarray) -> np.ndarray | None:
        if self.matrix is None:
            return None
        v = np.array([pt[0], pt[1], 1.0], dtype=np.float32)
        out = self.matrix @ v
        return np.array([out[0], out[1]], dtype=np.float32)

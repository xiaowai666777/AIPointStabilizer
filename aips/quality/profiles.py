"""快速 / 均衡 / 强力 三档质量档案。

设计意图
--------
三档不是「随便调三个参数」，而是三条明确的能力—成本曲线，UI 上只需要让用户选一次：

=========  ==============  ==========  ==================================================
档位        目标            典型耗时    关键取舍
=========  ==============  ==========  ==================================================
快速        先出结果         0.4×实时    低分辨率代理 + 少辅助点 + 宽容阈值，允许轻微抖动
均衡        默认推荐         1.0×实时    480P 代理 + 24 辅助点 + 标准阈值（与阶段一一致）
强力        追求稳定上限     2.0×实时    720P 代理 + 36 辅助点 + 严格阈值 + 多重亚像素 + 多尺度
=========  ==============  ==========  ==================================================

字段用途
--------
- 跟踪侧：proxy_short_side / aux_point_count / keyframe_interval / segment_frames /
  subpixel_rounds / ecc_enabled / multiscale，第二批的 TrackingEngine 直接读取；
- 质量判定：thr_continue / thr_subpixel / thr_rematch 交给 QualityController；
- 稳定侧：max_zoom / smooth_alpha / lock_mode / center_lock 交给 StabilizeConfig；
- 导出侧：export_codec / export_crf / export_preset 交给渲染器。

红线：档位只能改变计算量与容忍度，不得让任何一档退化成「不做稳定」。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from aips.config import QUALITY_NAMES, settings_store


@dataclass(frozen=True)
class QualityProfile:
    # --- 元信息 ---
    name: str
    label: str
    tagline: str
    description: str
    best_for: list[str] = field(default_factory=list)
    est_speed: str = "1.0×实时"
    est_quality: int = 4  # 1-5，仅用于 UI 星级
    vram_hint: str = ""

    # --- 跟踪 -- 分辨率与密度 ---
    proxy_short_side: int = 480
    aux_point_count: int = 24
    keyframe_interval: int = 60
    segment_frames: int = 240
    buffer_frames: int = 32

    # --- 跟踪 -- 亚像素与匹配 ---
    subpixel_rounds: int = 2
    ecc_enabled: bool = True
    multiscale: bool = False
    rerelocalize_seconds: float = 1.2  # 遮挡后重定位允许的最长回溯时间

    # --- 质量判定阈值（QualityController） ---
    thr_continue: float = 0.72
    thr_subpixel: float = 0.50
    thr_rematch: float = 0.34

    # --- 稳定参数（StabilizeConfig） ---
    max_zoom: float = 1.4
    smooth_alpha: float = 0.35
    lock_mode: str = "strict"
    center_lock: bool = True
    min_output_ratio: float = 0.6

    # --- 导出 ---
    export_codec: str = "libx264"
    export_crf: int = 20
    export_preset: str = "medium"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def runtime_params(self) -> dict[str, Any]:
        """交给跟踪 / 稳定 / 渲染三侧直接消费的参数块。"""
        return {
            "profile": self.name,
            "tracking": {
                "proxy_short_side": self.proxy_short_side,
                "aux_point_count": self.aux_point_count,
                "keyframe_interval": self.keyframe_interval,
                "segment_frames": self.segment_frames,
                "buffer_frames": self.buffer_frames,
                "subpixel_rounds": self.subpixel_rounds,
                "ecc_enabled": self.ecc_enabled,
                "multiscale": self.multiscale,
                "rerelocalize_seconds": self.rerelocalize_seconds,
            },
            "quality": {
                "thr_continue": self.thr_continue,
                "thr_subpixel": self.thr_subpixel,
                "thr_rematch": self.thr_rematch,
            },
            "stabilize": {
                "max_zoom": self.max_zoom,
                "smooth_alpha": self.smooth_alpha,
                "lock_mode": self.lock_mode,
                "center_lock": self.center_lock,
                "min_output_ratio": self.min_output_ratio,
            },
            "export": {
                "codec": self.export_codec,
                "crf": self.export_crf,
                "preset": self.export_preset,
            },
        }


FAST = QualityProfile(
    name="fast",
    label="快速",
    tagline="先看到结果，再决定要不要精修",
    description="低分辨率代理分析 + 少量辅助点 + 宽容阈值，短视频和预览场景优先。锁定点跟随更激进，允许极小幅度抖动换取速度。",
    best_for=["10 秒内的短视频", "参数试错与效果预览", "低配机器 / 电池模式"],
    est_speed="2.4×实时",
    est_quality=3,
    vram_hint="无需 GPU",
    proxy_short_side=360,
    aux_point_count=14,
    keyframe_interval=120,
    segment_frames=480,
    buffer_frames=24,
    subpixel_rounds=1,
    ecc_enabled=False,
    multiscale=False,
    rerelocalize_seconds=0.8,
    thr_continue=0.62,
    thr_subpixel=0.42,
    thr_rematch=0.28,
    max_zoom=1.2,
    smooth_alpha=0.28,
    lock_mode="strict",
    center_lock=True,
    min_output_ratio=0.6,
    export_codec="libx264",
    export_crf=23,
    export_preset="veryfast",
)

BALANCED = QualityProfile(
    name="balanced",
    label="均衡",
    tagline="默认档：速度与稳定的一次性平衡",
    description="480P 代理 + 24 辅助点 + 标准阈值，与阶段一验证过的参数一致。绝大多数手持拍摄素材用这一档即可。",
    best_for=["1 分钟内的手持视频", "日常推轨 / 平移 / 步行拍摄", "绝大多数导出场景"],
    est_speed="1.0×实时",
    est_quality=4,
    vram_hint="CPU 可跑；有 GPU 更稳",
    proxy_short_side=480,
    aux_point_count=24,
    keyframe_interval=60,
    segment_frames=240,
    buffer_frames=32,
    subpixel_rounds=2,
    ecc_enabled=True,
    multiscale=False,
    rerelocalize_seconds=1.2,
    thr_continue=0.72,
    thr_subpixel=0.50,
    thr_rematch=0.34,
    max_zoom=1.4,
    smooth_alpha=0.35,
    lock_mode="strict",
    center_lock=True,
    min_output_ratio=0.6,
    export_codec="libx264",
    export_crf=20,
    export_preset="medium",
)

STRONG = QualityProfile(
    name="strong",
    label="强力",
    tagline="吃满算力，换最稳的锁定点",
    description="720P 代理 + 36 辅助点 + 严格阈值 + 多重亚像素 + 多尺度匹配，遮挡与快速运动场景优先。耗时约为均衡档 2 倍以上。",
    best_for=["长视频与重要素材", "遮挡频繁 / 快速甩镜", "对抖动零容忍的成片"],
    est_speed="0.4×实时",
    est_quality=5,
    vram_hint="建议独显；CPU 也能跑但慢",
    proxy_short_side=720,
    aux_point_count=36,
    keyframe_interval=30,
    segment_frames=120,
    buffer_frames=48,
    subpixel_rounds=3,
    ecc_enabled=True,
    multiscale=True,
    rerelocalize_seconds=2.0,
    thr_continue=0.78,
    thr_subpixel=0.58,
    thr_rematch=0.40,
    max_zoom=1.55,
    smooth_alpha=0.45,
    lock_mode="strict",
    center_lock=True,
    min_output_ratio=0.55,
    export_codec="libx264",
    export_crf=18,
    export_preset="slow",
)

PROFILES: dict[str, QualityProfile] = {p.name: p for p in (FAST, BALANCED, STRONG)}
DEFAULT_PROFILE = "balanced"


def resolve(name: str | None = None) -> QualityProfile:
    """按名字取档案；未知名字回落到均衡档，绝不抛异常中断流程。"""
    if not name:
        return PROFILES[DEFAULT_PROFILE]
    return PROFILES.get(str(name).strip().lower(), PROFILES[DEFAULT_PROFILE])


def current_profile() -> QualityProfile:
    """当前设置里选中的档案。"""
    return resolve(settings_store.settings.quality_profile)


def catalog() -> dict[str, Any]:
    return {
        "default": DEFAULT_PROFILE,
        "current": settings_store.settings.quality_profile,
        "order": list(QUALITY_NAMES),
        "profiles": [PROFILES[n].as_dict() for n in QUALITY_NAMES],
        "compare": {
            "proxy_short_side": {n: PROFILES[n].proxy_short_side for n in QUALITY_NAMES},
            "aux_point_count": {n: PROFILES[n].aux_point_count for n in QUALITY_NAMES},
            "est_speed": {n: PROFILES[n].est_speed for n in QUALITY_NAMES},
        },
        "note": "档位只影响计算量与容忍度，任何一档都会执行完整的锁定点稳定流程。",
    }

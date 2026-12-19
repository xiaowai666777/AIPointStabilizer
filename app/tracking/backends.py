"""跟踪 / 匹配后端适配层。

统一接口约定（阶段一只有 OpenCV 后端真正可用，AI 后端为清晰预留）：

    class TrackerBackend:
        name: str
        def available(self) -> tuple[bool, str]
        def track_segment(self, frames: list[np.ndarray], points: np.ndarray) -> TrackSegmentResult

后续接入 CoTracker3 Online / TAPNet / LightGlue 时，只需实现 track_segment：
- frames: 代理分辨率灰度或 RGB 帧列表（滑动窗口，长度由显存预算决定）
- points: (N,2) 代理坐标
- 返回 TrackSegmentResult(points=(T,N,2), visibility=(T,N), confidence=(T,N))

引擎（engine.py）只依赖该接口，因此接入 AI 模型不需要改动稳定/导出链路，
也不会让大模型成为可运行的必要条件（available() 为 False 时自动回落 OpenCV）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.services.model_manager import model_manager


@dataclass
class TrackSegmentResult:
    points: np.ndarray                     # (T, N, 2)
    visibility: np.ndarray | None = None   # (T, N) 可见性预测（0~1）
    confidence: np.ndarray | None = None   # (T, N)
    meta: dict[str, Any] = field(default_factory=dict)


class TrackerBackend:
    name = "base"
    vram_mb = 0

    def available(self) -> tuple[bool, str]:
        return False, "未实现"

    def track_segment(self, frames: list[np.ndarray], points: np.ndarray) -> TrackSegmentResult:
        raise NotImplementedError


class OpenCVLKBackend(TrackerBackend):
    """纯 CPU 的 OpenCV LK 后端（始终可用，Local-First 的兜底基座）。"""

    name = "opencv-lk"
    vram_mb = 0

    def available(self) -> tuple[bool, str]:
        return True, "OpenCV 金字塔 LK 光流（CPU）"

    def track_segment(self, frames: list[np.ndarray], points: np.ndarray) -> TrackSegmentResult:
        import cv2

        nx = len(frames)
        npts = points.shape[0]
        out = np.full((nx, npts, 2), np.nan, dtype=np.float32)
        vis = np.zeros((nx, npts), dtype=np.float32)
        out[0] = points
        vis[0] = 1.0
        prev = frames[0]
        cur_pts = points.astype(np.float32).reshape(-1, 1, 2)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        for t in range(1, nx):
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev, frames[t], cur_pts, None, winSize=(21, 21), maxLevel=3, criteria=crit
            )
            if nxt is None:
                break
            st = st.reshape(-1)
            out[t] = nxt.reshape(-1, 2)
            vis[t] = st.astype(np.float32)
            cur_pts = nxt.reshape(-1, 1, 2)
            prev = frames[t]
        return TrackSegmentResult(out, vis, vis.copy(), {"backend": self.name})


class _AITrackerBackend(TrackerBackend):
    """AI 跟踪后端骨架：权重/运行时缺失时 available() 返回 False（不影响核心功能）。"""

    model_id = ""

    def available(self) -> tuple[bool, str]:
        info = model_manager.get_model(self.model_id)
        try:
            import torch  # noqa: F401
        except Exception:
            return False, "未安装 PyTorch 运行时"
        if not info["installed"]:
            return False, f"模型权重未安装（{info['name']}）"
        return True, "可用"

    def track_segment(self, frames: list[np.ndarray], points: np.ndarray) -> TrackSegmentResult:
        # 接入点：在此实现滑动窗口推理（inference_mode + 混合精度 + 分段）
        raise NotImplementedError(
            f"{self.name} 推理尚未接入（阶段一不启用大模型）；请使用 OpenCV 后端"
        )


class CoTracker3Backend(_AITrackerBackend):
    name = "cotracker3-online"
    model_id = "cotracker3_online"
    vram_mb = 900


class TapNetBackend(_AITrackerBackend):
    name = "tapnet"
    model_id = "tapnet"
    vram_mb = 850


class LightGlueMatcherBackend(TrackerBackend):
    """ALIKED+LightGlue 特征匹配后端（恢复引擎用），阶段一回落 SIFT/ORB。"""

    name = "aliked-lightglue"
    model_id = "lightglue_aliked"
    vram_mb = 420

    def available(self) -> tuple[bool, str]:
        info = model_manager.get_model(self.model_id)
        try:
            import torch  # noqa: F401
        except Exception:
            return False, "未安装 PyTorch 运行时"
        if not info["installed"]:
            return False, "特征模型未安装（使用 OpenCV SIFT/ORB 等价链路）"
        return True, "可用"


BACKENDS: dict[str, TrackerBackend] = {
    "opencv-lk": OpenCVLKBackend(),
    "cotracker3-online": CoTracker3Backend(),
    "tapnet": TapNetBackend(),
    "aliked-lightglue": LightGlueMatcherBackend(),
}


def select_tracker_backend(preference: str = "auto") -> tuple[TrackerBackend, str]:
    """按偏好选择后端；AI 不可用时无声降级到 OpenCV（绝不阻断任务）。"""
    order = ["opencv-lk"]
    if preference and preference != "auto":
        order = [preference, "opencv-lk"]
    else:
        order = ["cotracker3-online", "tapnet", "opencv-lk"]
    reasons = []
    for name in order:
        be = BACKENDS.get(name)
        if be is None:
            reasons.append(f"{name}: 未注册")
            continue
        ok, msg = be.available()
        if ok:
            return be, f"{name} 可用（{msg}）" + ("；" + " | ".join(reasons) if reasons else "")
        reasons.append(f"{name}: {msg}")
    return BACKENDS["opencv-lk"], "全部 AI 后端不可用，回落 OpenCV：" + " | ".join(reasons)

"""核心能力层。

模块职责
--------
hardware         GPU/CUDA/VRAM/RAM/NVENC 探测与显存监控
ffmpeg_utils     元数据解析、CFR 代理、旋转烘焙、原片渲染、音轨复用
model_manager    模型权重登记、离线校验、按需加载/卸载
task_manager     后台任务队列 + SSE 事件流 + 取消与异常恢复
tracker_opencv   快速档：金字塔 LK 光流 + 模板匹配 + 双向校验
tracker_cotracker 均衡/强力档：CoTracker3 Online 滑窗推理（无 torch 自动回退）
relocalizer      ALIKED + LightGlue 关键帧重定位（缺依赖降级 SIFT/ORB）
subpixel         原分辨率局部 ROI 亚像素精修（ECC / LK）
quality_ctrl     七级策略：漂移/遮挡判定与真实补救
stabilizer       锁点数学变换、边缘裁切与缩放计算
"""

from __future__ import annotations

__all__ = [
    "ffmpeg_utils",
    "hardware",
    "model_manager",
    "quality_ctrl",
    "relocalizer",
    "stabilizer",
    "subpixel",
    "task_manager",
    "tracker_cotracker",
    "tracker_opencv",
]

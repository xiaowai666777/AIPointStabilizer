"""AI Point Stabilizer 后端包（新基线结构）。

本包是 V1.1 之后按「标准工程目录」重整的对外层：
- ``backend/api``    HTTP 接口（system / video / tracking / export）
- ``backend/core``   算法与基础设施（硬件探测、FFmpeg、模型管理、任务队列、跟踪、重定位、亚像素、质量控制、锁点求解）
- ``backend/schemas`` Pydantic v2 请求/响应模型

引擎实现复用同仓库的 ``aips`` 包（真实跑通过的跟踪/质量/渲染链路），
``backend.core`` 各模块负责把它包装成本基线要求的接口形态，并补齐
硬件探测、模型管理、SSE 任务流、CoTracker3 适配等新能力。
"""

from __future__ import annotations

__version__ = "1.2.0"
__build__ = "20261219.1"
__all__ = ["__version__", "__build__"]

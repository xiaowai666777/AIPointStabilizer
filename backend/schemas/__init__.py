"""Pydantic v2 请求/响应数据结构。"""
from __future__ import annotations

from backend.schemas.models import (  # noqa: F401
    BoxSel,
    ExportRequest,
    ExportResult,
    FrameResponse,
    HardwareInfo,
    HealthResponse,
    ImportVideoRequest,
    LockPoint,
    ModelInfo,
    PreviewRequest,
    TrackingCorrectRequest,
    TrackingStartRequest,
    TrackingStatus,
    VideoInfo,
)

__all__ = [
    "BoxSel",
    "ExportRequest",
    "ExportResult",
    "FrameResponse",
    "HardwareInfo",
    "HealthResponse",
    "ImportVideoRequest",
    "LockPoint",
    "ModelInfo",
    "PreviewRequest",
    "TrackingCorrectRequest",
    "TrackingStartRequest",
    "TrackingStatus",
    "VideoInfo",
]

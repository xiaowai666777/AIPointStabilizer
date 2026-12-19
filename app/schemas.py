"""API 请求 / 响应模型（pydantic v2）。"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

QualityLevel = Literal["fast", "balanced", "strong"]
ServiceMode = Literal["LOCAL_ONLY", "LOCAL_VLM", "CLOUD_VLM"]


# ---------------------------------------------------------------- 通用
class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    uptime_s: float
    service_mode: str
    offline_mode: bool
    bind: str
    local_only_ready: bool
    trackers: dict[str, Any]
    providers: dict[str, Any]


class HardwareResponse(BaseModel):
    cpu: str
    cpu_cores: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_available: bool
    gpus: list[dict[str, Any]]
    cuda_toolkit: bool
    torch_available: bool
    opencv_version: str
    ffmpeg_path: str
    ffmpeg_available: bool
    effective_backend: str
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- 模型
class ModelInfo(BaseModel):
    model_id: str
    name: str
    category: str  # tracker | matcher | vlm | utility
    role: str
    license: str
    size_mb: float
    installed: bool
    loaded: bool
    path: str
    source_url: str
    vram_mb_estimate: int
    required: bool
    notes: str = ""


class ModelListResponse(BaseModel):
    models: list[ModelInfo]
    models_dir: str
    offline_mode: bool
    loaded_models: list[str]


class ModelDownloadRequest(BaseModel):
    model_id: str
    force: bool = False


class ModelLoadRequest(BaseModel):
    model_id: str
    device: str = "auto"
    exclusive: bool = False


class ModelUnloadRequest(BaseModel):
    model_id: str = ""


class ModelImportRequest(BaseModel):
    model_id: str
    archive_path: str  # 离线导入：本地已存在的权重文件或 zip


class ModelOpResponse(BaseModel):
    ok: bool
    model_id: str
    message: str
    state: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------- 视频
class VideoImportPathRequest(BaseModel):
    path: str
    copy_into_workspace: bool = False


class VideoInfo(BaseModel):
    video_id: str
    path: str
    name: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    size_mb: float
    codec: str
    proxy_scale: float
    proxy_width: int
    proxy_height: int
    has_audio: bool


# ---------------------------------------------------------------- 跟踪
class PointIn(BaseModel):
    x: float
    y: float  # 原始分辨率坐标

    @field_validator("x", "y")
    @classmethod
    def _finite(cls, v: float) -> float:
        if v != v or v in (float("inf"), float("-inf")):
            raise ValueError("坐标必须是有限数值")
        return v


class TrackingStartRequest(BaseModel):
    video_id: str
    points: list[PointIn]
    quality: QualityLevel = "balanced"
    start_frame: int = 0
    end_frame: int | None = None
    max_zoom: float | None = None
    resume_task_id: str | None = None
    # 测试 / 调试：模拟遮挡（帧区间内屏蔽目标区域），仅用于验证恢复链路
    simulate_occlusion: list[list[int]] | None = None

    @field_validator("points")
    @classmethod
    def _at_least_one(cls, v: list[PointIn]) -> list[PointIn]:
        if not v:
            raise ValueError("至少需要一个目标点")
        if len(v) > 8:
            raise ValueError("单次最多 8 个目标点")
        return v


class TrackingCorrectRequest(BaseModel):
    task_id: str
    frame: int
    point_index: int = 0
    x: float
    y: float
    retrack_after: bool = True  # 局部重新跟踪（不重算整段）


class TrackingRecoverRequest(BaseModel):
    task_id: str
    frame: int | None = None
    point_index: int = 0


class TaskCancelRequest(BaseModel):
    task_id: str


class StabilizationPreviewRequest(BaseModel):
    task_id: str
    anchor: PointIn | None = None
    max_zoom: float | None = None
    border_mode: Literal["zoom", "black"] | None = None
    preview_frames: int = 6


class ExportStartRequest(BaseModel):
    task_id: str
    output_name: str = "stabilized.mp4"
    codec: str = "libx264"
    crf: int = 18
    anchor: PointIn | None = None
    max_zoom: float | None = None


# ---------------------------------------------------------------- 任务
class TaskState(BaseModel):
    task_id: str
    kind: str
    status: str  # queued | running | done | failed | canceled | interrupted
    progress: float = 0.0
    message: str = ""
    video_id: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    result: dict[str, Any] = Field(default_factory=dict)
    stats: dict[str, Any] = Field(default_factory=dict)
    artifacts: list[str] = Field(default_factory=list)
    resume: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------- 大模型设置
class ProviderTestRequest(BaseModel):
    scope: Literal["local", "cloud"] = "local"
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None
    kind: str | None = None
    timeout_s: float | None = None


class ProviderTestResult(BaseModel):
    scope: str
    ok: bool
    latency_ms: float | None = None
    models: list[str] = Field(default_factory=list)
    message: str = ""
    error: str | None = None
    fallback_mode: str = "LOCAL_ONLY"


class ProviderSettingsUpdate(BaseModel):
    service_mode: ServiceMode | None = None
    local_vlm: dict[str, Any] | None = None
    cloud_vlm: dict[str, Any] | None = None

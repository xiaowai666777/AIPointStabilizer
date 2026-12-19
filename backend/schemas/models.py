"""HTTP 层请求/响应模型（Pydantic v2）。

约定
----
- 所有坐标一律为「原始视频像素坐标」，与 UI 显示缩放无关；
- ``frame`` 与 ``at_seconds`` 二选一，帧号优先；
- ``box`` 为可选：给 box 走区域锚点跟踪（提高稳定性），只给 point 走单点锁点。
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ProfileName = Literal["fast", "balanced", "strong"]
ServiceMode = Literal["LOCAL_ONLY", "LOCAL_VLM", "CLOUD_VLM"]
JobStatus = Literal["queued", "running", "done", "failed", "cancelled"]
LevelName = Literal["continue", "subpixel", "keyframe", "occluded", "relocalize", "switch", "failed"]


class LockPoint(BaseModel):
    """用户点击锁定的那一个像素点（原片坐标系）。"""

    model_config = ConfigDict(extra="ignore")

    x: float = Field(ge=0)
    y: float = Field(ge=0)


class BoxSel(BaseModel):
    """可选的框选区域，用于区域锚点跟踪与关键帧匹配。"""

    model_config = ConfigDict(extra="ignore")

    x: float = Field(ge=0)
    y: float = Field(ge=0)
    w: float = Field(gt=0)
    h: float = Field(gt=0)

    @field_validator("w", "h")
    @classmethod
    def _min_side(cls, v: float) -> float:
        # 过小的框无法提供足够特征，强制下限，避免静默失败
        return max(8.0, float(v))


class ImportVideoRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    path: str = Field(min_length=1, description="本地视频绝对路径")
    at_seconds: float = Field(default=0.0, ge=0.0)
    preview_width: int = Field(default=720, ge=160, le=1920)

    @field_validator("path")
    @classmethod
    def _strip(cls, v: str) -> str:
        return v.strip().strip('"').strip("'")


class FrameResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool = True
    video_id: str
    frame: int
    width: int
    height: int
    jpeg_b64: str


class VideoInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    video_id: str
    path: str
    name: str
    size_mb: float
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float
    rotation: float = 0.0
    has_audio: bool = False
    audio_codec: str | None = None
    audio_streams: int = 0
    orientation: str = "landscape"
    preview_jpeg_b64: str = ""
    preview_size: dict[str, int] = Field(default_factory=dict)
    proxy_path: str = ""
    proxy_scale: float = 1.0
    proxy_short_side: int = 480
    warnings: list[str] = Field(default_factory=list)


class TrackingStartRequest(BaseModel):
    """第三步：开始跟踪。"""

    model_config = ConfigDict(extra="ignore")

    video_id: str | None = None
    path: str | None = None
    point: LockPoint | None = None
    box: BoxSel | None = None
    frame: int | None = Field(default=None, ge=0)
    at_seconds: float | None = Field(default=None, ge=0.0)
    profile: ProfileName = "balanced"
    service_mode: ServiceMode = "LOCAL_ONLY"
    border: Literal["black", "mirror", "crop"] = "black"
    target_lock: bool = False
    aux_points: int = Field(default=0, ge=0, le=128)

    @field_validator("path")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        return v.strip().strip('"') if isinstance(v, str) else v


class TrackingCorrectRequest(BaseModel):
    """人工修正：在指定帧把锁点拉回真实位置，并从这里重新跟踪。"""

    model_config = ConfigDict(extra="ignore")

    job_id: str
    frame: int = Field(ge=0)
    point: LockPoint
    retrack_after: bool = True


class TrackingStatus(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool = True
    job_id: str
    status: JobStatus = "queued"
    stage: str = ""
    progress: float = 0.0
    message: str = ""
    frame: int = 0
    frame_total: int = 0
    vram_used_mb: int = 0
    warnings: list[str] = Field(default_factory=list)
    confidence_curve: list[Any] = Field(default_factory=list)
    levels: list[dict[str, Any]] = Field(default_factory=list)
    output: dict[str, Any] | None = None
    error: str | None = None


class PreviewRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str
    frame: int | None = Field(default=None, ge=0)
    side: Literal["both", "source", "stabilized"] = "both"


class ExportRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    job_id: str
    output_path: str | None = None
    codec: Literal["auto", "h264_nvenc", "hevc_nvenc", "libx264"] = "auto"
    crf: int | None = Field(default=None, ge=0, le=51)
    keep_audio: bool = True
    original_resolution: bool = True

    @field_validator("output_path")
    @classmethod
    def _strip(cls, v: str | None) -> str | None:
        return v.strip().strip('"') if isinstance(v, str) else v


class ExportResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool = True
    job_id: str
    path: str
    size_mb: float
    codec: str
    audio_muxed: bool = False
    audio_codec: str | None = None
    fallback_transcode: bool = False
    reason: str = ""
    download_url: str = ""
    stream_url: str = ""


class HardwareInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool = True
    platform: str
    python: str
    cpu_count: int
    ram_total_gb: float
    ram_free_gb: float
    gpu_name: str | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    torch_available: bool = False
    torch_version: str | None = None
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    vram_enough_for_fp16: bool = False
    nvenc: dict[str, bool] = Field(default_factory=dict)
    ffmpeg: dict[str, Any] = Field(default_factory=dict)
    fallback_cpu: bool = True
    notes: list[str] = Field(default_factory=list)


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    role: Literal["tracker", "relocalizer", "subpixel"]
    local_path: str
    present: bool
    size_mb: float = 0.0
    sha256: str | None = None
    license: str = ""
    requires_gpu: bool = False
    available: bool = False
    reason: str = ""


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool = True
    app: str = "ai-point-stabilizer"
    version: str
    build: str
    uptime_s: float
    host: str
    port: int
    offline: bool
    local_first: bool = True
    vendor_readonly: bool = True
    active_tracker: str = "aips_region"
    hl: Literal["ok", "degraded"] = "ok"
    ffmpeg: dict[str, Any] = Field(default_factory=dict)
    paths: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

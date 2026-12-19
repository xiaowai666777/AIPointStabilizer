"""全局配置与路径管理。

Local-First 原则：所有路径均落在工程目录内，绝不写入系统临时目录或用户桌面。
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

# ----------------------------------------------------------------------------
# 目录
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = PROJECT_ROOT / "app"
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = DATA_DIR / "models"
CACHE_DIR = DATA_DIR / "cache"
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
UPLOAD_DIR = WORKSPACE_DIR / "uploads"
OUTPUT_DIR = WORKSPACE_DIR / "outputs"
TEMP_DIR = WORKSPACE_DIR / "temp"
JOBS_DIR = WORKSPACE_DIR / "jobs"
LOG_DIR = PROJECT_ROOT / "logs"
SETTINGS_FILE = CONFIG_DIR / "settings.json"
MODEL_REGISTRY_FILE = CONFIG_DIR / "models_registry.json"


def ensure_dirs() -> None:
    for d in (
        CONFIG_DIR,
        DATA_DIR,
        MODELS_DIR,
        CACHE_DIR,
        WORKSPACE_DIR,
        UPLOAD_DIR,
        OUTPUT_DIR,
        TEMP_DIR,
        JOBS_DIR,
        LOG_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# 设置模型
# ----------------------------------------------------------------------------
ServiceMode = Literal["LOCAL_ONLY", "LOCAL_VLM", "CLOUD_VLM"]
QualityLevel = Literal["fast", "balanced", "strong"]


class ProviderConfig(BaseModel):
    """可选大模型服务配置（本地 / 云端统一结构）。"""

    enabled: bool = False
    # local: ollama | lmstudio | llamacpp | custom
    # cloud: openai_compatible | qwen | gemini | mimo | custom
    kind: str = "custom"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    timeout_s: float = 8.0
    max_tokens: int = 512
    temperature: float = 0.0
    # 云端必须显式授权才允许上传画面帧
    allow_frame_upload: bool = False


class Settings(BaseModel):
    # --- 服务 ---
    host: str = "127.0.0.1"
    port: int = 7860
    port_auto_switch: bool = True
    allow_lan: bool = False  # 默认不暴露局域网 / 公网

    # --- 运行模式 ---
    service_mode: ServiceMode = "LOCAL_ONLY"
    quality_level: QualityLevel = "balanced"
    offline_mode: bool = True  # 运行时默认禁止任何外部网络请求

    # --- 跟踪 / 稳定 ---
    proxy_short_side: int = 480  # 480P 代理分析
    max_zoom: float = 1.4
    border_mode: Literal["zoom", "black"] = "zoom"
    segment_frames: int = 240  # 长视频分段推理窗口
    aux_point_count: int = 24  # 辅助点数量
    lock_mode: Literal["strict", "smooth"] = "strict"
    smooth_alpha: float = 0.35

    # --- 渲染 ---
    export_codec: str = "libx264"
    export_crf: int = 18
    export_preset: str = "medium"

    # --- 大模型（可选增强） ---
    local_vlm: ProviderConfig = Field(
        default_factory=lambda: ProviderConfig(
            kind="ollama", base_url="http://127.0.0.1:11434", model="qwen2.5vl:3b", timeout_s=6.0
        )
    )
    cloud_vlm: ProviderConfig = Field(
        default_factory=lambda: ProviderConfig(
            kind="openai_compatible",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            timeout_s=8.0,
        )
    )

    # --- 内置开关（阶段一） ---
    enable_ai_trackers: bool = False  # 有权重且显存足够时由 Model Manager 打开

    def bind_host(self) -> str:
        return "0.0.0.0" if self.allow_lan else "127.0.0.1"

    def public_dict(self) -> dict[str, Any]:
        """对外输出时对 api_key 做脱敏。"""
        d = self.model_dump()
        for k in ("local_vlm", "cloud_vlm"):
            key = d[k].pop("api_key", "") or ""
            d[k]["has_api_key"] = bool(key)
            d[k]["api_key_tail"] = key[-4:] if len(key) > 4 else ""
        return d


class SettingsStore:
    """线程安全的设置持久化。"""

    def __init__(self, path: Path = SETTINGS_FILE):
        self._path = path
        self._lock = threading.RLock()
        self._settings = Settings()
        self.load()

    def load(self) -> Settings:
        with self._lock:
            if self._path.exists():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    self._settings = Settings(**raw)
                except Exception:
                    # 配置损坏时回落到默认值，不阻塞启动
                    self._settings = Settings()
            else:
                self.save()
            return self._settings

    def save(self) -> None:
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(self._settings.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp, self._path)

    @property
    def settings(self) -> Settings:
        return self._settings

    def update(self, patch: dict[str, Any]) -> Settings:
        with self._lock:
            data = self._settings.model_dump()
            _deep_merge(data, patch)
            self._settings = Settings(**data)
            self.save()
            return self._settings


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> None:
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


ensure_dirs()
settings_store = SettingsStore()

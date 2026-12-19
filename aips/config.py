"""aips 全局配置、路径与设置持久化。

Local-First 原则：所有可写路径都落在工程目录内部，绝不写系统临时目录或用户桌面。
本模块不依赖 app/ 目录，V1.1 起 aips 为独立可运行包。
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# ----------------------------------------------------------------------------
# 目录（全部位于工程根目录内）
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
AIPS_DIR = PROJECT_ROOT / "aips"
UI_DIR = AIPS_DIR / "ui"

CONFIG_DIR = PROJECT_ROOT / "config" / "aips"
DATA_DIR = PROJECT_ROOT / "data" / "aips"
LOG_DIR = DATA_DIR / "logs"
SMOKE_DIR = DATA_DIR / "smoke"
WORK_DIR = PROJECT_ROOT / "work" / "aips"
UPLOAD_DIR = WORK_DIR / "uploads"
OUTPUT_DIR = WORK_DIR / "outputs"
PREVIEW_DIR = WORK_DIR / "previews"

SETTINGS_FILE = CONFIG_DIR / "settings.json"
RUNTIME_FILE = DATA_DIR / "runtime.json"
VENDOR_BASELINE_FILE = DATA_DIR / "vendor_baseline.json"

VENDOR_DIR = PROJECT_ROOT / "vendor" / "Stable-main"

# 补偿强度：1.0 = 完全按平滑轨迹拉正，0.0 = 不补偿。
# 跟踪漂移严重时全量补偿会把漂移"反拖"成画面晃动，故允许部分稳定化。
STABILIZE_STRENGTH = float(os.environ.get("AIPS_STABILIZE_STRENGTH", "1.0"))

# 直通判定：源片自身已经够稳（高频抖动低于阈值）时不再补偿，避免"稳定化反而更抖"。
# 取值：auto（默认，按源片抖动自动判定）/ on（强制直通）/ off（关闭直通，始终补偿）。
# 注意：这里只放默认值，不在此处解析环境变量——导入期 float() 遇到非法输入会直接崩溃，
# 且写死默认值才能支持"同一进程内改环境变量做对照实验"。实际生效值由下面的函数实时解析。
STABLE_PASS_MODE = "auto"
STABLE_PASS_JITTER = 0.3


def stable_pass_mode() -> str:
    """读取直通开关（auto/on/off）；每次实时读环境变量，便于同一进程内做对照实验。"""
    return str(os.environ.get("AIPS_STABLE_PASS", STABLE_PASS_MODE)).strip().lower()


def stable_pass_jitter_threshold() -> float:
    """读取直通抖动阈值（px）；缺失或非法值退回模块级默认。"""
    try:
        value = float(os.environ.get("AIPS_STABLE_PASS_JITTER", STABLE_PASS_JITTER))
    except (TypeError, ValueError):
        return STABLE_PASS_JITTER
    return value if value > 0 else STABLE_PASS_JITTER


def ensure_dirs() -> None:
    for d in (
        CONFIG_DIR,
        DATA_DIR,
        LOG_DIR,
        SMOKE_DIR,
        WORK_DIR,
        UPLOAD_DIR,
        OUTPUT_DIR,
        PREVIEW_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# 枚举
# ----------------------------------------------------------------------------
ServiceMode = Literal["LOCAL_ONLY", "LOCAL_VLM", "CLOUD_VLM"]
QualityProfileName = Literal["fast", "balanced", "strong"]
ProviderRole = Literal["local", "cloud"]

SERVICE_MODES: tuple[str, ...] = ("LOCAL_ONLY", "LOCAL_VLM", "CLOUD_VLM")
QUALITY_NAMES: tuple[str, ...] = ("fast", "balanced", "strong")

MODE_LABELS = {
    "LOCAL_ONLY": "纯本地",
    "LOCAL_VLM": "本地视觉模型",
    "CLOUD_VLM": "云端视觉模型",
}

# 回环地址集合：离线模式下依然允许访问（本机服务不算外传）
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0", ""}


# ----------------------------------------------------------------------------
# provider 配置
# ----------------------------------------------------------------------------
LOCAL_KINDS = ("ollama", "lmstudio", "llamacpp", "custom")
CLOUD_KINDS = ("openai_compatible", "qwen", "gemini", "mimo", "custom")


class ProviderConfig(BaseModel):
    """本地 / 云端 provider 的统一配置结构。"""

    enabled: bool = False
    kind: str = "custom"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    timeout_s: float = Field(default=8.0, ge=1.0, le=120.0)
    max_tokens: int = Field(default=512, ge=16, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # 云端必须显式开启才允许把画面帧发出去
    allow_frame_upload: bool = False

    @field_validator("base_url")
    @classmethod
    def _strip_url(cls, v: str) -> str:
        return (v or "").strip().rstrip("/")

    def is_configured(self) -> bool:
        return bool(self.base_url and self.model)

    @property
    def host(self) -> str:
        from urllib.parse import urlparse

        try:
            return urlparse(self.base_url).hostname or ""
        except Exception:  # pragma: no cover - 非法 URL 直接视为非回环
            return ""

    def is_loopback(self) -> bool:
        return self.host.lower() in LOOPBACK_HOSTS


# ----------------------------------------------------------------------------
# 守卫策略
# ----------------------------------------------------------------------------
class GuardPolicy(BaseModel):
    """硬约束阈值。调大只会更保守，不允许被 UI 关掉。"""

    # 离线模式开启时，禁止一切非回环出网（云端 provider 直接被判不可用）
    offline_mode: bool = True
    # 本地视觉模型至少需要的空闲显存（MB），低于此值判定「显存不足」
    min_free_vram_mb: int = 1600
    # 云端 provider 必须同时满足：enabled + base_url + model + api_key
    require_api_key: bool = True
    # 连接测试 / 网络探测超时
    net_probe_timeout_s: float = Field(default=2.5, ge=0.3, le=30.0)
    # 探测结果缓存时间，避免 UI 反复点击把本机打满
    net_probe_ttl_s: float = Field(default=20.0, ge=0.0, le=600.0)
    # 是否允许探测显存（关闭后一律按「显存未知=不足」处理）
    probe_vram: bool = True


# ----------------------------------------------------------------------------
# 设置
# ----------------------------------------------------------------------------
class Settings(BaseModel):
    # --- 服务 ---
    host: str = "127.0.0.1"
    port: int = Field(default=7860, ge=1024, le=65535)
    port_auto_switch: bool = True
    allow_lan: bool = False  # 默认只绑回环

    # --- 运行模式 ---
    service_mode: ServiceMode = "LOCAL_ONLY"
    quality_profile: QualityProfileName = "balanced"

    # --- provider ---
    local_vlm: ProviderConfig = Field(
        default_factory=lambda: ProviderConfig(
            kind="ollama",
            base_url="http://127.0.0.1:11434",
            model="qwen2.5vl:3b",
            timeout_s=6.0,
        )
    )
    cloud_vlm: ProviderConfig = Field(
        default_factory=lambda: ProviderConfig(
            kind="openai_compatible",
            base_url="",
            model="",
            timeout_s=10.0,
            allow_frame_upload=False,
        )
    )

    # --- 守卫 ---
    guard: GuardPolicy = Field(default_factory=GuardPolicy)

    def bind_host(self) -> str:
        return "0.0.0.0" if self.allow_lan else "127.0.0.1"

    def provider(self, role: str) -> ProviderConfig:
        if role == "local":
            return self.local_vlm
        if role == "cloud":
            return self.cloud_vlm
        raise ValueError(f"未知 provider 角色: {role}")

    def public_dict(self) -> dict[str, Any]:
        """对外输出：api_key 一律脱敏，只回显是否存在与末四位。"""
        d = self.model_dump()
        for key in ("local_vlm", "cloud_vlm"):
            block = d.get(key, {})
            raw = block.pop("api_key", "") or ""
            block["has_api_key"] = bool(raw)
            block["api_key_tail"] = raw[-4:] if len(raw) > 4 else ""
        d["bind_host"] = self.bind_host()
        return d


class SettingsStore:
    """线程安全的设置读写，写入用临时文件 + 原子替换。"""

    def __init__(self, path: Path = SETTINGS_FILE):
        self._path = path
        self._lock = threading.RLock()
        self._settings = Settings()
        self.load()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def settings(self) -> Settings:
        return self._settings

    def load(self) -> Settings:
        with self._lock:
            if self._path.exists():
                try:
                    raw = json.loads(self._path.read_text(encoding="utf-8"))
                    self._settings = Settings(**raw)
                except Exception:
                    # 配置损坏时回落默认值，绝不阻塞启动
                    self._settings = Settings()
            else:
                self._settings = Settings()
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

    def patch(self, patch: dict[str, Any]) -> Settings:
        """深合并补丁；api_key 传空串表示「保留原值」，传 null 表示清空。"""
        with self._lock:
            data = self._settings.model_dump()
            for role in ("local_vlm", "cloud_vlm"):
                block = patch.get(role)
                if isinstance(block, dict) and "api_key" in block:
                    if block["api_key"] == "":
                        block.pop("api_key")
                    elif block["api_key"] is None:
                        block["api_key"] = ""
            _deep_merge(data, patch)
            self._settings = Settings(**data)
            self.save()
            return self._settings


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> None:
    for k, v in patch.items():
        if k not in base:
            continue
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_merge(base[k], v)
        else:
            base[k] = v


ensure_dirs()
settings_store = SettingsStore()

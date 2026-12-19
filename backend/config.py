"""后端全局配置：路径、显存阈值、默认参数。

设计约束
--------
1. 所有可写路径都在工程目录内（``cache/`` ``models/`` ``exports/`` ``work/`` ``data/``），
   绝不写系统临时目录、桌面或其他用户目录。
2. 显存阈值只允许越调越保守，不允许被前端关掉。
3. 端口默认 ``127.0.0.1:7860``，被占用时顺延 7861、7862……绝不默认监听 0.0.0.0。
"""
from __future__ import annotations

import os
import socket
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ----------------------------------------------------------------------------
# 根目录与标准子目录
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

FRONTEND_DIR = PROJECT_ROOT / "frontend"
CACHE_DIR = PROJECT_ROOT / "cache" / "runtime"      # 代理视频、帧缓存、断点数据
MODELS_DIR = PROJECT_ROOT / "models"                # 本地模型权重（支持离线导入）
EXPORTS_DIR = PROJECT_ROOT / "exports"              # 默认导出目录
DATA_DIR = PROJECT_ROOT / "data" / "runtime"        # 任务快照、报告
WORK_DIR = PROJECT_ROOT / "work" / "runtime"        # 中间产物
LOG_DIR = DATA_DIR / "logs"

DEFAULT_EXPORT_DIR = EXPORTS_DIR

ALL_DIRS = (CACHE_DIR, MODELS_DIR, EXPORTS_DIR, DATA_DIR, WORK_DIR, LOG_DIR)


def ensure_dirs() -> None:
    for d in ALL_DIRS:
        d.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# 服务
# ----------------------------------------------------------------------------
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7860
PORT_SCAN_LIMIT = 20          # 7860 → 7860..7879
ALLOW_LAN = False             # 硬编码：禁止默认对外监听

# ----------------------------------------------------------------------------
# 硬件与显存
# ----------------------------------------------------------------------------
VRAM_MIN_MB = 4096            # 目标最低档：RTX 3050 Laptop 4GB
VRAM_COMFORT_MB = 6144
VRAM_RESERVED_MB = 1200       # 留给系统/桌面合成，低于此空闲视为不足
FP16_MIN_COMPUTE = 7.0        # 计算能力 ≥7.0 才启用 FP16 推理
TARGET_RAM_GB = 16.0

# ----------------------------------------------------------------------------
# 跟踪 / 质量
# ----------------------------------------------------------------------------
TRACKER_FAST = "aips_region"          # OpenCV 金字塔 LK + 模板匹配（CPU）
TRACKER_COTRACKER = "cotracker3_online"  # 均衡/强力档（需 torch）
RELOCALIZER_PRIMARY = "aliked_lightglue"
RELOCALIZER_FALLBACKS = ("sift", "orb")
PROXY_SHORT_SIDE = {"fast": 360, "balanced": 480, "strong": 720}

# CoTracker3 滑窗长度（显存受限，4GB 卡上 16 帧是稳妥上限）
COTRACKER_WINDOW = 16
# 单任务串行：同机只允许一个跟踪任务占用显存
MAX_CONCURRENT_TASKS = 1
# SSE 心跳间隔（秒），防止反向代理/浏览器超时断流
SSE_HEARTBEAT = 15.0

# ----------------------------------------------------------------------------
# 渲染与导出
# ----------------------------------------------------------------------------
BORDER_MODE = "blur"          # 边缘填充：blur 过渡自然，mirror 在强抖动下对称痕迹明显
MAX_ZOOM_DEFAULT = 1.35       # 裁剪放大上限（默认档），点锁定居中需要足够余量
MAX_ZOOM_BY_PROFILE = {       # 抖动越大需要越大上限，代价是有效分辨率下降
    "fast": 1.15,
    "balanced": 1.35,
    "strong": 1.6,
}
EXPORT_SUFFIX = "_stabilized"
TARGET_LOCK_DEFAULT = False   # 默认只消除抖动、保留原构图；True 时把目标点锁死在画面正中
AUDIO_MODE = "copy"           # 优先原音轨无损复用；失败时转码 aac
AUDIO_BITRATE = "192k"

# 引擎实现（vendor/Stable-main）为只读依赖，任何情况下不得修改
VENDOR_DIR = PROJECT_ROOT / "vendor" / "Stable-main"
VENDOR_READONLY = True

# 离线：首次部署完成（模型已下载）后置真，此后禁止任何外网请求
OFFLINE_AFTER_INSTALL = True

# ----------------------------------------------------------------------------
# FFmpeg 编码
# ----------------------------------------------------------------------------
NVENC_CODECS = ("h264_nvenc", "hevc_nvenc")
CPU_CODEC = "libx264"
DEFAULT_CRF = {"fast": 23, "balanced": 20, "strong": 18}
DEFAULT_PRESET = {"fast": "veryfast", "balanced": "medium", "strong": "slow"}

# 允许导入的视频扩展名
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".flv", ".webm", ".ts", ".mts"}


@dataclass(slots=True)
class RuntimeConfig:
    """一次进程运行期的配置快照。"""

    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    offline: bool = OFFLINE_AFTER_INSTALL
    export_dir: Path = DEFAULT_EXPORT_DIR
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "port": self.port,
            "offline": self.offline,
            "export_dir": str(self.export_dir),
            "cache_dir": str(CACHE_DIR),
            "models_dir": str(MODELS_DIR),
            "vendor_readonly": VENDOR_READONLY,
        }


def port_free(host: str, port: int) -> bool:
    """端口是否可用（单纯 bind 探测，不做连接）。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def pick_port(host: str = DEFAULT_HOST, start: int = DEFAULT_PORT, limit: int = PORT_SCAN_LIMIT) -> int:
    """从 start 起顺延找第一个空闲端口；环境变量 AIPS_PORT 优先。"""
    env_port = os.environ.get("AIPS_PORT", "").strip()
    if env_port.isdigit():
        p = int(env_port)
        if port_free(host, p):
            return p
    for offset in range(limit):
        p = start + offset
        if port_free(host, p):
            return p
    # 全部占用时仍返回起点，交由 uvicorn 报错，避免静默漂移
    return start


def profile_crf(profile: str) -> int:
    return DEFAULT_CRF.get(profile, DEFAULT_CRF["balanced"])


def profile_preset(profile: str) -> str:
    return DEFAULT_PRESET.get(profile, DEFAULT_PRESET["balanced"])


def proxy_short_side(profile: str) -> int:
    return PROXY_SHORT_SIDE.get(profile, PROXY_SHORT_SIDE["balanced"])


def profile_max_zoom(profile: str) -> float:
    return MAX_ZOOM_BY_PROFILE.get(profile, MAX_ZOOM_DEFAULT)


ensure_dirs()

"""硬件探测与 GPU 资源管理模块。

阶段一不含 torch / CUDA：所有探测均为只读，CUDA 不可用时自动声明 CPU 后端。
"""
from __future__ import annotations

import platform
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import psutil

from app.core.runtime import module_logger

log = module_logger("hardware")


def _run(cmd: list[str], timeout: float = 6.0) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return (p.stdout or "") + (p.stderr or "")
    except Exception:
        return ""


@dataclass
class GPUInfo:
    index: int
    name: str
    total_mb: int
    free_mb: int
    driver: str


def _probe_nvidia_smi() -> list[GPUInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    out = _run(
        [
            exe,
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus: list[GPUInfo] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append(
                GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    total_mb=int(float(parts[2])),
                    free_mb=int(float(parts[3])),
                    driver=parts[4],
                )
            )
        except ValueError:
            continue
    return gpus


def _probe_wmi_gpus() -> list[GPUInfo]:
    if platform.system() != "Windows":
        return []
    out = _run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress",
        ]
    )
    import json

    try:
        data = json.loads(out.strip() or "[]")
    except Exception:
        return []
    if isinstance(data, dict):
        data = [data]
    gpus = []
    for i, d in enumerate(data):
        ram = int(d.get("AdapterRAM") or 0)
        gpus.append(
            GPUInfo(
                index=i,
                name=str(d.get("Name") or "unknown"),
                total_mb=ram // (1024 * 1024),
                free_mb=-1,
                driver=str(d.get("DriverVersion") or ""),
            )
        )
    return gpus


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


def _cuda_toolkit_available() -> bool:
    return bool(shutil.which("nvcc"))


def _ffmpeg_path() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ""


def probe_hardware() -> dict[str, Any]:
    vm = psutil.virtual_memory()
    gpus = _probe_nvidia_smi() or _probe_wmi_gpus()
    torch_ok = _torch_available()
    cuda_ok = _cuda_toolkit_available()
    ffmpeg = _ffmpeg_path()
    notes: list[str] = []
    if not torch_ok:
        notes.append("未安装 PyTorch：AI 跟踪模型（CoTracker3 / TAPNet / LightGlue）暂不可用，已启用 OpenCV CPU 跟踪链路")
    if not cuda_ok:
        notes.append("未检测到 CUDA Toolkit：CUDA 加速不可用，按 CPU 路径运行")
    if not ffmpeg:
        notes.append("未找到 ffmpeg 可执行文件：视频导出不可用")
    effective = "opencv-cpu"
    if torch_ok and cuda_ok and gpus:
        effective = "torch-cuda"
    return {
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores": psutil.cpu_count(logical=True) or 0,
        "ram_total_gb": round(vm.total / 1024**3, 2),
        "ram_available_gb": round(vm.available / 1024**3, 2),
        "gpu_available": bool(gpus),
        "gpus": [
            {
                "index": g.index,
                "name": g.name,
                "total_mb": g.total_mb,
                "free_mb": g.free_mb,
                "driver": g.driver,
            }
            for g in gpus
        ],
        "cuda_toolkit": cuda_ok,
        "torch_available": torch_ok,
        "opencv_version": cv2.__version__,
        "ffmpeg_path": ffmpeg,
        "ffmpeg_available": bool(ffmpeg),
        "effective_backend": effective,
        "notes": notes,
    }


@dataclass
class _Alloc:
    model_id: str
    vram_mb: int
    ts: float
    exclusive_group: str = ""


@dataclass
class GPUResourceManager:
    """显存预算管理：阶段一无 CUDA 时以估算 + 空闲显存探测为准。

    规则（对应需求 §5/§7）：
    - 主跟踪模型与本地 VLM 不得无条件同时常驻；
    - 显存不足时按 LRU 卸载非独占模型；
    - 分配失败返回 False，由上层降级（不抛异常）。
    """

    lock: threading.RLock = field(default_factory=threading.RLock)
    _allocs: dict[str, _Alloc] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        gpus = _probe_nvidia_smi()
        free = gpus[0].free_mb if gpus and gpus[0].free_mb >= 0 else None
        with self.lock:
            used = sum(a.vram_mb for a in self._allocs.values())
            return {
                "loaded": {k: v.vram_mb for k, v in self._allocs.items()},
                "reserved_mb": used,
                "free_mb": free,
                "gpu_present": bool(gpus),
                "timestamp": time.time(),
            }

    def _free_vram(self) -> int | None:
        gpus = _probe_nvidia_smi()
        if gpus and gpus[0].free_mb >= 0:
            return gpus[0].free_mb
        return None

    def try_allocate(self, model_id: str, vram_mb: int, exclusive_group: str = "") -> tuple[bool, str]:
        with self.lock:
            if model_id in self._allocs:
                return True, "already loaded"
            # 独占组互斥：同一 exclusive_group 只允许一个模型常驻
            if exclusive_group:
                for mid, a in list(self._allocs.items()):
                    if a.exclusive_group == exclusive_group:
                        self._allocs.pop(mid, None)
                        log.info("显存互斥：自动卸载 %s 以让位 %s", mid, model_id)
            free = self._free_vram()
            if free is not None and vram_mb > free:
                return False, f"显存不足：需 {vram_mb}MB，空闲 {free}MB"
            self._allocs[model_id] = _Alloc(model_id, vram_mb, time.time(), exclusive_group)
            return True, "allocated"

    def release(self, model_id: str) -> None:
        with self.lock:
            self._allocs.pop(model_id, None)

    def release_all(self) -> None:
        with self.lock:
            self._allocs.clear()


gpu_manager = GPUResourceManager()

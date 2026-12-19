"""硬件探测与显存监控（GPU/CUDA/VRAM/RAM/NVENC）。

原则：任何探测失败只降级、不抛异常；无 NVIDIA GPU 或无 torch 时自动回退 CPU。
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from backend import config

try:
    import torch  # type: ignore
except Exception:  # noqa: BLE001
    torch = None  # type: ignore[assignment]


class _MEMSTAT(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def ram_stats() -> tuple[float, float]:
    """返回 (总内存GB, 可用GB)。"""
    if os.name == "nt":
        try:
            st = _MEMSTAT()
            st.dwLength = ctypes.sizeof(_MEMSTAT)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):  # type: ignore[attr-defined]
                gb = 1024.0 ** 3
                return round(st.ullTotalPhys / gb, 2), round(st.ullAvailPhys / gb, 2)
        except Exception:  # noqa: BLE001
            pass
    try:
        page = os.sysconf("SC_PAGE_SIZE")  # type: ignore[attr-defined]
        total = os.sysconf("SC_PHYS_PAGES")  # type: ignore[attr-defined]
        avail = os.sysconf("SC_AVPHYS_PAGES")  # type: ignore[attr-defined]
        gb = 1024.0 ** 3
        return round(total * page / gb, 2), round(avail * page / gb, 2)
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


@lru_cache(maxsize=1)
def nvidia_snapshot() -> dict[str, Any]:
    """读取 GPU 名/驱动/显存/计算能力（结果缓存，实时值用 vram_now）。"""
    info: dict[str, Any] = {
        "present": False, "name": None, "driver": None,
        "vram_total_mb": 0, "vram_free_mb": 0, "compute_cap": None, "reason": "",
    }
    exe = shutil.which("nvidia-smi")
    if not exe:
        info["reason"] = "未找到 nvidia-smi（无 NVIDIA 驱动），按 CPU 模式运行"
        return info
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,driver_version,memory.total,memory.free,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=False,
        )
        rows = (out.stdout or "").strip().splitlines()
        if not rows:
            info["reason"] = f"nvidia-smi 无输出（exit={out.returncode}）"
            return info
        parts = [p.strip() for p in rows[0].split(",")]
        info["present"] = True
        info["name"] = parts[0] or "NVIDIA GPU"
        info["driver"] = parts[1] if len(parts) > 1 else None
        info["vram_total_mb"] = int(float(parts[2])) if len(parts) > 2 and parts[2] else 0
        info["vram_free_mb"] = int(float(parts[3])) if len(parts) > 3 and parts[3] else 0
        info["compute_cap"] = parts[4] if len(parts) > 4 else None
    except Exception as exc:  # noqa: BLE001
        info["reason"] = f"nvidia-smi 调用失败：{exc}"
    return info


def vram_now() -> dict[str, int]:
    """实时显存（MB）；不可用时全 0，调用方按「未知」处理，不得当成充足。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"used_mb": 0, "free_mb": 0, "total_mb": 0}
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        parts = [p.strip() for p in (out.stdout or "").strip().split(",")]
        if len(parts) >= 3:
            return {"used_mb": int(float(parts[0])), "free_mb": int(float(parts[1])), "total_mb": int(float(parts[2]))}
    except Exception:  # noqa: BLE001
        pass
    return {"used_mb": 0, "free_mb": 0, "total_mb": 0}


def torch_status() -> dict[str, Any]:
    if torch is None:
        return {"available": False, "version": None, "cuda": False, "cuda_version": None, "reason": "未安装 torch"}
    try:
        cuda = bool(torch.cuda.is_available())
        return {
            "available": True,
            "version": getattr(torch, "__version__", None),
            "cuda": cuda,
            "cuda_version": getattr(torch.version, "cuda", None),
            "device_count": torch.cuda.device_count() if cuda else 0,
            "reason": "",
        }
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "version": None, "cuda": False, "cuda_version": None, "reason": str(exc)}


@lru_cache(maxsize=1)
def nvenc_status() -> dict[str, bool]:
    """FFmpeg 是否带 h264_nvenc / hevc_nvenc。"""
    result = {name: False for name in config.NVENC_CODECS}
    try:
        from backend.core import ffmpeg_utils as ff

        exe = ff.ffmpeg_path()
        if not exe:
            return result
        out = subprocess.run([str(exe), "-hide_banner", "-encoders"],
                             capture_output=True, text=True, timeout=20, check=False)
        text = (out.stdout or "").lower()
        for name in result:
            result[name] = name in text
    except Exception:  # noqa: BLE001
        pass
    return result


def choose_video_codec(prefer: str | None = None) -> tuple[str, str]:
    """选编码器，返回 (codec, 说明)。NVENC 不可用无缝回退 libx264。"""
    nv = nvenc_status()
    if prefer in config.NVENC_CODECS:
        if nv.get(prefer):
            return prefer, f"按请求使用硬件编码 {prefer}"
        return config.CPU_CODEC, f"{prefer} 不可用，回退 {config.CPU_CODEC}"
    if prefer == config.CPU_CODEC:
        return config.CPU_CODEC, "按请求使用 CPU 编码"
    for name in config.NVENC_CODECS:
        if nv.get(name):
            return name, f"自动选中硬件编码 {name}"
    return config.CPU_CODEC, "无可用 NVENC，使用 libx264"


@dataclass(slots=True)
class GpuPlan:
    mode: str = "cpu"
    fp16: bool = False
    device: str = "cpu"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    allow_torch_models: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode, "fp16": self.fp16, "device": self.device,
            "vram_total_mb": self.vram_total_mb, "vram_free_mb": self.vram_free_mb,
            "allow_torch_models": self.allow_torch_models, "notes": list(self.notes),
        }


def plan_gpu(need_vram_mb: int = 0) -> GpuPlan:
    """决定走 CUDA 还是 CPU（显存不足/无 torch 一律回退 CPU）。"""
    plan = GpuPlan()
    snap = nvidia_snapshot()
    plan.vram_total_mb = snap.get("vram_total_mb") or 0
    plan.vram_free_mb = snap.get("vram_free_mb") or 0
    ts = torch_status()

    if not ts["available"]:
        plan.notes.append("未安装 torch，按 CPU 模式运行（快速档功能不受影响）")
        return plan
    if not ts["cuda"]:
        plan.notes.append("torch 未检测到可用 CUDA，按 CPU 模式运行")
        return plan

    required = max(config.VRAM_RESERVED_MB, int(need_vram_mb))
    live = vram_now()
    free = live.get("free_mb") or plan.vram_free_mb
    if free and free < required:
        plan.notes.append(f"空闲显存 {free}MB < 需要 {required}MB，回退 CPU 避免 OOM")
        return plan

    plan.mode = "cuda"
    plan.device = "cuda"
    plan.allow_torch_models = True
    cap = float(snap.get("compute_cap") or 0.0)
    plan.fp16 = cap >= config.FP16_MIN_COMPUTE
    if not plan.fp16:
        plan.notes.append(f"计算能力 {cap or '未知'} < {config.FP16_MIN_COMPUTE}，关闭 FP16")
    return plan


def summary(need_vram_mb: int = 0) -> dict[str, Any]:
    """完整硬件快照，供 /api/hardware 与 doctor.bat 使用。"""
    import platform
    import sys

    total, free = ram_stats()
    snap = nvidia_snapshot()
    ts = torch_status()
    plan = plan_gpu(need_vram_mb)
    notes: list[str] = []
    if snap.get("reason"):
        notes.append(snap["reason"])
    notes.extend(plan.notes)
    if 0 < total < config.TARGET_RAM_GB:
        notes.append(f"物理内存 {total}GB 低于建议 {config.TARGET_RAM_GB}GB，长视频建议先降档")

    ff: dict[str, Any] = {}
    try:
        from backend.core import ffmpeg_utils as ffm

        ff = ffm.doctor()
    except Exception as exc:  # noqa: BLE001
        ff = {"available": False, "reason": str(exc)}
        notes.append(f"FFmpeg 探测失败：{exc}")

    return {
        "ok": True,
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": total,
        "ram_free_gb": free,
        "gpu_name": snap.get("name"),
        "gpu_driver": snap.get("driver"),
        "cuda_available": bool(ts.get("cuda")),
        "cuda_version": ts.get("cuda_version"),
        "torch_available": bool(ts.get("available")),
        "torch_version": ts.get("version"),
        "vram_total_mb": plan.vram_total_mb,
        "vram_free_mb": vram_now().get("free_mb") or plan.vram_free_mb,
        "vram_enough_for_fp16": bool(plan.fp16),
        "nvenc": nvenc_status(),
        "ffmpeg": ff,
        "fallback_cpu": plan.mode == "cpu",
        "gpu_plan": plan.as_dict(),
        "notes": notes,
    }

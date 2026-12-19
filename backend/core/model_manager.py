"""模型权重管理：登记、离线校验、按需加载与卸载。

离线约束
--------
首次部署（``install.bat``）允许下载；部署完成后 ``config.OFFLINE_AFTER_INSTALL=True``，
此后 :func:`ensure_model` 一律**拒绝**网络下载，只接受 ``models/`` 目录里已存在的
权重（用户也可手动拷贝权重进来，实现完全断网导入）。

显存约束
--------
4GB VRAM：同一时刻只允许一个重模型驻留（CoTracker3 或 ALIKED+LightGlue），
切换时先释放前一个，避免叠加占满。
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from backend import config
from backend.core import hardware

MANIFEST_FILE = config.MODELS_DIR / "manifest.json"

# 每个模型的最小显存需求（MB），用于 plan_gpu 决策
VRAM_NEED_MB = {"cotracker3": 2600, "aliked_lightglue": 1800, "subpixel_ecc": 0}


@dataclass(slots=True)
class ModelSpec:
    name: str
    role: str                    # tracker | relocalizer | subpixel
    filename: str                # models/ 下的相对文件名
    license: str
    requires_gpu: bool
    need_vram_mb: int = 0
    url: str = ""                # 仅首次部署使用；离线时禁止访问
    sha256: str = ""
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="cotracker3",
        role="tracker",
        filename="cotracker3_offline.pth",
        license="CC-BY-NC-4.0 (Meta)",
        requires_gpu=False,
        need_vram_mb=VRAM_NEED_MB["cotracker3"],
        url="https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth",
        note="均衡/强力档主跟踪器；无权重时自动回退 aips_region（CPU）",
    ),
    ModelSpec(
        name="aliked_lightglue",
        role="relocalizer",
        filename="aliked_lightglue.onnx",
        license="Apache-2.0 / BSD-3-Clause",
        requires_gpu=False,
        need_vram_mb=VRAM_NEED_MB["aliked_lightglue"],
        note="强力档关键帧重定位；缺权重时降级 SIFT → ORB",
    ),
    ModelSpec(
        name="subpixel_ecc",
        role="subpixel",
        filename="",  # 纯算法，无需权重
        license="Apache-2.0 (OpenCV)",
        requires_gpu=False,
        note="ECC/LK 亚像素精修，无外部权重",
    ),
)

_lock = threading.RLock()
_loaded: dict[str, Any] = {}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> dict[str, Any]:
    if MANIFEST_FILE.exists():
        try:
            return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def _spec_path(spec: ModelSpec) -> Path:
    return config.MODELS_DIR / spec.filename if spec.filename else config.MODELS_DIR


def describe(spec: ModelSpec) -> dict[str, Any]:
    """单模型状态：是否存在、校验是否通过、当前能否被任务使用。"""
    manifest = load_manifest()
    entry = (manifest.get("models") or {}).get(spec.name) or {}
    path = _spec_path(spec)
    present = bool(spec.filename) and path.exists()
    size_mb = round(path.stat().st_size / 1048576, 2) if present else 0.0
    digest = None
    verified = False

    if present:
        expect = (entry.get("sha256") or spec.sha256 or "").lower()
        if expect:
            digest = _sha256(path)
            verified = digest.lower() == expect
        else:
            verified = True  # 无期望值时只做存在性校验

    available = True
    reason = ""
    if not spec.filename:
        available = True
        reason = "纯算法模块，无权重依赖"
    elif not present:
        available = False
        reason = f"权重缺失：{path}"
    elif not verified:
        available = False
        reason = "sha256 校验未通过，请重新导入权重"

    if available and spec.requires_gpu:
        plan = hardware.plan_gpu(spec.need_vram_mb)
        if plan.mode != "cuda":
            available = False
            reason = "GPU 不可用：" + ("；".join(plan.notes) or "显存不足")

    if spec.role == "tracker" and spec.name == "cotracker3" and available:
        ts = hardware.torch_status()
        if not ts.get("available"):
            available = False
            reason = "未安装 torch，无法加载 CoTracker3（已自动使用 CPU 快速档）"

    return {
        "name": spec.name,
        "role": spec.role,
        "local_path": str(path),
        "present": present,
        "size_mb": size_mb,
        "sha256": digest,
        "license": spec.license,
        "requires_gpu": spec.requires_gpu,
        "available": available,
        "reason": reason or spec.note,
        "need_vram_mb": spec.need_vram_mb,
    }


def catalog() -> dict[str, Any]:
    return {
        "ok": True,
        "models_dir": str(config.MODELS_DIR),
        "offline": config.OFFLINE_AFTER_INSTALL,
        "semantics": "available=false 时会自动降级，不会中断任务",
        "models": [describe(s) for s in SPECS],
    }


def get(name: str) -> ModelSpec | None:
    for s in SPECS:
        if s.name == name:
            return s
    return None


def ensure_model(name: str, *, allow_download: bool = False) -> dict[str, Any]:
    """确认模型可用；离线状态下绝不发起下载。"""
    spec = get(name)
    if spec is None:
        return {"ok": False, "reason": f"未知模型 {name}"}
    state = describe(spec)
    if state["available"]:
        return {"ok": True, "model": state}
    if not spec.filename:
        return {"ok": True, "model": state}

    if config.OFFLINE_AFTER_INSTALL or not allow_download:
        return {
            "ok": False,
            "model": state,
            "reason": "离线模式：禁止联网下载，请把权重放入 models/ 目录（文件名见 local_path）",
        }
    return download(spec)


def download(spec: ModelSpec, timeout: float = 600.0) -> dict[str, Any]:
    """首次部署专用下载（断点续传 + sha256 校验）。离线模式不调用本函数。"""
    import urllib.request

    if not spec.url:
        return {"ok": False, "reason": "该模型未登记下载地址，请手动放入 models/"}
    dst = _spec_path(spec)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    offset = tmp.stat().st_size if tmp.exists() else 0
    req = urllib.request.Request(spec.url)
    if offset:
        req.add_header("Range", f"bytes={offset}-")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("ab" if offset else "wb") as fh:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"下载失败（已保留断点 {tmp.name}）：{exc}"}
    tmp.replace(dst)
    return {"ok": True, "model": describe(spec), "sha256": _sha256(dst)}


def acquire(name: str) -> dict[str, Any]:
    """按需加载：同一时刻只驻留一个重模型，先卸载其它。"""
    spec = get(name)
    if spec is None:
        return {"ok": False, "reason": f"未知模型 {name}"}
    state = describe(spec)
    if not state["available"]:
        return {"ok": False, "model": state, "reason": state["reason"]}

    with _lock:
        heavy = [k for k in _loaded if VRAM_NEED_MB.get(k, 0) > 0]
        for k in heavy:
            if k != name:
                release(k)
        _loaded.setdefault(name, {"loaded": True, "role": spec.role})
    return {"ok": True, "model": state, "loaded": sorted(_loaded)}


def release(name: str | None = None) -> dict[str, Any]:
    """卸载模型并触发 GC（torch 存在时清 CUDA 缓存）。"""
    import gc

    with _lock:
        victims = list(_loaded) if name is None else [k for k in _loaded if k == name]
        for k in victims:
            _loaded.pop(k, None)
    gc.collect()
    freed = False
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            freed = True
    except Exception:  # noqa: BLE001
        pass
    return {"ok": True, "released": victims, "cuda_cache_cleared": freed, "loaded": sorted(_loaded)}


def loaded() -> list[str]:
    return sorted(_loaded)


def scan() -> dict[str, Any]:
    """扫描 models/ 目录，输出可离线导入的权重文件清单。"""
    files = []
    for p in sorted(config.MODELS_DIR.glob("*")):
        if p.is_file() and p.suffix.lower() in {".pth", ".pt", ".onnx", ".bin", ".safetensors"}:
            files.append({"name": p.name, "size_mb": round(p.stat().st_size / 1048576, 2)})
    matched = {s.filename for s in SPECS if s.filename}
    return {
        "ok": True,
        "models_dir": str(config.MODELS_DIR),
        "files": files,
        "unmatched": [f["name"] for f in files if f["name"] not in matched],
    }

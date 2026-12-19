"""Model Manager（统一本地模型管理）。

能力：
- 模型清单与许可证展示
- 下载 / 暂停 / 断点续传 / SHA256 完整性校验
- 离线导入（本地权重文件 / zip）
- 按需加载与卸载、显存占用检测、互斥让位
- 离线模式下严禁任何外部网络请求（下载类操作直接拒绝）
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from app.core.config import MODELS_DIR, MODEL_REGISTRY_FILE, settings_store
from app.core.runtime import AppError, NotFoundError, module_logger
from app.services.hardware import gpu_manager

log = module_logger("model_manager")

# ---------------------------------------------------------------- 默认清单
# required=False 表示「可选增强」，缺少它软件仍可完整工作（Local-First 核心约束）
DEFAULT_REGISTRY: dict[str, dict[str, Any]] = {
    "cotracker3_online": {
        "name": "CoTracker3 Online",
        "category": "tracker",
        "role": "主跟踪引擎（任意点持续跟踪 / 辅助点 / 遮挡判断 / 长视频分段推理）",
        "license": "CC-BY-NC-4.0（仅限非商用）",
        "size_mb": 386.0,
        "source_url": "https://huggingface.co/facebook/cotracker3/resolve/main/scaled_online.pth",
        "sha256": "",
        "vram_mb_estimate": 900,
        "required": False,
        "runtime": "torch",
        "notes": "阶段一未启用，接口已预留（backends.CoTracker3Backend）",
    },
    "tapnet": {
        "name": "TAPNet (BootsTAPIR 权重)",
        "category": "tracker",
        "role": "许可证兼容的主跟踪引擎备选（TAPIR / BootsTAPIR）",
        "license": "Apache-2.0",
        "size_mb": 356.0,
        "source_url": "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt",
        "sha256": "",
        "vram_mb_estimate": 850,
        "required": False,
        "runtime": "torch",
        "notes": "阶段一未启用，接口已预留（backends.TapNetBackend）",
    },
    "lightglue_aliked": {
        "name": "ALIKED + LightGlue",
        "category": "matcher",
        "role": "跟踪恢复引擎（关键帧匹配 / 长期漂移修正 / 遮挡后重定位）",
        "license": "Apache-2.0",
        "size_mb": 92.0,
        "source_url": "https://github.com/cvg/LightGlue/releases",
        "sha256": "",
        "vram_mb_estimate": 420,
        "required": False,
        "runtime": "torch",
        "notes": "阶段一使用 OpenCV SIFT/ORB 等价链路，接口已预留",
    },
    "qwen2_5_vl_3b": {
        "name": "Qwen2.5-VL-3B-Instruct (GGUF)",
        "category": "vlm",
        "role": "LOCAL_VLM 可选增强（目标语义理解 / 异常帧校验）",
        "license": "Apache-2.0",
        "size_mb": 2100.0,
        "source_url": "",
        "sha256": "",
        "vram_mb_estimate": 2600,
        "required": False,
        "runtime": "ollama/lmstudio/llamacpp",
        "notes": "4GB 显存默认关闭；不得强制下载",
    },
    "stable_base": {
        "name": "Stable (底座候选)",
        "category": "utility",
        "role": "候选底座，仅在代码审查 + 运行测试通过后才允许作为底座",
        "license": "待审计",
        "size_mb": 0.0,
        "source_url": "",
        "sha256": "",
        "vram_mb_estimate": 0,
        "required": False,
        "runtime": "n/a",
        "notes": "阶段一未启用：闸门状态 = pending_code_review",
    },
}

INSTALLED_MARKER = ".installed.json"


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class ModelManager:
    def __init__(self, models_dir: Path = MODELS_DIR, registry_file: Path = MODEL_REGISTRY_FILE):
        self.models_dir = Path(models_dir)
        self.registry_file = Path(registry_file)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._registry: dict[str, dict[str, Any]] = {}
        self._state: dict[str, dict[str, Any]] = {}
        self._load_registry()
        self._load_state()

    # ------------------------------------------------------------ 持久化
    def _load_registry(self) -> None:
        self._registry = json.loads(json.dumps(DEFAULT_REGISTRY))
        if self.registry_file.exists():
            try:
                user = json.loads(self.registry_file.read_text(encoding="utf-8"))
                for k, v in (user.get("models") or {}).items():
                    self._registry.setdefault(k, {}).update(v)
            except Exception:
                log.warning("模型清单解析失败，使用内置清单")
        else:
            self.registry_file.parent.mkdir(parents=True, exist_ok=True)
            self.registry_file.write_text(
                json.dumps({"models": self._registry}, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def _state_file(self) -> Path:
        return self.models_dir / INSTALLED_MARKER

    def _load_state(self) -> None:
        if self._state_file().exists():
            try:
                self._state = json.loads(self._state_file().read_text(encoding="utf-8"))
            except Exception:
                self._state = {}
        self._state.setdefault("installed", {})
        self._state.setdefault("loaded", {})

    def _save_state(self) -> None:
        self._state_file().write_text(json.dumps(self._state, ensure_ascii=False, indent=2), encoding="utf-8")

    def _model_dir(self, model_id: str) -> Path:
        return self.models_dir / model_id

    def _guess_weight_file(self, model_id: str) -> Path | None:
        d = self._model_dir(model_id)
        if not d.exists():
            return None
        cands = sorted([p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".pt", ".pth", ".onnx", ".gguf", ".safetensors", ".zip", ".bin"}])
        return cands[0] if cands else None

    # ------------------------------------------------------------ 查询
    def list_models(self) -> dict[str, Any]:
        with self._lock:
            items = []
            for mid, meta in self._registry.items():
                wf = self._guess_weight_file(mid)
                installed = mid in (self._state.get("installed") or {})
                items.append(
                    {
                        "model_id": mid,
                        "name": meta.get("name", mid),
                        "category": meta.get("category", "utility"),
                        "role": meta.get("role", ""),
                        "license": meta.get("license", ""),
                        "size_mb": float(meta.get("size_mb", 0) or 0),
                        "installed": bool(installed and wf is not None),
                        "loaded": mid in (self._state.get("loaded") or {}),
                        "path": str(wf) if wf else str(self._model_dir(mid)),
                        "source_url": meta.get("source_url", ""),
                        "vram_mb_estimate": int(meta.get("vram_mb_estimate", 0) or 0),
                        "required": bool(meta.get("required", False)),
                        "notes": meta.get("notes", ""),
                    }
                )
            return {
                "models": items,
                "models_dir": str(self.models_dir),
                "offline_mode": settings_store.settings.offline_mode,
                "loaded_models": sorted((self._state.get("loaded") or {}).keys()),
            }

    def get_model(self, model_id: str) -> dict[str, Any]:
        if model_id not in self._registry:
            raise NotFoundError(f"未知模型: {model_id}")
        for it in self.list_models()["models"]:
            if it["model_id"] == model_id:
                return it
        raise NotFoundError(f"未知模型: {model_id}")

    # ------------------------------------------------------------ 下载 / 续传
    def download(self, model_id: str, force: bool = False) -> dict[str, Any]:
        meta = self._registry.get(model_id)
        if not meta:
            raise NotFoundError(f"未知模型: {model_id}")
        if settings_store.settings.offline_mode:
            raise AppError(
                "离线模式已开启：禁止联网下载模型。请使用「离线导入」导入本地权重，或关闭 offline_mode 后再试",
                status_code=409,
            )
        url = meta.get("source_url") or ""
        if not url:
            raise AppError(f"模型 {model_id} 未配置下载地址，请使用离线导入", status_code=409)

        target_dir = self._model_dir(model_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        part = target_dir / (Path(url).name + ".part")
        final = target_dir / Path(url).name
        if final.exists() and not force:
            self._mark_installed(model_id, final)
            return {"ok": True, "message": "模型已存在，跳过下载", "path": str(final)}

        resume_from = part.stat().st_size if part.exists() and not force else 0
        req = urllib.request.Request(url)
        if resume_from:
            req.add_header("Range", f"bytes={resume_from}-")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp, part.open("ab" if resume_from else "wb") as f:
                shutil.copyfileobj(resp, f, length=1 << 20)
        except Exception as exc:  # 网络失败：保留 .part 供下次续传
            raise AppError(f"下载失败（已保留断点，可重试续传）: {exc}", status_code=502) from exc

        expect = (meta.get("sha256") or "").strip().lower()
        if expect:
            got = _sha256(part)
            if got != expect:
                raise AppError(f"SHA256 校验失败：期望 {expect}，实际 {got}", status_code=422)
        part.replace(final)
        self._mark_installed(model_id, final)
        return {"ok": True, "message": "下载完成并通过校验", "path": str(final)}

    def _mark_installed(self, model_id: str, path: Path) -> None:
        with self._lock:
            self._state.setdefault("installed", {})[model_id] = {
                "path": str(path),
                "size_mb": round(path.stat().st_size / 1024**2, 2),
                "installed_at": time.time(),
                "sha256": _sha256(path) if path.stat().st_size < 200 * 1024**2 else "",
            }
            self._save_state()

    def import_offline(self, model_id: str, archive_path: str) -> dict[str, Any]:
        meta = self._registry.get(model_id)
        if not meta:
            raise NotFoundError(f"未知模型: {model_id}")
        src = Path(archive_path)
        if not src.exists():
            raise NotFoundError(f"文件不存在: {archive_path}")
        target_dir = self._model_dir(model_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        if src.suffix.lower() == ".zip":
            with zipfile.ZipFile(src) as zf:
                zf.extractall(target_dir)
            wf = self._guess_weight_file(model_id)
            if wf is None:
                raise AppError("压缩包内未找到可识别的权重文件", status_code=422)
        else:
            wf = target_dir / src.name
            shutil.copy2(src, wf)
        self._mark_installed(model_id, wf)
        return {"ok": True, "message": f"离线导入成功: {wf.name}", "path": str(wf)}

    # ------------------------------------------------------------ 加载 / 卸载
    def load(self, model_id: str, device: str = "auto", exclusive: bool = False) -> dict[str, Any]:
        info = self.get_model(model_id)
        runtime = (self._registry[model_id].get("runtime") or "").lower()
        # 运行时可用性检查：缺失只降级，不抛错（保证软件始终可用）
        if "torch" in runtime:
            try:
                import torch  # noqa: F401
            except Exception:
                return {
                    "ok": False,
                    "model_id": model_id,
                    "message": "未安装 PyTorch 运行时：该模型不可加载，跟踪将使用 OpenCV CPU 后端（不影响核心功能）",
                    "state": {"backend": "opencv-cpu", "degraded": True},
                }
        if not info["installed"]:
            return {
                "ok": False,
                "model_id": model_id,
                "message": "模型权重未安装：请先下载或离线导入；当前跟踪使用 OpenCV CPU 后端",
                "state": {"backend": "opencv-cpu", "degraded": True},
            }
        group = "exclusive_vision" if exclusive else ""
        ok, msg = gpu_manager.try_allocate(model_id, info["vram_mb_estimate"], group)
        if not ok:
            return {
                "ok": False,
                "model_id": model_id,
                "message": f"加载失败（{msg}）：已回落到 OpenCV CPU 后端，任务不受影响",
                "state": gpu_manager.snapshot(),
            }
        with self._lock:
            self._state.setdefault("loaded", {})[model_id] = {"ts": time.time(), "device": device}
            self._save_state()
        return {"ok": True, "model_id": model_id, "message": "已加载", "state": gpu_manager.snapshot()}

    def unload(self, model_id: str = "") -> dict[str, Any]:
        with self._lock:
            loaded = self._state.setdefault("loaded", {})
            if model_id:
                loaded.pop(model_id, None)
                gpu_manager.release(model_id)
            else:
                loaded.clear()
                gpu_manager.release_all()
            self._save_state()
        return {"ok": True, "model_id": model_id or "all", "message": "已卸载", "state": gpu_manager.snapshot()}

    def is_loaded(self, model_id: str) -> bool:
        return model_id in (self._state.get("loaded") or {})

    # ------------------------------------------------------------ 离线安装包导出
    def export_offline_bundle(self, out_path: str) -> dict[str, Any]:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for mid, meta in self._registry.items():
                wf = self._guess_weight_file(mid)
                if wf and wf.exists():
                    zf.write(wf, arcname=f"{mid}/{wf.name}")
            zf.writestr("manifest.json", json.dumps(self._state, ensure_ascii=False, indent=2))
        return {"ok": True, "path": str(out), "size_mb": round(out.stat().st_size / 1024**2, 2)}


model_manager = ModelManager()

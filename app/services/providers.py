"""可选大模型服务适配器（LOCAL_VLM / CLOUD_VLM）。

设计红线（需求 §5）：
- 只是「可选增强」，任何失败都必须静默回落到 LOCAL_ONLY，主任务照常完成；
- 只负责语义理解 / 异常帧校验 / 候选搜索区域建议，返回坐标必须经本地 CV 验证；
- 云端默认不授权不得上传任何画面；
- 不引入第三方 HTTP 依赖，统一使用标准库 urllib（离线环境下也不会因缺包崩溃）。
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from app.core.config import ProviderConfig, Settings
from app.core.runtime import ProviderError, module_logger

log = module_logger("providers")

LOCAL_KINDS = {"ollama", "lmstudio", "llamacpp", "custom"}
CLOUD_KINDS = {"openai_compatible", "qwen", "gemini", "mimo", "custom"}

# 各服务默认端口提示，仅用于给前端的接入说明
KIND_HINTS = {
    "ollama": "Ollama 默认 http://127.0.0.1:11434，模型示例 qwen2.5vl:3b / llava:7b",
    "lmstudio": "LM Studio 默认 http://127.0.0.1:1234/v1（OpenAI 兼容）",
    "llamacpp": "llama.cpp server 默认 http://127.0.0.1:8080/v1（需 --mmproj 加载视觉投影）",
    "openai_compatible": "任何 OpenAI 兼容网关，Base URL 以 /v1 结尾",
    "qwen": "DashScope 兼容模式 https://dashscope.aliyuncs.com/compatible-mode/v1",
    "gemini": "Gemini OpenAI 兼容端点 https://generativelanguage.googleapis.com/v1beta/openai",
    "mimo": "小米 MiMo OpenAI 兼容端点（以服务商文档为准）",
}


@dataclass
class ProbeResult:
    ok: bool
    provider: str
    kind: str
    base_url: str
    model: str = ""
    latency_ms: float | None = None
    models: list[str] = field(default_factory=list)
    message: str = ""
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "provider": self.provider,
            "kind": self.kind,
            "base_url": self.base_url,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "models": self.models[:40],
            "message": self.message,
            "detail": self.detail,
        }


class ProviderAdapter:
    """统一适配器：本地与云端共用一套探测 / 调用逻辑。"""

    def __init__(self, cfg: ProviderConfig, role: str):
        self.cfg = cfg
        self.role = role  # local | cloud

    # ------------------------------------------------------------------ 工具
    def _url(self, path: str) -> str:
        base = (self.cfg.base_url or "").rstrip("/")
        if not base:
            raise ProviderError(f"{self.role} 大模型未配置 Base URL")
        return base + path

    def _request(self, url: str, data: dict | None = None, method: str | None = None) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        body = json.dumps(data).encode("utf-8") if data is not None else None
        req = urllib.request.Request(url, data=body, headers=headers, method=method or ("POST" if body else "GET"))
        with urllib.request.urlopen(req, timeout=max(1.0, float(self.cfg.timeout_s))) as resp:
            raw = resp.read().decode("utf-8", "replace")
        return json.loads(raw) if raw.strip() else {}

    def list_models(self) -> list[str]:
        """兼容 Ollama(/api/tags) 与 OpenAI(/v1/models) 两种列表接口。"""
        names: list[str] = []
        errors: list[str] = []
        for path in ("/api/tags", "/v1/models", "/models"):
            try:
                data = self._request(self._url(path))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{path}: {exc}")
                continue
            if isinstance(data, dict) and "models" in data:
                for m in data["models"]:
                    if isinstance(m, dict):
                        name = m.get("name") or m.get("id") or m.get("model")
                        if name:
                            names.append(str(name))
            if isinstance(data, dict) and "data" in data:
                for m in data["data"]:
                    if isinstance(m, dict) and m.get("id"):
                        names.append(str(m["id"]))
            if names:
                break
        if not names and errors:
            raise ProviderError("; ".join(errors)[:300])
        return sorted(set(names))

    # ------------------------------------------------------------------ 探测
    def probe(self) -> ProbeResult:
        started = time.time()
        try:
            models = self.list_models()
        except Exception as exc:  # noqa: BLE001
            return ProbeResult(
                ok=False, provider=self.role, kind=self.cfg.kind, base_url=self.cfg.base_url,
                model=self.cfg.model, message=f"连接失败: {exc}", detail={"hint": KIND_HINTS.get(self.cfg.kind, "")},
            )
        latency = round((time.time() - started) * 1000, 1)
        model_ok = (not self.cfg.model) or any(self.cfg.model.split(":")[0] in m for m in models)
        return ProbeResult(
            ok=True, provider=self.role, kind=self.cfg.kind, base_url=self.cfg.base_url,
            model=self.cfg.model, latency_ms=latency, models=models,
            message=("连接成功，模型可用" if model_ok else f"连接成功，但未在列表中找到模型 {self.cfg.model}（仍可能可用）"),
            detail={"hint": KIND_HINTS.get(self.cfg.kind, ""), "model_found": model_ok},
        )

    # ------------------------------------------------------------------ 调用
    def chat_text(self, prompt: str, system: str | None = None) -> str:
        """纯文本问答（不传画面），用于无隐私风险的语义辅助。"""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        data = {
            "model": self.cfg.model,
            "messages": msgs,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        try:
            resp = self._request(self._url("/v1/chat/completions"), data)
        except Exception:
            # Ollama 原生接口
            resp = self._request(self._url("/api/chat"), {**data, "stream": False})
        if isinstance(resp, dict):
            if "choices" in resp and resp["choices"]:
                return str(resp["choices"][0].get("message", {}).get("content", ""))
            if "message" in resp:
                return str(resp["message"].get("content", ""))
        return ""

    def chat_vision(self, image_b64: str, prompt: str) -> str:
        """带画面的问答；仅当 allow_frame_upload=True 时才允许被上层调用。"""
        if self.role == "cloud" and not self.cfg.allow_frame_upload:
            raise ProviderError("云端大模型未授权上传画面，已拒绝（请先在高级设置中显式开启）")
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
        ]
        data = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        resp = self._request(self._url("/v1/chat/completions"), data)
        if isinstance(resp, dict) and resp.get("choices"):
            return str(resp["choices"][0].get("message", {}).get("content", ""))
        return ""


class OptionalEnhancer:
    """可选增强门面：任何异常都回落 LOCAL_ONLY，不影响主链路。"""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.last_error: str | None = None
        self.fallback_count = 0

    # ------------------------------------------------------------------ 状态
    def active_mode(self) -> str:
        mode = self.settings.service_mode
        if mode == "LOCAL_ONLY":
            return "LOCAL_ONLY"
        cfg = self._cfg_for(mode)
        if cfg is None or not cfg.enabled or not cfg.base_url or not cfg.model:
            return "LOCAL_ONLY"
        return mode

    def _cfg_for(self, mode: str) -> ProviderConfig | None:
        if mode == "LOCAL_VLM":
            return self.settings.local_vlm
        if mode == "CLOUD_VLM":
            return self.settings.cloud_vlm
        return None

    def adapter(self, mode: str | None = None) -> ProviderAdapter | None:
        mode = mode or self.active_mode()
        cfg = self._cfg_for(mode)
        if cfg is None or not cfg.enabled:
            return None
        return ProviderAdapter(cfg, "local" if mode == "LOCAL_VLM" else "cloud")

    def status(self) -> dict:
        mode = self.settings.service_mode
        active = self.active_mode()
        return {
            "service_mode": mode,
            "active_mode": active,
            "degraded": mode != active,
            "reason": (
                "纯本地模式，不调用任何大模型"
                if mode == "LOCAL_ONLY"
                else "大模型未启用/未配置/不可用，已自动回落到纯本地模式"
            ),
            "local_vlm": {
                "enabled": self.settings.local_vlm.enabled,
                "kind": self.settings.local_vlm.kind,
                "base_url": self.settings.local_vlm.base_url,
                "model": self.settings.local_vlm.model,
                "hint": KIND_HINTS.get(self.settings.local_vlm.kind, ""),
            },
            "cloud_vlm": {
                "enabled": self.settings.cloud_vlm.enabled,
                "kind": self.settings.cloud_vlm.kind,
                "base_url": self.settings.cloud_vlm.base_url,
                "model": self.settings.cloud_vlm.model,
                "allow_frame_upload": self.settings.cloud_vlm.allow_frame_upload,
                "has_api_key": bool(self.settings.cloud_vlm.api_key),
                "hint": KIND_HINTS.get(self.settings.cloud_vlm.kind, ""),
            },
            "last_error": self.last_error,
            "fallback_count": self.fallback_count,
        }

    # ------------------------------------------------------------------ 增强入口
    def suggest_region(self, frame_jpeg_b64: str | None, prompt: str) -> dict:
        """返回语义建议；失败即回落，调用方拿不到增强结果也必须能继续。"""
        active = self.active_mode()
        if active == "LOCAL_ONLY":
            return {"used": False, "mode": "LOCAL_ONLY", "text": "", "reason": "纯本地模式，未调用大模型"}
        ad = self.adapter(active)
        if ad is None:
            return {"used": False, "mode": "LOCAL_ONLY", "text": "", "reason": "大模型未启用"}
        try:
            text = ad.chat_vision(frame_jpeg_b64, prompt) if frame_jpeg_b64 else ad.chat_text(prompt)
            return {"used": True, "mode": active, "text": text, "reason": ""}
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.fallback_count += 1
            log.warning("大模型增强失败，回落纯本地: %s", self.last_error)
            return {"used": False, "mode": "LOCAL_ONLY", "text": "", "reason": self.last_error}


def test_provider(cfg: ProviderConfig, role: str) -> dict:
    return ProviderAdapter(cfg, role).probe().as_dict()


def provider_catalog() -> dict:
    return {
        "local_kinds": sorted(LOCAL_KINDS),
        "cloud_kinds": sorted(CLOUD_KINDS),
        "hints": KIND_HINTS,
        "modes": {
            "LOCAL_ONLY": "默认；不调用任何第三方大模型，不上传任何视频或截图",
            "LOCAL_VLM": "可选；接入 LM Studio / Ollama / llama.cpp Server / 自定义本地视觉模型",
            "CLOUD_VLM": "可选；仅做语义理解与异常帧校验，坐标必须经本地 CV 验证，失败自动回落",
        },
    }

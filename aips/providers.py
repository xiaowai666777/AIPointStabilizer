"""三模式 provider 配置与连接测试。

三种服务模式（严格递进，永远向后兼容纯本地）：

- ``LOCAL_ONLY`` 纯本地：不调用任何大模型，不出网、不上传任何数据；
- ``LOCAL_VLM``  本地视觉模型：Ollama / LM Studio / llama.cpp server / 自定义，
  只走本机回环地址，画面不出机器；
- ``CLOUD_VLM``  云端视觉模型：OpenAI 兼容 / 千问 / Gemini / 小米 MiMo / 自定义，
  仅做语义理解与异常帧校验，返回坐标必须由本地 CV 复核，失败立即回落。

所有网络访问统一用标准库 urllib：离线环境下不会因为缺第三方包而崩。
出网前一律先问 OfflineGuard，守卫拒绝就抛 GuardError 由上层回落。
"""
from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from aips.config import CLOUD_KINDS, LOCAL_KINDS, ProviderConfig, Settings, settings_store
from aips.guard import GuardError, OfflineGuard, guard as default_guard, url_host_port

KIND_HINTS: dict[str, str] = {
    "ollama": "Ollama 默认 http://127.0.0.1:11434；模型示例 qwen2.5vl:3b / llava:7b（须已 ollama pull）",
    "lmstudio": "LM Studio 本地服务器默认 http://127.0.0.1:1234/v1（OpenAI 兼容）",
    "llamacpp": "llama.cpp server 默认 http://127.0.0.1:8080/v1，需加载 --mmproj 视觉投影才支持看图",
    "openai_compatible": "任意 OpenAI 兼容网关，Base URL 通常以 /v1 结尾",
    "qwen": "DashScope 兼容模式 https://dashscope.aliyuncs.com/compatible-mode/v1",
    "gemini": "Gemini OpenAI 兼容端点 https://generativelanguage.googleapis.com/v1beta/openai",
    "mimo": "小米 MiMo OpenAI 兼容端点（以服务商最新文档为准）",
    "custom": "自定义端点：只要能响应 /v1/models 或 /api/tags 即可",
}

ROLE_MODES = {"local": "LOCAL_VLM", "cloud": "CLOUD_VLM"}


@dataclass
class ProbeResult:
    ok: bool
    role: str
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
            "role": self.role,
            "kind": self.kind,
            "base_url": self.base_url,
            "model": self.model,
            "latency_ms": self.latency_ms,
            "models": self.models[:40],
            "model_count": len(self.models),
            "message": self.message,
            "detail": self.detail,
        }


class ProviderAdapter:
    """本地 / 云端共用的一套探测与调用实现。"""

    def __init__(self, cfg: ProviderConfig, role: str, guard: OfflineGuard | None = None):
        self.cfg = cfg
        self.role = role
        self.guard = guard or default_guard

    # ------------------------------------------------------------------ 底层
    def _url(self, path: str) -> str:
        base = (self.cfg.base_url or "").rstrip("/")
        if not base:
            raise ValueError(f"{self.role} provider 未配置 Base URL")
        return base + path

    def _request(self, url: str, data: dict | None = None, method: str | None = None) -> dict:
        # 出网前先过守卫：离线模式 + 非回环 直接拒绝
        self.guard.require_egress(self.cfg, what=f"{self.role} provider 请求")

        headers = {"Content-Type": "application/json"}
        if self.cfg.api_key:
            headers["Authorization"] = f"Bearer {self.cfg.api_key}"
        body = json.dumps(data).encode("utf-8") if data is not None else None
        req = urllib.request.Request(
            url, data=body, headers=headers, method=method or ("POST" if body else "GET")
        )
        try:
            with urllib.request.urlopen(req, timeout=max(1.0, float(self.cfg.timeout_s))) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")[:200]
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"HTTP {exc.code} {exc.reason} {detail}".strip()) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"网络不可达: {exc.reason}") from exc
        return json.loads(raw) if raw.strip() else {}

    def list_models(self) -> list[str]:
        """兼容 Ollama(/api/tags) 与 OpenAI(/v1/models) 两类列表接口。"""
        names: list[str] = []
        errors: list[str] = []
        for path in ("/api/tags", "/v1/models", "/models"):
            try:
                data = self._request(self._url(path))
            except GuardError:
                raise
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{path}: {exc}")
                continue
            if isinstance(data, dict):
                for item in data.get("models", []) or []:
                    if isinstance(item, dict):
                        name = item.get("name") or item.get("id") or item.get("model")
                        if name:
                            names.append(str(name))
                for item in data.get("data", []) or []:
                    if isinstance(item, dict) and item.get("id"):
                        names.append(str(item["id"]))
            if names:
                break
        if not names and errors:
            raise RuntimeError("; ".join(errors)[:300])
        return sorted(set(names))

    # ------------------------------------------------------------------ 探测
    def probe(self) -> ProbeResult:
        started = time.time()
        base = dict(role=self.role, kind=self.cfg.kind, base_url=self.cfg.base_url, model=self.cfg.model)

        # 1) 守卫硬裁决：不允许出网就不尝试，直接列出原因（避免界面卡 8 秒超时）
        try:
            self.guard.require_egress(self.cfg, what="provider 连接测试")
        except GuardError as exc:
            return ProbeResult(
                ok=False,
                **base,
                message=str(exc),
                detail={"hint": KIND_HINTS.get(self.cfg.kind, ""), "blocked": True, "reason_code": exc.reason_code},
            )

        # 2) 配置完整性
        if not self.cfg.base_url:
            return ProbeResult(
                ok=False,
                **base,
                message="未填写 Base URL",
                detail={"hint": KIND_HINTS.get(self.cfg.kind, ""), "planned": True},
            )

        host, port = url_host_port(self.cfg.base_url)
        try:
            models = self.list_models()
        except Exception as exc:  # noqa: BLE001
            return ProbeResult(
                ok=False,
                **base,
                message=f"连接失败：{exc}",
                detail={
                    "hint": KIND_HINTS.get(self.cfg.kind, ""),
                    "host": host,
                    "port": port,
                    "err": f"{type(exc).__name__}",
                },
            )

        latency = round((time.time() - started) * 1000, 1)
        wanted = (self.cfg.model or "").split(":")[0]
        model_found = (not self.cfg.model) or any(wanted in m for m in models)
        message = "连接成功，模型可用" if model_found else f"连接成功，但模型列表中没有 {self.cfg.model}（仍可能可用）"
        return ProbeResult(
            ok=True,
            **base,
            latency_ms=latency,
            models=models,
            message=message,
            detail={
                "hint": KIND_HINTS.get(self.cfg.kind, ""),
                "host": host,
                "port": port,
                "model_found": model_found,
                "requires_local_cv_verify": self.role == "cloud",
            },
        )

    # ------------------------------------------------------------------ 调用
    def chat_text(self, prompt: str, system: str | None = None) -> str:
        msgs: list[dict[str, Any]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt})
        payload = {
            "model": self.cfg.model,
            "messages": msgs,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        try:
            resp = self._request(self._url("/v1/chat/completions"), payload)
        except GuardError:
            raise
        except Exception:
            resp = self._request(self._url("/api/chat"), {**payload, "stream": False})
        return _extract_chat_text(resp)

    def chat_vision(self, image_bytes: bytes, prompt: str) -> str:
        """带画面问答。云端必须先通过 require_frame_upload 硬校验。"""
        self.guard.require_frame_upload(self.cfg)
        b64 = base64.b64encode(image_bytes).decode("ascii")
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "stream": False,
        }
        try:
            resp = self._request(self._url("/v1/chat/completions"), payload)
        except GuardError:
            raise
        except Exception:
            # Ollama 原生多模态接口
            resp = self._request(
                self._url("/api/chat"),
                {"model": self.cfg.model, "messages": [{"role": "user", "content": prompt, "images": [b64]}], "stream": False},
            )
        return _extract_chat_text(resp)


def _extract_chat_text(resp: dict) -> str:
    if not isinstance(resp, dict):
        return ""
    if resp.get("choices"):
        return str(resp["choices"][0].get("message", {}).get("content", ""))
    if isinstance(resp.get("message"), dict):
        return str(resp["message"].get("content", ""))
    return ""


# ----------------------------------------------------------------------------
# 可选增强门面
# ----------------------------------------------------------------------------
class OptionalEnhancer:
    """可选增强门面：任何失败都回流到 LOCAL_ONLY，主链路照常完成。"""

    def __init__(self, settings: Settings | None = None, guard: OfflineGuard | None = None):
        self.settings = settings or settings_store.settings
        self.guard = guard or default_guard
        self.last_error: str | None = None
        self.fallback_count = 0

    def active_mode(self) -> str:
        st = settings_store.settings
        return self.guard.evaluate(st.service_mode).effective_mode

    def adapter(self, mode: str | None = None) -> ProviderAdapter | None:
        mode = mode or self.active_mode()
        st = settings_store.settings
        if mode == "LOCAL_VLM":
            return ProviderAdapter(st.local_vlm, "local", self.guard)
        if mode == "CLOUD_VLM":
            return ProviderAdapter(st.cloud_vlm, "cloud", self.guard)
        return None

    def status(self) -> dict[str, Any]:
        st = settings_store.settings
        decision = self.guard.evaluate(st.service_mode)
        return {
            "service_mode": st.service_mode,
            "effective_mode": decision.effective_mode,
            "degraded": decision.degraded,
            "reasons": decision.reasons,
            "local_vlm": {
                "enabled": st.local_vlm.enabled,
                "kind": st.local_vlm.kind,
                "base_url": st.local_vlm.base_url,
                "model": st.local_vlm.model,
            },
            "cloud_vlm": {
                "enabled": st.cloud_vlm.enabled,
                "kind": st.cloud_vlm.kind,
                "base_url": st.cloud_vlm.base_url,
                "model": st.cloud_vlm.model,
                "has_api_key": bool(st.cloud_vlm.api_key),
                "allow_frame_upload": st.cloud_vlm.allow_frame_upload,
            },
            "last_error": self.last_error,
            "fallback_count": self.fallback_count,
        }

    def suggest(self, prompt: str, image_bytes: bytes | None = None) -> dict[str, Any]:
        """语义建议入口；失败即回落，调用方拿不到结果也必须继续。"""
        mode = self.active_mode()
        if mode == "LOCAL_ONLY":
            return {"used": False, "mode": "LOCAL_ONLY", "text": "", "reason": "纯本地模式，未调用任何大模型"}
        adapter = self.adapter(mode)
        if adapter is None:
            return {"used": False, "mode": "LOCAL_ONLY", "text": "", "reason": "provider 未启用"}
        try:
            text = adapter.chat_vision(image_bytes, prompt) if image_bytes else adapter.chat_text(prompt)
            return {"used": True, "mode": mode, "text": text, "reason": ""}
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.fallback_count += 1
            return {"used": False, "mode": "LOCAL_ONLY", "text": "", "reason": self.last_error}


# ----------------------------------------------------------------------------
# 对外函数
# ----------------------------------------------------------------------------
def test_provider(role: str, cfg: ProviderConfig | None = None) -> dict[str, Any]:
    """连接测试。role=local|cloud；不传 cfg 时用当前设置里的配置。"""
    st = settings_store.settings
    config = cfg or st.provider(role)
    return ProviderAdapter(config, role).probe().as_dict()


def provider_catalog() -> dict[str, Any]:
    return {
        "local_kinds": list(LOCAL_KINDS),
        "cloud_kinds": list(CLOUD_KINDS),
        "hints": KIND_HINTS,
        "roles": {
            "local": {
                "mode": "LOCAL_VLM",
                "label": "本地视觉模型",
                "privacy": "画面不出本机，仅走回环地址",
            },
            "cloud": {
                "mode": "CLOUD_VLM",
                "label": "云端视觉模型",
                "privacy": "默认不允许上传画面，需显式授权；离线模式下被硬阻断",
            },
        },
        "modes": {
            "LOCAL_ONLY": "默认。不调用任何大模型，不上传任何视频或截图，功能完整可用",
            "LOCAL_VLM": "接入本机 Ollama / LM Studio / llama.cpp，做语义理解与候选区域建议",
            "CLOUD_VLM": "接入云端 OpenAI 兼容服务，仅做语义理解与异常帧校验，坐标须本地 CV 复核",
        },
        "contract": [
            "任何 provider 失败都必须回落 LOCAL_ONLY，主流程不得中断",
            "大模型返回的坐标一律视为建议值，必须经本地 CV 验证后才可用",
            "离线模式下禁止任何非回环网络请求",
        ],
    }


def default_guard_instance() -> OfflineGuard:
    return default_guard

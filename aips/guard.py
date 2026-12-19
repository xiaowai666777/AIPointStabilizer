"""离线守卫（OfflineGuard）—— 本地优先硬约束层。

职责
----
1. 统一裁决「本次请求到底能跑在哪个模式」：
   LOCAL_ONLY / LOCAL_VLM / CLOUD_VLM，并给出被降级的原因；
2. 硬性拦截外传：离线模式下任何非回环出网、云端未授权上传画面，一律拒绝；
3. 环境体检：网络可达性、显存余量、provider 配置完整性；
4. 所有判断结果可序列化，供 API / UI / 测试直接消费。

明确边界
--------
守卫只做「准入判断」，不做业务调用。业务侧（providers / 后续跟踪引擎）必须先问守卫，
拿不到许可就按 LOCAL_ONLY 继续跑主链路，绝不因为增强能力缺失而中断处理。
"""
from __future__ import annotations

import socket
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from aips.config import GuardPolicy, ProviderConfig, Settings, settings_store

# ----------------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------------
MODE_LOCAL_ONLY = "LOCAL_ONLY"
MODE_LOCAL_VLM = "LOCAL_VLM"
MODE_CLOUD_VLM = "CLOUD_VLM"


class GuardError(RuntimeError):
    """硬拒绝：该请求在本地优先约束下不允许执行。"""

    def __init__(self, message: str, reason_code: str = "guard_rejected"):
        super().__init__(message)
        self.reason_code = reason_code


@dataclass
class GuardCheck:
    """单项体检结果。"""

    name: str
    ok: bool
    detail: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "data": self.data}


@dataclass
class GuardDecision:
    """一次裁决的完整结论。"""

    requested_mode: str
    effective_mode: str
    degraded: bool
    reasons: list[str] = field(default_factory=list)
    checks: list[GuardCheck] = field(default_factory=list)
    decided_at: float = field(default_factory=time.time)

    @property
    def allowed(self) -> bool:
        return self.effective_mode == self.requested_mode

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested_mode": self.requested_mode,
            "effective_mode": self.effective_mode,
            "degraded": self.degraded,
            "allowed": self.allowed,
            "reasons": list(self.reasons),
            "checks": [c.as_dict() for c in self.checks],
            "decided_at": self.decided_at,
        }


# ----------------------------------------------------------------------------
# 环境探测（带 TTL 缓存，避免 UI 连点把本机打满）
# ----------------------------------------------------------------------------
class _TTLCache:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, tuple[float, Any]] = {}

    def get(self, key: str, ttl: float) -> Any | None:
        if ttl <= 0:
            return None
        with self._lock:
            item = self._data.get(key)
            if not item:
                return None
            ts, value = item
            if time.time() - ts > ttl:
                self._data.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = (time.time(), value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_cache = _TTLCache()


def tcp_probe(host: str, port: int, timeout: float = 2.5) -> tuple[bool, str, float]:
    """TCP 连通性探测。返回 (是否可达, 说明, 耗时秒)。"""
    started = time.time()
    if not host:
        return False, "主机为空", 0.0
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True, "可达", round(time.time() - started, 3)
    except Exception as exc:  # noqa: BLE001 - 探测失败原因全部如实上报
        return False, f"{type(exc).__name__}: {exc}", round(time.time() - started, 3)


def url_host_port(url: str) -> tuple[str, int]:
    """从 base_url 解析 host / port，缺省端口按 http/https 推断。"""
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url or "")
    except Exception:
        return "", 0
    host = parsed.hostname or ""
    if parsed.port:
        port = int(parsed.port)
    elif parsed.scheme == "https":
        port = 443
    else:
        port = 80
    return host, port


def probe_vram() -> dict[str, Any]:
    """通过 nvidia-smi 读取显存。无 GPU / 无命令时如实返回未知。"""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError:
        return {"available": False, "reason": "未找到 nvidia-smi", "gpus": []}
    except Exception as exc:  # noqa: BLE001
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}", "gpus": []}

    if proc.returncode != 0:
        return {
            "available": False,
            "reason": (proc.stderr or proc.stdout or "nvidia-smi 执行失败").strip()[:200],
            "gpus": [],
        }

    gpus: list[dict[str, Any]] = []
    for line in (proc.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            total = int(float(parts[1]))
            free = int(float(parts[2]))
        except ValueError:
            continue
        gpus.append({"name": parts[0], "total_mb": total, "free_mb": free})

    if not gpus:
        return {"available": False, "reason": "nvidia-smi 无可解析输出", "gpus": []}

    return {
        "available": True,
        "reason": "",
        "gpus": gpus,
        "max_free_mb": max(g["free_mb"] for g in gpus),
        "max_total_mb": max(g["total_mb"] for g in gpus),
    }


# ----------------------------------------------------------------------------
# 守卫主体
# ----------------------------------------------------------------------------
class OfflineGuard:
    """本地优先准入裁决器。

    用法::

        guard = OfflineGuard()
        decision = guard.evaluate("CLOUD_VLM")
        mode = decision.effective_mode          # 实际可用模式
        if mode == "CLOUD_VLM":
            ...                                  # 只有这里才允许出网
    """

    def __init__(
        self,
        settings: Settings | None = None,
        policy: GuardPolicy | None = None,
        vram_probe: Callable[[], dict[str, Any]] | None = None,
    ):
        st = settings or settings_store.settings  # 兼容旧调用签名，仅用于存在性校验
        _ = st
        self._policy_override = policy
        self._vram_probe = vram_probe or probe_vram

    @property
    def policy(self) -> GuardPolicy:
        if self._policy_override is not None:
            return self._policy_override
        return settings_store.settings.guard

    # ---------------------------------------------------------------- 单项检查
    def check_offline_policy(self, cfg: ProviderConfig | None = None) -> GuardCheck:
        """离线模式下，非回环出网一律禁止。"""
        if not self.policy.offline_mode:
            return GuardCheck("offline_policy", True, "离线模式未开启，允许外网访问")
        if cfg is not None and cfg.is_loopback():
            return GuardCheck(
                "offline_policy",
                True,
                "离线模式开启，但目标是本机回环地址，不构成外传",
                {"host": cfg.host},
            )
        return GuardCheck(
            "offline_policy",
            False,
            "离线模式已开启，禁止任何非回环网络请求",
            {"host": cfg.host if cfg else ""},
        )

    def check_provider_ready(self, role: str, cfg: ProviderConfig) -> GuardCheck:
        """配置完整性：enabled + base_url + model（云端额外要求 api_key）。"""
        missing: list[str] = []
        if not cfg.enabled:
            missing.append("未启用")
        if not cfg.base_url:
            missing.append("缺 Base URL")
        if not cfg.model:
            missing.append("缺模型名")
        if role == "cloud" and self.policy.require_api_key and not cfg.api_key:
            missing.append("缺 API Key")
        ok = not missing
        return GuardCheck(
            f"{role}_provider_ready",
            ok,
            "配置完整" if ok else "配置不完整：" + "、".join(missing),
            {"missing": missing, "kind": cfg.kind, "base_url": cfg.base_url, "model": cfg.model},
        )

    def check_network(self, cfg: ProviderConfig) -> GuardCheck:
        """目标服务连通性（回环目标在离线模式下也照常探测，用于本地模型是否在跑）。"""
        host, port = url_host_port(cfg.base_url)
        key = f"net:{host}:{port}"
        cached = _cache.get(key, self.policy.net_probe_ttl_s)
        if cached is None:
            cached = tcp_probe(host, port, self.policy.net_probe_timeout_s)
            _cache.set(key, cached)
        ok, detail, cost = cached
        return GuardCheck(
            "network",
            ok,
            f"{host}:{port} {'可达' if ok else '不可达'}（{detail}）",
            {"host": host, "port": port, "latency_s": cost},
        )

    def check_vram(self) -> GuardCheck:
        """显存余量：不足则本地视觉模型不可用（推理仍需与主跟踪链路分享显存）。"""
        if not self.policy.probe_vram:
            return GuardCheck("vram", False, "显存探测已关闭，按不足处理", {"skipped": True})
        key = "vram"
        cached = _cache.get(key, 5.0)
        if cached is None:
            cached = self._vram_probe()
            _cache.set(key, cached)
        info: dict[str, Any] = cached or {}
        if not info.get("available"):
            return GuardCheck("vram", False, f"显存未知：{info.get('reason', '无 GPU')}", info)
        free = int(info.get("max_free_mb", 0))
        need = int(self.policy.min_free_vram_mb)
        ok = free >= need
        return GuardCheck(
            "vram",
            ok,
            f"空闲显存 {free}MB / 需要 {need}MB" + ("（充足）" if ok else "（不足）"),
            info,
        )

    def check_frame_upload(self, cfg: ProviderConfig) -> GuardCheck:
        """云端画面外传授权。未授权不是「降级」，而是硬拒绝。"""
        ok = bool(cfg.allow_frame_upload)
        return GuardCheck(
            "frame_upload_auth",
            ok,
            "已显式授权上传画面帧" if ok else "未授权上传画面帧（云端仅可做纯文本辅助）",
        )

    # ---------------------------------------------------------------- 裁决
    def evaluate(self, requested_mode: str | None = None) -> GuardDecision:
        st = settings_store.settings
        requested = requested_mode or st.service_mode
        if requested not in (MODE_LOCAL_ONLY, MODE_LOCAL_VLM, MODE_CLOUD_VLM):
            requested = MODE_LOCAL_ONLY

        checks: list[GuardCheck] = []
        reasons: list[str] = []

        # 这一项只做信息展示：ok 恒为真，具体是否拦截由图下方的 offline_policy 检查承担
        checks.append(
            GuardCheck(
                "offline_mode",
                True,
                "离线模式已开启（禁止非回环出网）" if self.policy.offline_mode else "离线模式未开启（允许出网）",
                {"offline_mode": self.policy.offline_mode},
            )
        )

        if requested == MODE_LOCAL_ONLY:
            return GuardDecision(
                requested_mode=requested,
                effective_mode=MODE_LOCAL_ONLY,
                degraded=False,
                reasons=["纯本地模式：不调用任何大模型，不上传任何数据"],
                checks=checks,
            )

        # ---------------- 云端 ----------------
        if requested == MODE_CLOUD_VLM:
            cfg = st.cloud_vlm
            ready = self.check_provider_ready("cloud", cfg)
            checks.append(ready)
            if not ready.ok:
                reasons.append(ready.detail)

            policy_check = self.check_offline_policy(cfg)
            checks.append(policy_check)
            if not policy_check.ok:
                reasons.append("离线模式已开启：云端地址非本机回环，出网请求被硬阻断")

            if ready.ok and policy_check.ok:
                net = self.check_network(cfg)
                checks.append(net)
                if not net.ok:
                    reasons.append(f"云端服务不可达：{net.detail}")
            upload = self.check_frame_upload(cfg)
            checks.append(upload)

            allowed = all(c.ok for c in checks if c.name != "frame_upload_auth")
            effective = MODE_CLOUD_VLM if allowed else MODE_LOCAL_ONLY
            if not allowed and not reasons:
                reasons.append("云端前置条件不满足，已回落纯本地模式")
            return GuardDecision(
                requested_mode=requested,
                effective_mode=effective,
                degraded=effective != requested,
                reasons=reasons,
                checks=checks,
            )

        # ---------------- 本地视觉模型 ----------------
        cfg = st.local_vlm
        ready = self.check_provider_ready("local", cfg)
        checks.append(ready)
        if not ready.ok:
            reasons.append(ready.detail)

        net = (
            self.check_network(cfg)
            if ready.ok
            else GuardCheck("network", False, "已跳过：配置不完整，无需探测连通性")
        )
        checks.append(net)
        if ready.ok and not net.ok:
            reasons.append(f"本地模型服务未运行：{net.detail}")

        vram = self.check_vram()
        checks.append(vram)
        if not vram.ok:
            reasons.append(f"显存不足以承载本地视觉模型：{vram.detail}")

        allowed = ready.ok and net.ok and vram.ok
        effective = MODE_LOCAL_VLM if allowed else MODE_LOCAL_ONLY
        if not allowed and not reasons:
            reasons.append("本地视觉模型不可用，已回落纯本地模式")
        return GuardDecision(
            requested_mode=requested,
            effective_mode=effective,
            degraded=effective != requested,
            reasons=reasons,
            checks=checks,
        )

    # ---------------------------------------------------------------- 便捷入口
    def effective_mode(self, requested_mode: str | None = None) -> str:
        return self.evaluate(requested_mode).effective_mode

    def require_egress(self, cfg: ProviderConfig, what: str = "外部请求") -> None:
        """在真正出网前调用；不满足就抛 GuardError（调用方必须捕获并回落）。"""
        if not self.policy.offline_mode:
            return
        if cfg.is_loopback():
            return
        raise GuardError(
            f"离线模式已开启，已阻断{what}：目标 {cfg.base_url or '(空)'} 非本机回环地址",
            reason_code="offline_blocked",
        )

    def require_frame_upload(self, cfg: ProviderConfig) -> None:
        """云端上传画面前的硬校验：离线或未授权一律拒绝，绝不降级发送。"""
        if self.policy.offline_mode and not cfg.is_loopback():
            raise GuardError(
                "离线模式已开启，禁止上传画面帧到云端",
                reason_code="offline_blocked",
            )
        if not cfg.allow_frame_upload:
            raise GuardError(
                "云端未授权上传画面帧（请在设置中显式开启 allow_frame_upload）",
                reason_code="frame_upload_denied",
            )

    def status(self, mode: str | None = None) -> dict[str, Any]:
        """供 /api/v1/guard 与 UI 直接展示的体检面板。"""
        st = settings_store.settings
        decision = self.evaluate(mode)
        vram = self.check_vram()
        return {
            "policy": self.policy.model_dump(),
            "service_mode": st.service_mode,
            "effective_mode": decision.effective_mode,
            "degraded": decision.degraded,
            "reasons": decision.reasons,
            "checks": [c.as_dict() for c in decision.checks],
            "vram": vram.as_dict(),
            "local_first": True,
            "vendor_dir_readonly": True,
        }


def reset_probe_cache() -> None:
    """测试用：清空探测缓存。"""
    _cache.clear()


guard = OfflineGuard()

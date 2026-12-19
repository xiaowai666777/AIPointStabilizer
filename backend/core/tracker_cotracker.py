"""CoTracker3 Online 适配层。

用途
----
均衡/强力档的主跟踪器：点级（非框级）在线跟踪，对纹理弱、形变大的目标比
LK/模板匹配稳。本机为 4GB VRAM（RTX 3050 Laptop），因此有三条硬约束：

1. **``torch.inference_mode()`` + FP16**：不建图、不用 FP32，显存占用减半；
2. **滑窗**：只把 ``win`` 帧送进模型（默认 16），逐窗推进，不整段装载；
3. **失败即降级**：无 torch / 无权重 / 显存不足时 ``available()`` 为假，
   上层自动回落到 ``aips_region``（CPU），任务不中断。
"""
from __future__ import annotations

import threading
from typing import Any, Callable, Sequence

import numpy as np

from backend import config
from backend.core import hardware, model_manager

_LOCK = threading.RLock()
_PREDICTOR: Any = None
_DEVICE = "cpu"
_DTYPE: Any = None


def _torch() -> Any:
    try:
        import torch  # type: ignore

        return torch
    except Exception:  # noqa: BLE001
        return None


def dependencies() -> dict[str, Any]:
    torch = _torch()
    has_pkg = False
    pkg_err = None
    if torch is not None:
        try:
            import cotracker  # type: ignore  # noqa: F401

            has_pkg = True
        except Exception as exc:  # noqa: BLE001
            pkg_err = f"{type(exc).__name__}: {exc}"
    return {
        "torch": torch is not None,
        "torch_version": getattr(torch, "__version__", None) if torch else None,
        "cuda": bool(torch is not None and torch.cuda.is_available()),
        "cotracker_pkg": has_pkg,
        "cotracker_error": pkg_err,
    }


def available() -> dict[str, Any]:
    """综合判定：依赖 + 权重 + 显存三者都满足才可用。"""
    deps = dependencies()
    state = model_manager.describe(next(s for s in model_manager.SPECS if s.name == "cotracker3"))
    plan = hardware.plan_gpu(model_manager.VRAM_NEED_MB["cotracker3"])

    reasons: list[str] = []
    if not deps["torch"]:
        reasons.append("未安装 torch")
    if deps["torch"] and not deps["cotracker_pkg"]:
        reasons.append(f"未安装 cotracker 包（{deps['cotracker_error'] or '缺失'}）")
    if not state["present"]:
        reasons.append(f"权重缺失：{state['local_path']}")
    if plan.mode != "cuda":
        reasons.append("显存不足，按 CPU 回退：" + "；".join(plan.notes or ["未知"]))

    ok = not reasons
    return {
        "ok": ok,
        "reasons": reasons,
        "deps": deps,
        "weights": state["local_path"],
        "gpu": plan.as_dict(),
        "fp16": bool(ok and plan.fp16),
        "window": config.COTRACKER_WINDOW,
        "fallback": "aips_region",
    }


def load(*, force_cpu: bool = False) -> dict[str, Any]:
    """加载 Online Predictor（单例），失败时返回原因而不抛异常。"""
    global _PREDICTOR, _DEVICE, _DTYPE

    with _LOCK:
        if _PREDICTOR is not None:
            return {"ok": True, "cached": True, "device": _DEVICE}
        status = available()
        if not status["ok"]:
            return {"ok": False, "reason": "；".join(status["reasons"]), "status": status}

        torch = _torch()
        from cotracker.predictor import CoTrackerOnlinePredictor  # type: ignore

        weight = status["weights"]
        device = "cpu" if force_cpu else ("cuda" if status["gpu"]["mode"] == "cuda" else "cpu")
        try:
            pred = CoTrackerOnlinePredictor(checkpoint=weight, offline=False, window_len=config.COTRACKER_WINDOW)
            pred = pred.to(device)
            if device == "cuda" and status["fp16"]:
                try:
                    pred = pred.half()
                    _DTYPE = torch.float16
                except Exception:  # noqa: BLE001
                    _DTYPE = torch.float32
            else:
                _DTYPE = torch.float32
            pred.eval()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"加载失败：{type(exc).__name__}: {exc}"}

        _PREDICTOR, _DEVICE = pred, device
        return {"ok": True, "cached": False, "device": device, "fp16": _DTYPE is torch.float16}


def unload() -> dict[str, Any]:
    global _PREDICTOR, _DTYPE
    with _LOCK:
        _PREDICTOR = None
        _DTYPE = None
    model_manager.release("cotracker3")
    return {"ok": True}


def _to_tensor(frames: Sequence[np.ndarray], device: str, dtype: Any) -> Any:
    torch = _torch()
    arr = np.stack([f[..., :3] if f.ndim == 3 else np.repeat(f[..., None], 3, axis=2) for f in frames], axis=0)
    arr = arr.astype(np.float32) / 255.0
    t = torch.from_numpy(arr).permute(0, 3, 1, 2)[None].to(device)
    return t.to(dtype) if dtype is not None else t


def track(
    frame_provider: Callable[[int], np.ndarray],
    points: Sequence[tuple[float, float]],
    *,
    start_frame: int = 0,
    frames_total: int | None = None,
    window: int | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """滑窗在线跟踪若干点，返回每帧坐标与可见性。

    ``frame_provider(idx)`` 必须返回 BGR uint8 的**代理帧**（短边
    ``config.PROXY_SHORT_SIDE``），返回值坐标同样是代理分辨率，由调用方换算回原片。
    """
    state = load()
    if not state["ok"]:
        return {"ok": False, "reason": state.get("reason"), "status": available(), "fallback": "aips_region"}

    torch = _torch()
    win = int(window or config.COTRACKER_WINDOW)
    total = int(frames_total or 0)
    if total <= 0:
        total = start_frame + 1

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    n_pts = pts.shape[0]
    coords = np.full((total, n_pts, 2), np.nan, dtype=np.float32)
    vis = np.zeros((total, n_pts), dtype=bool)

    frames_index = list(range(total))
    try:
        with torch.inference_mode():  # 不建图，显存只留权重+激活
            for i in frames_index:
                coords[i] = pts  # 起始帧即用户点击位置
                vis[i] = True
            _PREDICTOR(video_chunk=None, is_first_step=True, queries=None)
            for start in range(0, total, win):
                stop = min(total, start + win)
                chunk = [_safe_frame(frame_provider, i) for i in range(start, stop)]
                tensor = _to_tensor(chunk, _DEVICE, _DTYPE)
                pred_tracks, pred_vis = _PREDICTOR(tensor, is_first_step=(start == 0), queries=None)
                if pred_tracks is not None:
                    arr = pred_tracks.detach().float().cpu().numpy()
                    if arr.ndim == 4:
                        arr = arr[0]
                    m = min(stop - start, arr.shape[0])
                    coords[start:start + m] = arr[:m]
                if pred_vis is not None:
                    v = pred_vis.detach().float().cpu().numpy()
                    if v.ndim == 3:
                        v = v[0]
                    m = min(stop - start, v.shape[0])
                    vis[start:start + m] = v[:m] > 0.5
                if on_progress:
                    on_progress(stop, total)
                if _DEVICE == "cuda":
                    try:
                        torch.cuda.empty_cache()
                    except Exception:  # noqa: BLE001
                        pass
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "reason": f"推理失败：{type(exc).__name__}: {exc}", "fallback": "aips_region"}

    return {
        "ok": True,
        "device": _DEVICE,
        "fp16": str(_DTYPE),
        "window": win,
        "coords": coords,
        "visible": vis,
        "points": pts.tolist(),
    }


def _safe_frame(provider: Callable[[int], np.ndarray], idx: int) -> np.ndarray:
    frame = provider(idx)
    if frame is None:
        raise RuntimeError(f"取帧失败：{idx}")
    return frame


def status() -> dict[str, Any]:
    return {"available": available(), "loaded": _PREDICTOR is not None, "device": _DEVICE}

"""质量档位与控制器封装。

把 ``aips.quality``（三档位 profile + 九类指标 + 七级策略控制器）收口成
本基线的统一入口，供 ``api/tracking.py`` 与 SSE 任务流直接调用。

七级策略（与前端 QC 曲线一一对应）：
    continue / subpixel / keyframe / occluded / relocalize / switch / failed
"""
from __future__ import annotations

from typing import Any, Callable, Sequence

from aips import quality as _q

LEVELS = ("continue", "subpixel", "keyframe", "occluded", "relocalize", "switch", "failed")


def catalog() -> dict[str, Any]:
    return _q.catalog()


def current() -> dict[str, Any]:
    prof = _q.current_profile()
    return {"name": getattr(prof, "name", str(prof)), "profile": _dump(prof)}


def resolve(name: str | None = None) -> Any:
    return _q.resolve(name or _q.DEFAULT_PROFILE)


def profile_dict(name: str | None = None) -> dict[str, Any]:
    return _dump(resolve(name))


def _dump(profile: Any) -> dict[str, Any]:
    if hasattr(profile, "as_dict"):
        try:
            return dict(profile.as_dict())
        except Exception:  # noqa: BLE001
            pass
    out: dict[str, Any] = {}
    for key in dir(profile):
        if key.startswith("_"):
            continue
        try:
            val = getattr(profile, key)
        except Exception:  # noqa: BLE001
            continue
        if callable(val):
            continue
        if isinstance(val, (str, int, float, bool, type(None))):
            out[key] = val
        elif isinstance(val, (list, tuple)):
            out[key] = list(val)
        elif isinstance(val, dict):
            out[key] = dict(val)
    return out


def render_params(profile_name: str | None = None) -> dict[str, Any]:
    """档位 → 渲染/代理参数（CRF、preset、代理短边）。"""
    from backend import config

    prof = resolve(profile_name)
    key = (getattr(prof, "name", None) or profile_name or "balanced").lower()
    if key not in config.DEFAULT_CRF:
        key = "balanced"
    return {
        "profile": key,
        "crf": config.DEFAULT_CRF[key],
        "preset": config.DEFAULT_PRESET[key],
        "proxy_short_side": config.PROXY_SHORT_SIDE[key],
    }


def backup_trackers(profile_name: str | None = None) -> tuple[str, ...]:
    """备用跟踪器链：主跟踪器失准时按序尝试（全部为底座 MIT 插件）。"""
    key = (profile_name or "balanced").lower()
    if key == "fast":
        return ("template", "correlation")
    if key == "strong":
        return ("template", "correlation", "lk", "orb")
    return ("template", "correlation", "lk")


def build_controller(
    profile_name: str | None = None,
    *,
    logger: Callable[[str], None] | None = None,
    max_switches: int = 6,
    metric_options: dict[str, Any] | None = None,
    refine_options: dict[str, Any] | None = None,
    recover_options: dict[str, Any] | None = None,
) -> Any:
    """构造 QualityController（不触发任何 IO）。"""
    from aips.quality.controller import QualityController

    return QualityController(
        resolve(profile_name),
        metric_options=metric_options,
        refine_options=refine_options,
        recover_options=recover_options,
        backup_trackers=backup_trackers(profile_name),
        max_switches=max_switches,
        logger=logger,
    )


def _jsonable(value: Any) -> Any:
    """把 numpy 标量 / 数组转成可 JSON 化的原生类型。"""
    try:
        import numpy as np
    except Exception:  # noqa: BLE001
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _result_to_dict(result: Any) -> dict[str, Any]:
    """把 aips 控制器返回的 ControlResult 之类的对象转成 dict。"""
    if result is None:
        return {}
    if isinstance(result, dict):
        return _jsonable(dict(result))
    if hasattr(result, "summary") and callable(result.summary):
        data: dict[str, Any] = _jsonable(dict(result.summary()))
        for key in ("points", "confidence", "visible", "sizes", "frame_range"):
            if hasattr(result, key):
                data[key] = _jsonable(getattr(result, key))
        frames = getattr(result, "frames", None) or []
        data["frames"] = [
            _jsonable(item.as_dict()) if hasattr(item, "as_dict") else _jsonable(item)
            for item in frames
        ]
        return data
    if hasattr(result, "as_dict") and callable(result.as_dict):
        return _jsonable(dict(result.as_dict()))
    keys = ("points", "confidence", "visible", "sizes", "frame_range", "stats", "warnings")
    if any(hasattr(result, key) for key in keys):
        return _jsonable({key: getattr(result, key) for key in keys if hasattr(result, key)})
    return _jsonable(dict(result))


def run_quality_control(
    video: Any,
    queries: Sequence[Any],
    track_result: Any,
    *,
    profile_name: str | None = None,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """跑完逐帧质量复核，返回可 JSON 化的控制结果。

    注意：本函数只在 CPU 上做像素级复核（ECC/LK/模板匹配），不占显存。
    """
    controller = build_controller(profile_name, logger=logger)
    result = controller.run(video, queries, track_result)
    data = _result_to_dict(result)
    data.setdefault("levels", list(LEVELS))
    data.setdefault("thresholds", {
        "continue": getattr(controller, "ANCHOR_SCORE", 0.72),
        "subpixel": controller.IDENTITY_ACCEPT,
        "rematch": controller.SWITCH_EVIDENCE,
    })
    return data


def level_table() -> list[dict[str, str]]:
    try:
        return list(_q.controller.level_table())
    except Exception:  # noqa: BLE001
        return [{"level": lv, "desc": ""} for lv in LEVELS]


def thresholds() -> dict[str, float]:
    from aips.quality.controller import QualityController as QC

    return {
        "identity_accept": float(QC.IDENTITY_ACCEPT),
        "switch_evidence": float(QC.SWITCH_EVIDENCE),
        "anchor_score": float(QC.ANCHOR_SCORE),
        "anchor_gap": float(QC.ANCHOR_GAP),
        "recover_retry_max": float(QC.RECOVER_RETRY_MAX),
        "backup_trackers": list(backup_trackers()),
    }

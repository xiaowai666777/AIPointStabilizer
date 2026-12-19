"""V1.1 第二批：框选区域跟踪 → 求解 → 渲染 → 预览的真实闭环流水线。

设计要点：

* **只调用底座公开接口**：跟踪走 ``Registry.create()`` 取插件并调用
  ``track()``；求解/渲染走 ``stable.cli.stabilize`` 的真实实现
  （``run_motion`` / ``StabilizationPlan.build`` / ``render_stabilized``），
  参数通过底座自己的 ``add_stabilize_parser`` 解析，避免出现"我们自己算一遍"
  的第二套逻辑。
* **三档参数真实生效**：跟踪阈值、亚像素轮次、ECC、多尺度、代理短边全部来自
  :mod:`aips.quality`；平滑强度由 ``smooth_alpha`` 映射为巴特沃斯截止频率；
  导出 CRF 取 ``export_crf``；最大裁切取 ``max_zoom``。
* **失败必抛异常**：每个阶段用 :class:`PipelineError` 带上 ``stage``；任务线程
  捕获后写入 ``status="failed"``，不静默降级。
* **可取消**：所有进度回调都会检查取消标记，命中即抛 :class:`JobCancelled`。
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import ffmpeg_utils, quality
from .config import (
    DATA_DIR,
    OUTPUT_DIR,
    PREVIEW_DIR,
    WORK_DIR,
    ensure_dirs,
    stable_pass_jitter_threshold,
    stable_pass_mode,
)
from .trackers import RegionTrackTracker, ensure_registered, tracker_options_from_profile

# ---------------------------------------------------------------- 目录与常量

JOBS_DIR = WORK_DIR / "jobs"
PROJECTS_DIR = WORK_DIR / "projects"
TRACKS_DIR = WORK_DIR / "tracks"
REPORTS_DIR = DATA_DIR / "reports"

TRACKER_NAME = "aips_region"

VIDEO_SUFFIXES = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".ts", ".mpg", ".mpeg",
}

BORDER_MODES = ("auto_zoom", "crop", "transparent")

# 各阶段在总进度里的权重，合计 1.0
STAGE_WEIGHT = {
    "project": 0.04,
    "track": 0.40,
    "quality": 0.14,
    "solve": 0.08,
    "render": 0.30,
    "preview": 0.04,
}
STAGE_ORDER = ("project", "track", "quality", "solve", "render", "preview")

MAX_CURVE_POINTS = 360


class PipelineError(RuntimeError):
    """流水线某一阶段失败；``stage`` 指出失败发生在哪一步。"""

    def __init__(self, stage: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.stage = stage
        self.hint = hint

    def as_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, "message": str(self), "hint": self.hint}


class JobCancelled(PipelineError):
    """用户主动取消任务。"""

    def __init__(self, stage: str = "cancelled") -> None:
        super().__init__(stage, "任务已取消")


# ---------------------------------------------------------------- 视频探测


def _video_source(path: str):
    """打开底座视频源（调用方负责 ``close()``）。"""
    from stable.video.source import PyAVVideoSource

    return PyAVVideoSource(str(path))


def probe_video(path: str | os.PathLike[str]) -> dict[str, Any]:
    """读取视频元信息。

    Args:
        path: 视频绝对路径。

    Returns:
        ``{"path", "name", "width", "height", "fps", "frame_count", "duration_s",
        "size_mb", "suffix"}``。

    Raises:
        PipelineError: 文件不存在、后缀不支持或底座无法解码。
    """
    target = Path(str(path)).expanduser()
    if not target.exists():
        raise PipelineError("probe", f"视频文件不存在：{target}")
    if not target.is_file():
        raise PipelineError("probe", f"路径不是文件：{target}")
    if target.suffix.lower() not in VIDEO_SUFFIXES:
        raise PipelineError(
            "probe",
            f"不支持的视频后缀 {target.suffix!r}",
            hint="支持 " + " / ".join(sorted(VIDEO_SUFFIXES)),
        )

    source = None
    try:
        source = _video_source(target)
        width = int(source.width)
        height = int(source.height)
        fps = float(source.fps) or 30.0
        frames = int(source.frame_count)
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001 - 底座抛的是 StableError/OSError
        raise PipelineError("probe", f"无法解码视频：{exc}") from exc
    finally:
        if source is not None:
            try:
                source.close()
            except Exception:  # noqa: BLE001
                pass

    if frames <= 0 or width <= 0 or height <= 0:
        raise PipelineError("probe", "视频元信息异常（帧数或分辨率读取为 0）")

    return {
        "path": str(target),
        "name": target.name,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frames,
        "duration_s": round(frames / fps, 3) if fps else 0.0,
        "size_mb": round(target.stat().st_size / (1024 * 1024), 2),
        "suffix": target.suffix.lower(),
    }


# ---------------------------------------------------------------- 请求归一化


def _clamp(value: float, low: float, high: float) -> float:
    return float(min(max(value, low), high))


def _float(value: Any, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise PipelineError("request", f"字段 {name} 必须是数字，收到 {value!r}") from exc
    if not math.isfinite(out):
        raise PipelineError("request", f"字段 {name} 不是有限数字")
    return out


def normalise_request(raw: dict[str, Any]) -> dict[str, Any]:
    """校验并补全一次跟踪请求。

    Args:
        raw: 前端/CLI 传来的原始字典，含 ``path``、可选 ``box``
            (``{x, y, w, h, frame?}``，``x/y`` 为左上角源像素)、可选
            ``points`` (``[{x, y}]``)、``profile``、``border``、
            ``aux_points``、``at_seconds`` / ``frame``。

    Returns:
        归一化后的请求字典（含 ``video`` 元信息、``anchor_frame``、
        ``box``、``points``、``profile``、``border``、``aux_count``、
        ``aux_radius``）。

    Raises:
        PipelineError: 视频不可读、既无框选也无点选、框/点越界或档位非法。
    """
    if not isinstance(raw, dict):
        raise PipelineError("request", "请求体必须是 JSON 对象")
    if not raw.get("path"):
        raise PipelineError("request", "缺少视频路径 path")

    video = probe_video(raw["path"])
    width, height, frames = video["width"], video["height"], video["frame_count"]

    profile_name = str(raw.get("profile") or quality.DEFAULT_PROFILE)
    profile = quality.resolve(profile_name)

    border = str(raw.get("border") or "auto_zoom")
    if border not in BORDER_MODES:
        raise PipelineError("request", f"border 只能是 {BORDER_MODES}，收到 {border!r}")

    anchor_raw = raw.get("frame")
    if anchor_raw is None:
        at_seconds = _float(raw.get("at_seconds") or 0.0, "at_seconds")
        anchor_frame = int(round(at_seconds * video["fps"]))
    else:
        anchor_frame = int(_float(anchor_raw, "frame"))
    anchor_frame = int(_clamp(anchor_frame, 0, frames - 1))

    box: dict[str, Any] | None = None
    box_raw = raw.get("box")
    if isinstance(box_raw, dict):
        bx = _float(box_raw.get("x"), "box.x")
        by = _float(box_raw.get("y"), "box.y")
        bw = _float(box_raw.get("w"), "box.w")
        bh = _float(box_raw.get("h"), "box.h")
        if bw < 8 or bh < 8:
            raise PipelineError(
                "request",
                f"框选区域太小（{bw:.0f}×{bh:.0f}），至少 8×8 像素",
                hint="在预览画面上按住拖拽出一个能包住目标的矩形",
            )
        bx = _clamp(bx, 0, width - 1)
        by = _clamp(by, 0, height - 1)
        cw = _clamp(bw, 8, width - bx)
        ch = _clamp(bh, 8, height - by)
        keep_ratio = (cw * ch) / float(max(1.0, bw * bh))
        if keep_ratio < 0.5:
            raise PipelineError(
                "request",
                f"框选区域大部分在画面外（请求 {bw:.0f}×{bh:.0f}，画面内只剩 {cw:.0f}×{ch:.0f}）",
                hint=f"请在 0~{width}×0~{height} 的画面范围内重新框选目标",
            )
        bw, bh = cw, ch
        box = {
            "x": round(bx, 2),
            "y": round(by, 2),
            "w": round(bw, 2),
            "h": round(bh, 2),
            "cx": round(bx + bw / 2.0, 2),
            "cy": round(by + bh / 2.0, 2),
            "frame": anchor_frame,
        }

    points: list[dict[str, float]] = []
    for index, item in enumerate(raw.get("points") or []):
        if isinstance(item, dict):
            px_raw, py_raw = item.get("x"), item.get("y")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            px_raw, py_raw = item[0], item[1]
        else:
            raise PipelineError("request", f"第 {index + 1} 个锁定点格式非法：{item!r}")
        px = _clamp(_float(px_raw, f"points[{index}].x"), 0.0, float(width - 1))
        py = _clamp(_float(py_raw, f"points[{index}].y"), 0.0, float(height - 1))
        points.append({"x": round(px, 2), "y": round(py, 2), "frame": anchor_frame})

    if box is None and not points:
        raise PipelineError(
            "request",
            "至少需要一个锁定目标：在预览画面上点选一个点，或框选一个区域",
        )

    aux_enabled = bool(raw.get("aux_points", True))
    return {
        "video": video,
        "profile": profile.name,
        "profile_label": profile.label,
        "border": border,
        "anchor_frame": anchor_frame,
        "box": box,
        "points": points,
        "aux_count": int(profile.aux_point_count) if aux_enabled else 0,
        "aux_radius": _patch_radius(width, height),
    }


def _patch_radius(width: int, height: int) -> int:
    """辅助点的模板半径：按短边 2% 取，限制在 3~14 像素。"""
    return int(max(3, min(14, round(min(width, height) * 0.02))))


def _aux_points(width: int, height: int, count: int, radius: int) -> list[tuple[float, float]]:
    """在画面内按网格 + 单元中心铺辅助点，避开边界。"""
    if count <= 0:
        return []
    margin = radius + 6.0
    avail_w = max(1.0, width - 2 * margin)
    avail_h = max(1.0, height - 2 * margin)
    aspect = avail_w / avail_h
    while count > 1:
        cols = max(1, int(round(math.sqrt(count * aspect))))
        rows = max(1, int(math.ceil(count / cols)))
        if avail_w / cols >= 2 * radius + 4 and avail_h / rows >= 2 * radius + 4:
            break
        count -= 1
    cols = max(1, int(round(math.sqrt(count * aspect))))
    rows = max(1, int(math.ceil(count / cols)))
    out: list[tuple[float, float]] = []
    for index in range(count):
        row, col = divmod(index, cols)
        u = (col + 0.5) / cols
        v = (row + 0.5) / rows
        out.append(
            (
                round(margin + u * avail_w, 2),
                round(margin + v * avail_h, 2),
            )
        )
    return out


def _build_queries(request: dict[str, Any]) -> tuple[list[Any], list[dict[str, Any]]]:
    """把归一化请求翻译成底座 ``Query`` 列表 + 布局描述。

    Returns:
        ``(queries, layout)``；``layout[i]`` 描述第 i 个锚点来自框选、手点还是辅助点。
    """
    from stable.core.types import Query

    video = request["video"]
    frame = int(request["anchor_frame"])
    queries: list[Any] = []
    layout: list[dict[str, Any]] = []

    box = request["box"]
    if box is not None:
        queries.append(
            Query(frame=frame, x=box["cx"], y=box["cy"], w=box["w"], h=box["h"])
        )
        layout.append({"index": 0, "kind": "box", "label": "框选区域"})

    for item in request["points"]:
        queries.append(Query(frame=frame, x=item["x"], y=item["y"]))
        layout.append({"index": len(layout), "kind": "point", "label": "点选锁定点"})

    aux = _aux_points(
        video["width"], video["height"], int(request["aux_count"]), int(request["aux_radius"])
    )
    for x, y in aux:
        queries.append(Query(frame=frame, x=x, y=y))
        layout.append({"index": len(layout), "kind": "aux", "label": "辅助点"})

    return queries, layout


# ---------------------------------------------------------------- 三档映射


def _smooth_spec(profile: Any) -> str:
    """把 ``smooth_alpha`` 映射成底座平滑滤镜参数串。

    经验式：``cutoff_hz = 1.50 - 1.30 * smooth_alpha`` —— alpha 越大越平滑，
    截止频率越低；强力档再加一阶，滚降更硬。
    """
    cutoff = round(max(0.30, 1.50 - 1.30 * float(profile.smooth_alpha)), 3)
    order = 3 if getattr(profile, "name", "") == "strong" else 2
    return f"butterworth:cutoff_hz={cutoff},order={order}"


# 锁定目标路径的时域平滑窗口（秒）。语义：底座 StabilizationPlan 的 sources 是"必须被
# 钉到 placement 的真实点位"。跟踪噪声主导的素材（源片高频抖动很小）需要平滑来压掉噪声，
# 否则噪声被逐帧钉死放大成画面运动；真实抖动主导的素材则相反，平滑后的路径偏离真实点位，
# 会把求解推到 zoom 上限并触发 clamp，补偿不足反而使抖动放大。
# 故默认 auto：按源片高频抖动强度（shake.estimate_shake 的 jitter.mean_abs）自适应选择，
# 实测 0.176（噪声主导）→ 1.2s 有效，0.984（抖动主导）→ 0s 有效。
_SMOOTH_NOISE_THRESHOLD = 0.5
_DEFAULT_SMOOTH_S = 1.2

# 源片高频抖动低于 config.STABLE_PASS_JITTER（默认 0.3px）时判为"本身就够稳"：此时
# 稳定化收益≈0，继续补偿只会把跟踪噪声改写成画面运动。实测 0.176px 素材在 0.6~2.2s
# 全平滑区间均为负收益（-39.6% → -7.9%），故打开直通（strength→0 且不做目标锁定），
# 保证成片不劣于源片。阈值与开关均可由环境变量覆盖（AIPS_STABLE_PASS_JITTER /
# AIPS_STABLE_PASS），见 :mod:`aips.config`。
_JITTER_CACHE: dict[str, dict[str, Any]] = {}


def _measure_source_jitter(video_path: Any) -> dict[str, Any]:
    """测量源片高频抖动（与阶段 5 抖动量化同口径），进程内按路径缓存避免重复解码。"""
    key = str(video_path)
    cached = _JITTER_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from .shake import estimate_shake

        # 必须与阶段 5 的抖动量化同口径（width=320、逐帧），否则帧间隔被拉长会让
        # jitter 成比例虚高（step=3 时 0.176px 的噪声会被测成 0.50px），误导判据。
        info = estimate_shake(video_path)
        jitter = float(((info.get("jitter") or {}).get("mean_abs")) or 0.0)
        meta: dict[str, Any] = {"ok": True, "jitter": jitter}
    except Exception as exc:  # noqa: BLE001 - 测量失败时交由调用方退回保守默认值
        meta = {"ok": False, "jitter": None, "error": f"{type(exc).__name__}: {exc}"}
    _JITTER_CACHE[key] = meta
    return meta


def _resolve_stable_pass(video_path: Any) -> tuple[bool, dict[str, Any]]:
    """是否直通（不补偿）。auto：源片自身足够稳就直通，避免稳定化带来负收益。"""
    raw = stable_pass_mode()
    threshold = stable_pass_jitter_threshold()
    if raw in ("0", "off", "false", "no"):
        return False, {"source": "env", "reason": "AIPS_STABLE_PASS 关闭，始终补偿"}
    forced = raw in ("1", "on", "true", "yes")
    info = _measure_source_jitter(video_path)
    jitter = info.get("jitter")
    if not info.get("ok") or jitter is None:
        return False, {"source": "fallback", "reason": f"measure_failed:{info.get('error')}"}
    jitter = float(jitter)
    if forced:
        return True, {
            "source": "env",
            "source_jitter": round(jitter, 3),
            "reason": "AIPS_STABLE_PASS=on 强制直通",
        }
    if jitter <= threshold:
        return True, {
            "source": "auto",
            "source_jitter": round(jitter, 3),
            "threshold": threshold,
            "reason": f"源片抖动 {jitter:.2f}px 已足够稳，直通避免补偿引入劣化",
        }
    return False, {
        "source": "auto",
        "source_jitter": round(jitter, 3),
        "threshold": threshold,
        "reason": f"源片抖动 {jitter:.2f}px 需要补偿",
    }


def _resolve_target_smooth_s(video_path: Any) -> tuple[float, dict[str, Any]]:
    """按环境变量或源片抖动强度决定目标路径平滑窗口。"""
    raw = str(os.environ.get("AIPS_TARGET_SMOOTH_S", "auto")).strip().lower()
    if raw not in ("auto", "adaptive", ""):
        try:
            value = max(0.0, float(raw))
            return value, {"source": "env", "reason": f"AIPS_TARGET_SMOOTH_S={value:g}"}
        except ValueError:
            pass
    info = _measure_source_jitter(video_path)
    jitter = info.get("jitter")
    if not info.get("ok") or jitter is None:
        return _DEFAULT_SMOOTH_S, {"source": "fallback", "reason": f"measure_failed:{info.get('error')}"}
    jitter = float(jitter)
    if jitter >= _SMOOTH_NOISE_THRESHOLD:
        return 0.0, {
            "source": "auto",
            "source_jitter": round(jitter, 3),
            "reason": f"源片抖动 {jitter:.2f}px 由真实抖动主导，关闭目标路径平滑",
        }
    return _DEFAULT_SMOOTH_S, {
        "source": "auto",
        "source_jitter": round(jitter, 3),
        "reason": f"源片抖动 {jitter:.2f}px 由跟踪噪声主导，启用 {_DEFAULT_SMOOTH_S:g}s 平滑",
    }


def _fill_gaps(series: Any) -> Any:
    """线性插值补齐 NaN，越界端点用最近有效值延展。"""
    s = np.asarray(series, dtype=np.float64).copy()
    bad = ~np.isfinite(s)
    if not bad.any():
        return s
    if bad.all():
        return np.zeros_like(s)
    idx = np.arange(len(s))
    s[bad] = np.interp(idx[bad], idx[~bad], s[~bad])
    return s


def _sliding(series: Any, win: int, reducer: Any) -> Any:
    """带边界收缩的滑动窗口归约，输出长度与输入一致。"""
    arr = np.asarray(series, dtype=np.float64)
    n = len(arr)
    half = win // 2
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        out[i] = reducer(arr[lo:hi])
    return out


def _smooth_target_path(path: Any, fps: float, window_s: float | None = None) -> Any:
    """对锁定目标路径做中值 + 均值平滑，去掉跟踪突跳与高频抖动。"""
    arr = np.asarray(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return arr
    span = float(window_s if window_s is not None else _DEFAULT_SMOOTH_S)
    if span <= 0:
        return arr
    win = max(3, int(round(span * max(float(fps), 1.0))))
    win = win if win % 2 else win + 1
    win = min(win, (arr.shape[0] // 2) * 2 - 1)
    if win < 3:
        return arr
    med_win = max(3, (win // 2) | 1)
    out = arr.copy()
    for axis in range(arr.shape[1]):
        series = _fill_gaps(out[:, axis])
        series = _sliding(series, med_win, np.median)
        series = _sliding(series, win, np.mean)
        out[:, axis] = series
    return out


def _make_tracker(profile: Any, video_meta: dict[str, Any]) -> Any:
    """按档位构造 CPU 区域跟踪插件（进程内注册后由 registry 创建）。"""
    ensure_registered()
    from stable.trackers.registry import registry as tracker_registry

    options = tracker_options_from_profile(profile)
    options["point_radius"] = _patch_radius(video_meta["width"], video_meta["height"])
    options["point_search_radius"] = options["point_radius"] + 12
    try:
        return tracker_registry.create(
            TRACKER_NAME, device="cpu", prepare=True, options=options
        )
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            "track", f"无法创建跟踪插件 {TRACKER_NAME!r}：{exc}"
        ) from exc


def _stabilize_args(
    video_path: str,
    tracks_path: Path,
    out_path: Path,
    request: dict[str, Any],
    profile: Any,
    target_index: int,
) -> argparse.Namespace:
    """用底座自己的参数解析器构造 ``stabilize`` 命名空间，保证参数合法。"""
    from stable.cli.stabilize import add_stabilize_parser

    parser = argparse.ArgumentParser(prog="aips-pipeline", add_help=False)
    sub = parser.add_subparsers(dest="command", required=True)
    add_stabilize_parser(sub)

    placement = "0.5,0.5" if getattr(profile, "center_lock", True) else "centre"
    argv = [
        "stabilize",
        str(video_path),
        "--tracks",
        str(tracks_path),
        "--out",
        str(out_path),
        "--border",
        request["border"],
        "--max-zoom",
        f"{float(profile.max_zoom):g}",
        "--smooth",
        _smooth_spec(profile),
        "--codec",
        "h264",
        "--crf",
        str(int(profile.export_crf)),
        "--fill",
        "mirror",
        "--target",
        f"track:{target_index}",
        "--target-at",
        placement,
        "--quiet",
    ]
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stderr(buffer), contextlib.redirect_stdout(buffer):
            return parser.parse_args(argv)
    except SystemExit as exc:  # argparse 在参数非法时 sys.exit(2)
        detail = buffer.getvalue().strip().splitlines()
        head = detail[0] if detail else "参数解析失败"
        tail = detail[-1] if len(detail) > 1 else ""
        raise PipelineError(
            "solve", f"无法构造 stabilize 参数：{tail or head}", hint=head
        ) from exc

# ---------------------------------------------------------------- 任务对象


@dataclass
class Job:
    """一次跟踪 + 导出任务的运行状态。"""

    id: str
    request: dict[str, Any]
    status: str = "queued"
    stage: str = "queued"
    progress: float = 0.0
    message: str = "排队中"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    error: dict[str, Any] | None = None
    stats: dict[str, Any] = field(default_factory=dict)
    confidence_curve: list[dict[str, float]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] | None = None
    previews: list[dict[str, Any]] = field(default_factory=list)
    project_path: str | None = None
    tracks_path: str | None = None
    report_path: str | None = None
    elapsed: dict[str, float] = field(default_factory=dict)
    _cancel: threading.Event = field(default_factory=threading.Event, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- 状态推进 ---------------------------------------------------
    def set(
        self,
        *,
        status: str | None = None,
        stage: str | None = None,
        progress: float | None = None,
        message: str | None = None,
    ) -> None:
        with self._lock:
            if status is not None:
                self.status = status
            if stage is not None:
                self.stage = stage
            if progress is not None:
                self.progress = round(min(max(progress, 0.0), 1.0), 4)
            if message is not None:
                self.message = message

    def stage_progress(self, stage: str, fraction: float, message: str = "") -> None:
        """把某阶段内的 0~1 进度折算成总进度。"""
        fraction = min(max(float(fraction), 0.0), 1.0)
        base = 0.0
        for name in STAGE_ORDER:
            if name == stage:
                break
            base += STAGE_WEIGHT[name]
        self.set(
            stage=stage,
            progress=base + STAGE_WEIGHT[stage] * fraction,
            message=message or f"{stage} {fraction * 100:.0f}%",
        )

    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def cancel(self) -> None:
        self._cancel.set()

    def checkpoint(self, stage: str) -> None:
        if self.cancelled():
            raise JobCancelled(stage)

    # -- 快照 -------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """对外可见的任务快照（可直接 JSON 序列化）。"""
        with self._lock:
            data = {
                "job_id": self.id,
                "status": self.status,
                "stage": self.stage,
                "progress": self.progress,
                "message": self.message,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "error": self.error,
                "stats": self.stats,
                "confidence_curve": self.confidence_curve,
                "metrics": self.metrics,
                "output": self.output,
                "previews": self.previews,
                "project_path": self.project_path,
                "tracks_path": self.tracks_path,
                "report_path": self.report_path,
                "elapsed": self.elapsed,
                "request": {
                    "profile": self.request.get("profile"),
                    "profile_label": self.request.get("profile_label"),
                    "border": self.request.get("border"),
                    "anchor_frame": self.request.get("anchor_frame"),
                    "box": self.request.get("box"),
                    "points": self.request.get("points"),
                    "video": self.request.get("video"),
                    "aux_count": _aux_total(self),
                },
            }
        return data


_JOBS: dict[str, Job] = {}
_JOBS_LOCK = threading.Lock()


def _aux_total(job: Job) -> int:
    layout = job.stats.get("layout") or []
    return sum(1 for item in layout if item.get("kind") == "aux")


def _persist(job: Job) -> None:
    """把快照写到 ``work/aips/jobs/<id>/job.json``，便于断点回看。"""
    try:
        target = JOBS_DIR / job.id / "job.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(job.snapshot(), ensure_ascii=False, indent=2)
        target.write_text(payload, encoding="utf-8")
    except Exception:  # noqa: BLE001 - 落盘失败不影响主流程
        pass


# ---------------------------------------------------------------- 执行主体


def _quality_controller(profile: Any) -> Any:
    """按质量档案构建控制器（九类指标 + 七级策略）。"""
    from .quality.controller import LEVEL_HINTS, LEVEL_LABELS, QualityController

    return QualityController(
        profile,
        metric_options={
            "point_radius": max(16, int(round(profile.proxy_short_side / 24))),
            "max_features": 400,
            "search_padding": 2.2,
        },
        refine_options={
            "min_score": 0.30,
            "subpixel_rounds": profile.subpixel_rounds,
        },
        recover_options={
            "max_features": 2000,
            "min_inliers": 12,
            "min_score": 0.28,
            "allow_tapir": False,
        },
    )


def _quality_block(control: Any) -> dict[str, Any]:
    """把控制器输出压成报告里的「九类指标 + 七级策略 + 恢复路径」块。"""
    from .quality.controller import LEVEL_HINTS, LEVEL_LABELS

    stats = dict(getattr(control, "stats", {}) or {})
    sample = list(getattr(control, "metrics_sample", []) or [])
    keys = list(stats.get("metric_keys", []) or [])
    labels = dict(stats.get("metric_labels", {}) or {})

    metric_means: dict[str, Any] = {}
    for key in keys:
        values = []
        for record in sample:
            raw = record.get(key)
            if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
                values.append(float(raw))
        metric_means[key] = (
            {
                "label": labels.get(key, key),
                "mean": round(sum(values) / len(values), 4),
                "min": round(min(values), 4),
                "max": round(max(values), 4),
                "samples": len(values),
            }
            if values
            else {"label": labels.get(key, key), "mean": None, "samples": 0}
        )

    refine_shifts = [
        float(item.get("shift_px", 0.0) or 0.0)
        for item in (getattr(control, "refine_events", []) or [])
    ]
    relocalizations = list(getattr(control, "relocalizations", []) or [])
    recover = dict(getattr(control, "recover", {}) or {})
    paths_used = {k: int(v) for k, v in (recover.get("paths") or {}).items() if int(v) > 0}

    # 逐帧可信度 / 七级策略曲线（供 UI 绘制，超过 800 帧等比抽样）
    raw_conf = [float(v) for v in (getattr(control, "confidence_curve", []) or [])]
    raw_level = [str(v) for v in (getattr(control, "level_curve", []) or [])]
    f0 = int((getattr(control, "frame_range", (0, len(raw_conf))) or (0, len(raw_conf)))[0])
    step = max(1, len(raw_conf) // 800)
    confidence_curve = [
        {"f": f0 + idx, "c": round(raw_conf[idx], 4)} for idx in range(0, len(raw_conf), step)
    ]
    level_curve = [
        {"f": f0 + idx, "level": raw_level[idx]}
        for idx in range(0, len(raw_level), step)
    ]
    level_of = {f0 + idx: raw_level[idx] for idx in range(len(raw_level))}

    # 低可信帧：按可信度升序取前 12 帧，附九类指标，供 UI 显示与回看
    low_frames: list[dict[str, Any]] = []
    for item in sample:
        conf = item.get("confidence")
        if not isinstance(conf, (int, float)):
            continue
        frame = int(item.get("f", item.get("frame", -1)))
        low_frames.append(
            {
                "frame": frame,
                "confidence": round(float(conf), 4),
                "level": level_of.get(frame),
                "grade": item.get("grade"),
                "metrics": {
                    k: (round(float(item[k]), 4) if isinstance(item.get(k), (int, float)) else None)
                    for k in keys
                    if k in item
                },
            }
        )
    low_frames.sort(key=lambda row: row["confidence"])
    low_frames = low_frames[:12]

    return {
        "stats": stats,
        "metric_means": metric_means,
        "refine": {
            "count": len(refine_shifts),
            "total_shift_px": round(sum(refine_shifts), 4),
            "max_shift_px": round(max(refine_shifts), 4) if refine_shifts else 0.0,
            "mean_shift_px": (
                round(sum(refine_shifts) / len(refine_shifts), 4) if refine_shifts else 0.0
            ),
        },
        "relocalization": {
            "count": len(relocalizations),
            "paths_used": paths_used,
            "events": relocalizations[:40],
        },
        "recover": recover,
        "switch_count": len(getattr(control, "switch_events", []) or []),
        "keyframe_count": max(0, len(getattr(control, "keyframes", []) or []) - 1),
        "occlusion_intervals": list(getattr(control, "occlusion_intervals", []) or []),
        "failure_intervals": list(getattr(control, "failure_intervals", []) or []),
        "confidence_curve": confidence_curve,
        "level_curve": level_curve,
        "low_frames": low_frames,
        "levels": {
            name: {
                "label": LEVEL_LABELS.get(name, name),
                "hint": LEVEL_HINTS.get(name, ""),
                "count": int((stats.get("levels") or {}).get(name, 0) or 0),
            }
            for name in LEVEL_LABELS
        },
        "warnings": list(getattr(control, "warnings", []) or []),
    }


def _apply_control(result: Any, control: Any) -> Any:
    """用控制器的输出替换跟踪结果（坐标/置信度/可见性都被修正过）。"""
    from stable.core.types import TrackResult

    points = np.asarray(control.points, dtype=np.float32)
    confidence = np.clip(np.asarray(control.confidence, dtype=np.float32), 0.0, 1.0)
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=1.0, neginf=0.0)
    visible = np.asarray(control.visible, dtype=bool)
    sizes = None if control.sizes is None else np.asarray(control.sizes, dtype=np.float32)
    if sizes is not None:
        sizes = np.where(np.isfinite(sizes) & (sizes > 0), sizes, np.nan).astype(np.float32)
    return TrackResult(points=points, confidence=confidence, visible=visible, sizes=sizes)


def _confidence_curve(result: Any) -> list[dict[str, float]]:
    """把跟踪结果的主锚点逐帧置信度降采样成 UI 曲线（最多 360 点）。"""
    conf = np.asarray(result.confidence, dtype=np.float32)
    if conf.size == 0 or conf.ndim != 2:
        return []
    row = conf[0]
    total = int(row.shape[0])
    stride = max(1, math.ceil(total / MAX_CURVE_POINTS))
    curve: list[dict[str, float]] = []
    for frame in range(0, total, stride):
        curve.append({"f": float(frame), "c": round(float(row[frame]), 4)})
    if curve and int(curve[-1]["f"]) != total - 1:
        curve.append({"f": float(total - 1), "c": round(float(row[total - 1]), 4)})
    return curve


def _save_tracks(result: Any, job_dir: Path, points_dir: Path) -> tuple[Path, list[str]]:
    """写合并 npz（求解用）+ 逐点 npz（项目文件引用）。"""
    combined = job_dir / "tracks.npz"
    result.save_npz(combined)

    points_dir.mkdir(parents=True, exist_ok=True)
    rel: list[str] = []
    for index in range(int(result.n_points)):
        target = points_dir / f"p{index}.npz"
        result.select([index]).save_npz(target)
        rel.append(f"points/{target.name}")
    return combined, rel


def _build_project(
    request: dict[str, Any],
    profile: Any,
    queries: list[Any],
    layout: list[dict[str, Any]],
    point_files: list[str],
    project_path: Path,
) -> Path:
    """生成底座可再次打开的项目 JSON（``*.stable.json``）。"""
    from stable.core.project import (
        PointSpec,
        Project,
        RenderSettings,
        SmoothingSpec,
        SolveSettings,
        VideoRef,
    )

    video = request["video"]
    points: list[Any] = []
    for item in layout:
        index = int(item["index"])
        points.append(
            PointSpec(
                id=f"p{index}",
                queries=[queries[index]],
                tracker=TRACKER_NAME,
                raw=point_files[index] if index < len(point_files) else None,
                color="#2fd4b2" if item["kind"] in ("box", "point") else "#3aa0ff",
            )
        )

    params = _parse_smooth_params(_smooth_spec(profile))
    project = Project(
        video=VideoRef(
            path=video["path"],
            fps=video["fps"],
            frames=video["frame_count"],
            w=video["width"],
            h=video["height"],
        ),
        points=points,
        solve=SolveSettings(
            reference_frame=0,
            channels={"x": True, "y": True, "r": False, "s": False},
        ),
        smoothing=[
            SmoothingSpec(channel=channel, filter="butterworth", params=dict(params))
            for channel in ("x", "y")
        ],
        render=RenderSettings(
            border=request["border"], codec="h264", crf=int(profile.export_crf)
        ),
    )
    return Path(project.save(project_path))


def _parse_smooth_params(spec: str) -> dict[str, Any]:
    """把 ``butterworth:cutoff_hz=1.04,order=2`` 拆成参数字典。"""
    params: dict[str, Any] = {}
    _, _, tail = spec.partition(":")
    for chunk in tail.split(","):
        key, _, value = chunk.partition("=")
        key = key.strip()
        if not key:
            continue
        text = value.strip()
        try:
            params[key] = float(text) if "." in text else int(text)
        except ValueError:
            params[key] = text
    return params


def _ensure_audio_track(output: Path, source_path: str) -> dict[str, Any]:
    """保证稳定化成片保留原片音轨。

    底座 ``render_stabilized`` 虽然接受 ``audio_source``，但在缺少 FFmpeg 的
    环境里会静默产出无声视频。这里做一次显式校验：输出无音轨而原片有音轨时，
    调用 FFmpeg 无损复用（``-c:a copy``，失败回退 AAC）；任一步失败只降级为
    "无声输出"，不阻断任务。

    Args:
        output: 稳定化成片路径（会被就地改写）。
        source_path: 原视频路径。

    Returns:
        ``{"audio_muxed", "audio_codec", "fallback_transcode", "source", "reason"}``。
    """
    result: dict[str, Any] = {
        "audio_muxed": False,
        "audio_codec": None,
        "fallback_transcode": False,
        "source": "未处理",
        "reason": "",
    }

    out_info = ffmpeg_utils.stream_info(output)
    if out_info.get("has_audio"):
        result.update(
            audio_muxed=True,
            source="底座渲染",
            audio_codec=(out_info.get("audio_streams") or [{}])[0].get("codec"),
            reason="底座渲染已保留原音轨",
        )
        return result

    src_info = ffmpeg_utils.stream_info(source_path)
    if not src_info.get("has_audio"):
        result.update(source="原片无音轨", reason="原视频不含音频流，输出为纯视频")
        return result

    if not ffmpeg_utils.ffmpeg_available():
        result.update(source="缺少 ffmpeg", reason="未找到 FFmpeg，音轨无法复用")
        return result

    muxed = ffmpeg_utils.mux_audio(output, source_path, output)
    result.update(
        audio_muxed=bool(muxed.get("audio_muxed")),
        audio_codec=muxed.get("audio_codec"),
        fallback_transcode=bool(muxed.get("fallback_transcode")),
        source="FFmpeg remux",
        reason=str(muxed.get("reason") or ""),
    )
    return result


def _extract_previews(video_path: Path, job_id: str) -> list[dict[str, Any]]:
    """从渲染结果里抽 3 帧缩略图，供第四步预览。"""
    import cv2

    out_dir = PREVIEW_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    previews: list[dict[str, Any]] = []
    source = None
    try:
        source = _video_source(str(video_path))
        frames = int(source.frame_count)
        targets = [0.12, 0.5, 0.88]
        for ratio in targets:
            frame_index = min(frames - 1, max(0, int(round(ratio * (frames - 1)))))
            rgb = source.get_frame(frame_index)
            image = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)
            height, width = image.shape[:2]
            if width > 720:
                scale = 720.0 / width
                image = cv2.resize(image, (720, int(round(height * scale))), interpolation=cv2.INTER_AREA)
            name = f"preview_{frame_index:06d}.jpg"
            path = out_dir / name
            if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 88]):
                raise PipelineError("preview", f"缩略图写入失败：{path}")
            previews.append({"name": name, "path": str(path), "frame": frame_index})
    except PipelineError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("preview", f"生成预览缩略图失败：{exc}") from exc
    finally:
        if source is not None:
            try:
                source.close()
            except Exception:  # noqa: BLE001
                pass
    return previews


def _run(job: Job) -> None:
    """任务主体：项目 → 跟踪 → 求解 → 渲染 → 预览。"""
    request = job.request
    profile = quality.resolve(request["profile"])
    video_path = request["video"]["path"]

    ensure_dirs()
    job_dir = JOBS_DIR / job.id
    job_dir.mkdir(parents=True, exist_ok=True)
    project_path = PROJECTS_DIR / job.id / "aips.stable.json"
    output_path = OUTPUT_DIR / job.id / "stabilized.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    video = None
    try:
        job.set(status="running", message="启动任务")
        job.started_at = time.time()
        _persist(job)

        # ---- 阶段 1：项目文件 -------------------------------------
        job.set(stage="project", message="解析锚点与项目文件")
        queries, layout = _build_queries(request)
        job.stats["layout"] = layout
        job.stats["proxy"] = {
            "proxy_short_side": int(profile.proxy_short_side),
            "profile": profile.name,
            "smooth_spec": _smooth_spec(profile),
            "max_zoom": float(profile.max_zoom),
            "export": {
                "codec": "h264",
                "crf": int(profile.export_crf),
                "preset": profile.export_preset,
            },
        }
        job.stage_progress("project", 1.0, f"锚点 {len(queries)} 个（应对齐底座 box 契约）")
        _persist(job)
        job.checkpoint("project")

        # ---- 阶段 2：跟踪 -----------------------------------------
        tick = time.time()
        job.set(stage="track", message="CPU 区域跟踪中")
        tracker = _make_tracker(profile, request["video"])
        video = _video_source(video_path)

        def track_progress(fraction: float, message: str = "") -> None:
            if job.cancelled():
                raise JobCancelled("track")
            job.stage_progress(
                "track",
                float(fraction),
                f"跟踪 {float(fraction) * 100:.0f}%" + (f" · {message}" if message else ""),
            )

        result = tracker.track(
            video,
            queries,
            (0, video.frame_count),
            direction="bidir",
            progress=track_progress,
        )
        job.elapsed["track"] = round(time.time() - tick, 2)
        job.stats["tracking"] = dict(getattr(tracker, "stats", {}) or {})
        job.confidence_curve = _confidence_curve(result)
        job.stage_progress("track", 1.0, "跟踪完成")
        _persist(job)
        job.checkpoint("track")

        # ---- 阶段 2.5：质量控制（九类指标 + 七级策略 + 精校/恢复）----
        tick = time.time()
        job.set(stage="quality", message="逐帧质量评估与精校/恢复")

        def quality_progress(fraction: float) -> None:
            if job.cancelled():
                raise JobCancelled("quality")
            job.stage_progress(
                "quality", float(fraction), f"质量评估 {float(fraction) * 100:.0f}%"
            )

        controller = _quality_controller(profile)
        control = controller.run(
            video,
            queries,
            result,
            frame_range=(0, video.frame_count),
            progress=quality_progress,
            main_index=0,
        )
        job.elapsed["quality"] = round(time.time() - tick, 2)
        job.stats["quality_control"] = control.summary()
        quality_block = _quality_block(control)
        job.metrics["quality_control"] = quality_block
        job.confidence_curve = [
            {"f": float(frame), "c": float(round(confidence, 4))}
            for frame, confidence in zip(
                range(control.frame_range[0], control.frame_range[1]), control.confidence_curve
            )
        ]
        if control.failure_intervals:
            job.stats["quality_failure_hint"] = [
                f"[{item['start']}-{item['end']}] {item['action']}" for item in control.failure_intervals
            ]
        result = _apply_control(result, control)
        job.stage_progress("quality", 1.0, "质量控制完成")
        _persist(job)
        job.checkpoint("quality")

        combined, point_files = _save_tracks(result, job_dir, job_dir / "points")
        job.tracks_path = str(combined)

        # ---- 阶段 3：求解 + 计划 ----------------------------------
        tick = time.time()
        job.set(stage="solve", message="净化跟踪轨迹")
        from .traj import repair_jumps

        result, repair_report = repair_jumps(result)
        job.stats["trajectory_repair"] = repair_report
        if repair_report.get("patched"):
            job.set(
                stage="solve",
                message=f"已修正 {repair_report['patched']} 处轨迹突跳",
            )
        args = _stabilize_args(
            video_path, combined, output_path, request, profile, target_index=0
        )
        project_file = _build_project(
            request, profile, queries, layout, point_files, project_path
        )
        job.project_path = str(project_file)

        from stable.cli.stabilize import _target_positions
        from stable.cli.motion import (
            DEFAULT_SMOOTHING,
            channel_report,
            run_motion,
            summarise_solve,
        )
        from stable.render.fill import BorderFill
        from stable.render.options import CropSpec, OutputResolution
        from stable.render.stabilize import StabilizationPlan

        def solve_progress(fraction: float, message: str = "") -> None:
            if job.cancelled():
                raise JobCancelled("solve")
            job.stage_progress("solve", float(fraction), f"求解 {float(fraction) * 100:.0f}%")

        solve, smoothed = run_motion(
            result,
            args,
            frame_size=(video.width, video.height),
            fps=float(video.fps),
            default_smoothing=DEFAULT_SMOOTHING,
            progress=solve_progress,
        )
        job.stats["solve"] = {
            "summary": summarise_solve(solve).strip().splitlines(),
            "smoothing": channel_report(smoothed.settings),
            "spec": _smooth_spec(profile),
        }

        # 补偿强度混合：把平滑曲线按 strength 与原始曲线插值，
        # 避免跟踪漂移被全量反拖成画面晃动。
        from .config import STABILIZE_STRENGTH

        strength = max(0.0, min(1.0, float(STABILIZE_STRENGTH)))
        stable_pass, pass_meta = _resolve_stable_pass(video_path)
        if stable_pass:
            # 直通：曲线不插入任何平滑（strength=0 等价于用原始曲线），配合下方关闭
            # 目标锁定，渲染出的位移≈0，成片与源片一致，杜绝负收益。
            strength = 0.0
        job.stats["solve"]["strength"] = round(strength, 3)
        job.stats["solve"]["stable_pass"] = {"enabled": stable_pass, **pass_meta}
        if strength < 1.0:
            from stable.smoothing.motion import SmoothedMotion

            mixed = {
                ch: solve.curves[ch]
                + strength * (smoothed.curves[ch] - solve.curves[ch])
                for ch in ("x", "y", "r", "s")
            }
            smoothed = SmoothedMotion(
                solve, mixed, smoothed.settings, float(video.fps)
            )

        target_mode, target_index = args.target
        placement = tuple(args.target_at)
        held = _target_positions(result, target_mode, target_index, smoothed)
        if held is not None and stable_pass:
            # 直通模式不做目标锁定：把原始点位逐帧钉到 placement 正是噪声转成画面运动的源头，
            # 源片已稳时锁定只会凭空造出运动。
            job.stats["target_path"] = {
                "mode": f"{target_mode}:{target_index}",
                "smoothing_s": 0.0,
                "enabled": False,
                "skipped": True,
                "max_shift_px": 0.0,
                "source": "stable_pass",
                "reason": "直通模式（源片已稳），不做目标锁定",
            }
            held = None
        elif held is not None:
            before = np.asarray(held, dtype=np.float64).copy()
            smooth_s, smooth_meta = _resolve_target_smooth_s(video_path)
            held = _smooth_target_path(before, float(video.fps), window_s=smooth_s)
            shift = float(np.nanmax(np.linalg.norm(held - before, axis=1))) if len(held) else 0.0
            job.stats["target_path"] = {
                "mode": f"{target_mode}:{target_index}",
                "smoothing_s": round(smooth_s, 2),
                "enabled": bool(smooth_s > 0),
                "max_shift_px": round(shift, 2),
                **smooth_meta,
            }
        plan = StabilizationPlan.build(
            smoothed,
            source_size=(video.width, video.height),
            border=args.border,
            max_zoom=args.max_zoom,
            interpolation=args.interpolation,
            sources=None if held is None else held[None, :, :],
            placements=None if held is None else np.asarray([placement], dtype=np.float64),
            crop=CropSpec(scale=args.crop, limit_to_range=args.crop_to_range),
            fill=BorderFill(
                mode=args.fill,
                color=args.fill_color,
                blur=args.fill_blur,
                tint=args.fill_tint,
                feather=args.feather,
            ),
            coverage_range=args.frame_range if args.crop_to_range else None,
            resolution=OutputResolution(width=args.width, height=args.height),
        )
        geometry = plan.geometry
        job.stats["plan"] = {
            "border": geometry.border,
            "output_width": int(geometry.width),
            "output_height": int(geometry.height),
            "zoom": round(float(geometry.zoom), 4),
            "coverage": round(float(geometry.coverage), 4),
            "crop_scale": round(float(geometry.crop_scale), 4),
            "gaps": bool(geometry.gaps),
            "clamped": bool(geometry.clamped),
            "no_op": bool(plan.is_no_op),
            "target": f"{target_mode}:{target_index}",
            "target_at": list(placement),
        }
        job.elapsed["solve"] = round(time.time() - tick, 2)
        job.stage_progress("solve", 1.0, "求解完成")
        _persist(job)
        job.checkpoint("solve")

        # ---- 阶段 4：渲染 -----------------------------------------
        tick = time.time()
        job.set(stage="render", message="渲染稳定化视频")
        from stable.render.stabilize import render_stabilized

        def render_progress(fraction: float, message: str = "") -> None:
            if job.cancelled():
                raise JobCancelled("render")
            job.stage_progress(
                "render",
                float(fraction),
                f"渲染 {float(fraction) * 100:.0f}%" + (f" · {message}" if message else ""),
            )

        written = render_stabilized(
            video,
            plan,
            str(output_path),
            fps=float(video.fps),
            codec=args.codec,
            crf=args.crf,
            audio_source=video_path,
            frame_range=args.frame_range,
            use_gpu=False,
            progress=render_progress,
        )
        job.elapsed["render"] = round(time.time() - tick, 2)
        written_path = Path(str(written))
        if not written_path.exists() or written_path.stat().st_size <= 0:
            raise PipelineError("render", f"渲染结束但没有产出有效文件：{written_path}")
        job.stage_progress("render", 1.0, "渲染完成")

        # ---- 阶段 4.5：原片音轨复用（FFmpeg remux 兜底）-----------
        tick = time.time()
        job.set(stage="render", message="复用原片音轨")
        job.stats["audio"] = _ensure_audio_track(written_path, video_path)
        job.elapsed["audio"] = round(time.time() - tick, 2)
        _persist(job)
        job.checkpoint("render")

        # ---- 阶段 5：预览与报告 -----------------------------------
        tick = time.time()
        job.set(stage="preview", message="量化抖动改善")
        job.previews = _extract_previews(written_path, job.id)
        out_meta = probe_video(written_path)
        source_meta = request["video"]

        shake = None
        try:
            from .shake import compare_shake

            shake = compare_shake(video_path, written_path)
        except Exception as exc:  # noqa: BLE001 - 抖动量化失败不该拖垮出片
            shake = {"error": f"{type(exc).__name__}: {exc}"}
        job.stats["shake"] = shake
        job.metrics = {
            "input": {
                "path": source_meta["path"],
                "width": source_meta["width"],
                "height": source_meta["height"],
                "fps": source_meta["fps"],
                "frame_count": source_meta["frame_count"],
                "duration_s": source_meta["duration_s"],
                "size_mb": source_meta["size_mb"],
            },
            "output": {
                "path": str(written_path),
                "width": out_meta["width"],
                "height": out_meta["height"],
                "fps": out_meta["fps"],
                "frame_count": out_meta["frame_count"],
                "duration_s": out_meta["duration_s"],
                "size_mb": out_meta["size_mb"],
            },
            "frame_parity": out_meta["frame_count"] == source_meta["frame_count"],
            "coverage": job.stats.get("tracking", {}).get("frame_coverage"),
            "mean_confidence": job.stats.get("tracking", {}).get("mean_confidence"),
            "audio": job.stats.get("audio"),
            "quality_control": job.metrics.get("quality_control"),
            "shake": shake,
        }
        job.output = {
            "path": str(written_path),
            "name": written_path.name,
            "size_mb": out_meta["size_mb"],
            "url": f"/api/v1/jobs/{job.id}/video",
            "download_url": f"/api/v1/jobs/{job.id}/download",
        }
        job.elapsed["preview"] = round(time.time() - tick, 2)
        job.elapsed["total"] = round(
            sum(v for k, v in job.elapsed.items() if k != "total"), 2
        )
        job.stage_progress("preview", 1.0, "预览就绪")

        job.report_path = str(_write_report(job))
        job.finished_at = time.time()
        job.set(status="done", progress=1.0, message="已完成")
        _persist(job)
    except JobCancelled:
        job.finished_at = time.time()
        job.set(status="cancelled", message="任务已取消")
        job.error = {"stage": "cancelled", "message": "任务已取消", "hint": None}
        _persist(job)
    except PipelineError as exc:
        job.finished_at = time.time()
        job.set(status="failed", message=f"{exc.stage} 阶段失败：{exc}")
        job.error = exc.as_dict()
        _persist(job)
    except Exception as exc:  # noqa: BLE001 - 兜底，绝不静默
        job.finished_at = time.time()
        detail = traceback.format_exc().strip().splitlines()[-1]
        job.set(status="failed", message=f"{job.stage} 阶段失败：{exc}")
        job.error = {"stage": job.stage, "message": str(exc), "hint": detail}
        _persist(job)
    finally:
        if video is not None:
            try:
                video.close()
            except Exception:  # noqa: BLE001
                pass


def _write_report(job: Job) -> Path:
    """把本次任务的指标落盘到 ``data/aips/reports``，返回路径。"""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job.id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "profile": job.request.get("profile"),
        "border": job.request.get("border"),
        "request": {
            "video": job.request.get("video"),
            "anchor_frame": job.request.get("anchor_frame"),
            "box": job.request.get("box"),
            "points": job.request.get("points"),
        },
        "tracking": job.stats.get("tracking"),
        "quality_control": job.stats.get("quality_control"),
        "quality_failure_hint": job.stats.get("quality_failure_hint"),
        "plan": job.stats.get("plan"),
        "solve": job.stats.get("solve"),
        "target_path": job.stats.get("target_path"),
        "shake": job.stats.get("shake"),
        "trajectory_repair": job.stats.get("trajectory_repair"),
        "metrics": job.metrics,
        "elapsed_s": job.elapsed,
        "output": job.output,
        "project_path": job.project_path,
        "tracks_path": job.tracks_path,
        "previews": [item["path"] for item in job.previews],
    }
    target = REPORTS_DIR / f"{job.id}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


# ---------------------------------------------------------------- 对外接口


def start_job(raw_request: dict[str, Any]) -> Job:
    """校验请求并启动后台任务。

    Args:
        raw_request: 见 :func:`normalise_request`。

    Returns:
        已进入 ``queued`` 状态的任务对象。

    Raises:
        PipelineError: 请求非法（在启动线程前就会抛出，便于 API 直接返回 4xx）。
    """
    request = normalise_request(raw_request)
    job = Job(id=uuid.uuid4().hex[:12], request=request)
    with _JOBS_LOCK:
        _JOBS[job.id] = job
    thread = threading.Thread(target=_run, args=(job,), name=f"aips-job-{job.id}", daemon=True)
    thread.start()
    return job


def get_job(job_id: str) -> Job | None:
    """按 id 取任务；内存里没有时尝试从 ``job.json`` 恢复快照。"""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is not None:
        return job
    snapshot_path = JOBS_DIR / job_id / "job.json"
    if not snapshot_path.exists():
        return None
    try:
        data = json.loads(snapshot_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    restored = Job(id=job_id, request={})
    restored.status = data.get("status", "unknown")
    restored.stage = data.get("stage", "unknown")
    restored.progress = float(data.get("progress") or 0.0)
    restored.message = data.get("message", "")
    restored.error = data.get("error")
    restored.stats = data.get("stats") or {}
    restored.confidence_curve = data.get("confidence_curve") or []
    restored.metrics = data.get("metrics") or {}
    restored.output = data.get("output")
    restored.previews = data.get("previews") or []
    restored.project_path = data.get("project_path")
    restored.tracks_path = data.get("tracks_path")
    restored.report_path = data.get("report_path")
    restored.elapsed = data.get("elapsed") or {}
    return restored


def list_jobs(limit: int = 20) -> list[dict[str, Any]]:
    """最近任务快照列表（按创建时间倒序）。"""
    with _JOBS_LOCK:
        jobs = list(_JOBS.values())
    jobs.sort(key=lambda item: item.created_at, reverse=True)
    return [job.snapshot() for job in jobs[: max(1, int(limit))]]


def cancel_job(job_id: str) -> bool:
    """请求取消；返回是否找到任务。"""
    job = get_job(job_id)
    if job is None:
        return False
    job.cancel()
    if job.status in ("queued", "running"):
        job.set(message="正在取消…")
    return True


def wait_job(job_id: str, timeout: float = 600.0) -> dict[str, Any]:
    """阻塞等待任务结束（供脚本与验收使用）。"""
    deadline = time.time() + timeout
    job = get_job(job_id)
    if job is None:
        raise PipelineError("job", f"找不到任务 {job_id}")
    while time.time() < deadline:
        if job.status in ("done", "failed", "cancelled"):
            return job.snapshot()
        time.sleep(0.2)
    raise PipelineError("job", f"等待任务 {job_id} 超时（{timeout:.0f}s）", hint="任务仍在后台运行")


def run_blocking(raw_request: dict[str, Any], timeout: float = 900.0) -> dict[str, Any]:
    """同步跑完一次完整闭环，返回任务快照（脚本入口）。"""
    job = start_job(raw_request)
    return wait_job(job.id, timeout=timeout)


def video_path_of(job_id: str) -> Path | None:
    """返回任务产出的 mp4 路径（存在才返回）。"""
    job = get_job(job_id)
    if job is None or not job.output:
        return None
    path = Path(str(job.output.get("path")))
    return path if path.exists() else None


def preview_path_of(job_id: str, name: str) -> Path | None:
    """返回任务预览图路径（防目录穿越：只允许 ``preview_*.jpg``）。"""
    if not name.startswith("preview_") or "/" in name or "\\" in name:
        return None
    job = get_job(job_id)
    if job is None:
        return None
    for item in job.previews:
        if item["name"] == name:
            path = Path(str(item["path"]))
            if path.exists():
                return path
    return None

"""第三批验收脚本：端到端跑通 + 遮挡/快速运动/光照突变片段触发七级策略。

用法::

    .venv311\\Scripts\\python.exe -X utf8 scripts\\verify_third_batch.py --which all

流程（两遍法，保证劣化片段是「跟着目标走」而不是固定矩形）：

1. 第一遍用原始素材跑完整流水线，从 ``work/aips/jobs/<id>/tracks.npz`` 取出真实
   跟踪轨迹（主点逐帧中心 + 框尺寸）；
2. 第二遍基于该轨迹合成劣化素材：遮挡物跟随目标、快速往返运镜、全局光照突变、
   长时间不可见；
3. 每个劣化片段再跑一次完整流水线，统计七级策略每级触发次数、九类指标均值、
   重定位次数与路径、精校位移量。

汇总落 ``data/aips/reports/third_batch_verify.json``（另有 ``_latest.json``）。
严禁修改 ``vendor/Stable-main``；产物只写 ``work``、``data`` 下。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERIFY_DIR = ROOT / "work" / "aips" / "verify"
REPORT_DIR = ROOT / "data" / "aips" / "reports"
JOBS_DIR = ROOT / "work" / "aips" / "jobs"

CLIP = ROOT / "work" / "stable-sample" / "clip.mp4"
REAL = Path(r"C:\Users\24596\Desktop\6月27日.mp4")


# ------------------------------------------------------------------ 素材工具


def read_frames(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"打不开视频：{path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 25.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"视频没有可读帧：{path}")
    return frames, fps


def write_frames(path: Path, frames: list[np.ndarray], fps: float) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法写入 {path}")
    for frame in frames:
        writer.write(frame)
    writer.release()
    return path


def pick_box(frame: np.ndarray, box_size: tuple[int, int]) -> dict[str, float]:
    """在画面网格里挑角点最密的一块，作为跟踪目标（避免选到纯色区域）。"""
    height, width = frame.shape[:2]
    bw, bh = box_size
    bw = int(min(bw, width - 4))
    bh = int(min(bh, height - 4))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    best = (-1.0, (bw // 2, bh // 2))
    step = max(8, min(bw, bh) // 2)
    for y in range(bh // 2, max(bh // 2 + 1, height - bh), step):
        for x in range(bw // 2, max(bw // 2 + 1, width - bw), step):
            patch = gray[y : y + bh, x : x + bw]
            if patch.size == 0:
                continue
            corners = cv2.goodFeaturesToTrack(
                patch, maxCorners=40, qualityLevel=0.01, minDistance=4
            )
            count = 0 if corners is None else len(corners)
            if count > best[0]:
                best = (float(count), (x, y))
    x, y = best[1]
    return {"x": float(x), "y": float(y), "w": float(bw), "h": float(bh)}


def load_tracks(job_id: str) -> tuple[np.ndarray, np.ndarray] | None:
    path = JOBS_DIR / job_id / "tracks.npz"
    if not path.exists():
        return None
    data = np.load(path, allow_pickle=True)
    return (
        np.asarray(data["points"], dtype=np.float64),
        np.asarray(data["sizes"], dtype=np.float64),
    )


def make_occlusion(
    frames: list[np.ndarray],
    points: np.ndarray,
    sizes: np.ndarray,
    start: int,
    end: int,
    factor: float = 1.35,
) -> list[np.ndarray]:
    """遮挡物跟随目标：按逐帧真实中心盖一块无纹理色块，逼出不可见 → 重定位链路。"""
    rng = np.random.default_rng(20261218)
    height, width = frames[0].shape[:2]
    center = np.asarray(points[0], dtype=np.float64)
    size = np.asarray(sizes[0], dtype=np.float64)
    out: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        canvas = frame.copy()
        if start <= index < end:
            cx, cy = center[index]
            if np.all(np.isfinite([cx, cy])):
                bw = max(12, int(size[index][0] * factor))
                bh = max(12, int(size[index][1] * factor))
                x0 = int(min(max(0, round(cx - bw / 2)), max(0, width - bw)))
                y0 = int(min(max(0, round(cy - bh / 2)), max(0, height - bh)))
                block = np.full((bh, bw, 3), 38, dtype=np.int16)
                block += rng.integers(-5, 6, size=(bh, bw, 3), dtype=np.int16)
                canvas[y0 : y0 + bh, x0 : x0 + bw] = np.clip(block, 0, 255).astype(np.uint8)
        out.append(canvas)
    return out


def make_scale_change(
    frames: list[np.ndarray],
    points: np.ndarray,
    sizes: np.ndarray,
    start: int,
    end: int,
    scale_from: float = 1.0,
    scale_to: float = 0.55,
) -> list[np.ndarray]:
    """目标区域逐步缩放（模拟快速推近/拉远）：主跟踪器尺寸失配，逼出备用跟踪器接管。"""
    height, width = frames[0].shape[:2]
    center = np.asarray(points[0], dtype=np.float64)
    size = np.asarray(sizes[0], dtype=np.float64)
    span = max(1, end - start - 1)
    out: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        canvas = frame.copy()
        if start <= index < end:
            cx, cy = center[index]
            if np.all(np.isfinite([cx, cy])):
                ratio = scale_from + (scale_to - scale_from) * ((index - start) / span)
                half_w = size[index][0] / 2.0
                half_h = size[index][1] / 2.0
                x0 = int(max(0, round(cx - half_w)))
                x1 = int(min(width, round(cx + half_w)))
                y0 = int(max(0, round(cy - half_h)))
                y1 = int(min(height, round(cy + half_h)))
                if x1 - x0 > 8 and y1 - y0 > 8:
                    crop = frame[y0:y1, x0:x1]
                    new_w = max(6, int(round(crop.shape[1] * ratio)))
                    new_h = max(6, int(round(crop.shape[0] * ratio)))
                    shrunk = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
                    local = np.full_like(crop, int(np.mean(crop)))
                    ox = (crop.shape[1] - new_w) // 2
                    oy = (crop.shape[0] - new_h) // 2
                    local[oy : oy + new_h, ox : ox + new_w] = shrunk
                    canvas[y0:y1, x0:x1] = local
        out.append(canvas)
    return out


def make_blackout(
    frames: list[np.ndarray], start: int, end: int
) -> list[np.ndarray]:
    """整帧压成无纹理暗场：目标彻底不可见且持续到片尾，用于逼出「失败区间」。"""
    rng = np.random.default_rng(20261219)
    height, width = frames[0].shape[:2]
    out: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        if start <= index < end:
            block = np.full((height, width, 3), 30, dtype=np.int16)
            block += rng.integers(-3, 4, size=(height, width, 3), dtype=np.int16)
            out.append(np.clip(block, 0, 255).astype(np.uint8))
        else:
            out.append(frame)
    return out


def make_light_change(
    frames: list[np.ndarray], start: int, end: int, gain: float
) -> list[np.ndarray]:
    """光照突变：整片压暗（目标仍可见），用于观察模板类跟踪器的失效与备用接管。"""
    out: list[np.ndarray] = []
    for index, frame in enumerate(frames):
        if start <= index < end:
            out.append(cv2.convertScaleAbs(frame, alpha=gain, beta=6))
        else:
            out.append(frame)
    return out


def make_fast_motion(
    frames: list[np.ndarray], amplitude: float, period: int
) -> list[np.ndarray]:
    """高速往返运镜：按三角波速度整体滚动画面，并叠加运动模糊。"""
    out: list[np.ndarray] = []
    offset = 0.0
    direction = 1.0
    for index, frame in enumerate(frames):
        phase = index % period
        if phase == 0:
            direction = 1.0 if (index // period) % 2 == 0 else -1.0
        offset += direction * amplitude
        offset = max(-3.0 * amplitude, min(3.0 * amplitude, offset))
        shift = int(round(offset))
        blurred = np.zeros_like(frame, dtype=np.float32)
        weights = 0.0
        for lag, weight in ((0, 0.5), (1, 0.3), (2, 0.2)):
            back = shift - int(round(direction * amplitude * lag))
            blurred += weight * np.roll(frame, back, axis=1).astype(np.float32)
            weights += weight
        blurred /= max(weights, 1e-6)
        out.append(np.clip(blurred, 0, 255).astype(np.uint8))
    return out


# ------------------------------------------------------------------ 跑批


def run_case(name: str, video: Path, box: dict[str, float], profile: str, fps: float) -> dict[str, Any]:
    from aips import pipeline

    request = {
        "path": str(video),
        "box": dict(box),
        "frame": 0,
        "profile": profile,
        "border": "auto_zoom",
        "aux_points": True,
    }
    started = time.time()
    entry: dict[str, Any] = {
        "case": name,
        "video": str(video),
        "profile": profile,
        "box": box,
        "fps": round(fps, 3),
    }
    try:
        job = pipeline.run_blocking(request, timeout=1800.0)
    except Exception as exc:  # noqa: BLE001 - 验收脚本要如实记录失败
        entry.update(
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc().strip().splitlines()[-3:],
                "wall_s": round(time.time() - started, 1),
            }
        )
        return entry

    report_path = Path(str(job.get("report_path") or ""))
    report: dict[str, Any] = {}
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))

    quality = (report.get("metrics") or {}).get("quality_control") or {}
    stats = quality.get("stats") or {}
    levels = stats.get("levels") or {}
    tracking = report.get("tracking") or {}
    output = report.get("output") or {}
    recover = quality.get("recover") or {}

    entry.update(
        {
            "ok": bool(job.get("status") == "done"),
            "status": job.get("status"),
            "job_id": job.get("job_id"),
            "report_path": str(report_path),
            "output": output.get("path"),
            "output_size_mb": output.get("size_mb"),
            "wall_s": round(time.time() - started, 1),
            "elapsed_s": report.get("elapsed_s"),
            "levels": levels,
            "level_total": int(sum(int(v) for v in levels.values())),
            "grades": stats.get("grades"),
            "mean_confidence": stats.get("mean_confidence"),
            "min_confidence": stats.get("min_confidence"),
            "p05_confidence": stats.get("p05_confidence"),
            "low_ratio": stats.get("low_ratio"),
            "keyframe_count": stats.get("keyframe_count"),
            "relocalization_count": stats.get("relocalization_count"),
            "refine_count": stats.get("refine_count"),
            "switch_count": stats.get("switch_count"),
            "occlusion_count": stats.get("occlusion_count"),
            "failure_count": stats.get("failure_count"),
            "failure_frames": stats.get("failure_frames"),
            "thresholds": stats.get("thresholds"),
            "refine": quality.get("refine"),
            "relocalization": quality.get("relocalization"),
            "switch_events": quality.get("switch_events"),
            "recover": recover,
            "metric_means": {
                key: (value or {}).get("mean")
                for key, value in (quality.get("metric_means") or {}).items()
            },
            "metric_details": quality.get("metric_means"),
            "failure_intervals": quality.get("failure_intervals"),
            "occlusion_intervals": quality.get("occlusion_intervals"),
            "tracking": {
                "frame_coverage": tracking.get("frame_coverage"),
                "mean_confidence": tracking.get("mean_confidence"),
            },
            "warnings": quality.get("warnings"),
            "error": None if job.get("status") == "done" else str(report.get("error") or job.get("error")),
        }
    )
    return entry


def build_cases(which: str) -> list[dict[str, Any]]:
    """两遍法：先跑基线拿轨迹，再合成劣化素材。"""
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    sources: list[tuple[str, Path, tuple[int, int], dict[str, tuple]]] = []

    if which in ("all", "clip"):
        sources.append(
            (
                "clip",
                CLIP,
                (40, 28),
                {
                    "occlusion": (30, 88, 2.4),
                    "short_occlusion": (55, 63, 2.2),
                    "scale": (40, 100, 1.0, 0.45),
                    "fast": (10.0, 8),
                    "light": (40, 90, 0.35),
                },
            )
        )
    if which in ("all", "real"):
        if not REAL.exists():
            raise RuntimeError(f"找不到真实视频：{REAL}")
        sources.append(
            (
                "real",
                REAL,
                (320, 240),
                {
                    "occlusion": (70, 126, 2.6),
                    "short_occlusion": (100, 114, 2.6),
                    "scale": (120, 200, 1.0, 0.5),
                    "long_occlusion": (60, 250, 2.0),
                    "fast": (60.0, 6),
                    "light": (90, 175, 0.32),
                    "blackout": (190, 264),
                },
            )
        )

    for tag, path, box_size, plans in sources:
        frames, fps = read_frames(path)
        box = pick_box(frames[0], box_size)
        base_name = f"{tag}_基线"
        print(f"[case] {base_name} -> {path}", flush=True)
        base = run_case(base_name, path, box, "balanced", fps)
        print(
            f"[done] {base_name} ok={base.get('ok')} levels={base.get('levels')} "
            f"wall={base.get('wall_s')}s",
            flush=True,
        )
        cases.append(base)

        if not base.get("ok") or not base.get("job_id"):
            print(f"[skip] {tag} 基线失败，跳过劣化片段", flush=True)
            continue
        tracks = load_tracks(str(base["job_id"]))
        if tracks is None:
            print(f"[skip] {tag} 无轨迹文件，跳过劣化片段", flush=True)
            continue
        points, sizes = tracks

        if "occlusion" in plans:
            start, end, factor = plans["occlusion"]
            frames_occ = make_occlusion(frames, points, sizes, start, end, factor)
            out = write_frames(VERIFY_DIR / f"{tag}_occlusion.mp4", frames_occ, fps)
            cases.append(_run_variant(f"{tag}_遮挡跟随[{start}-{end})", out, box, fps))

        if "long_occlusion" in plans:
            start, end, factor = plans["long_occlusion"]
            frames_occ = make_occlusion(frames, points, sizes, start, end, factor)
            out = write_frames(VERIFY_DIR / f"{tag}_occlusion_long.mp4", frames_occ, fps)
            cases.append(_run_variant(f"{tag}_长遮挡[{start}-{end})", out, box, fps))

        if "fast" in plans:
            amplitude, period = plans["fast"]
            frames_fast = make_fast_motion(frames, amplitude, period)
            out = write_frames(VERIFY_DIR / f"{tag}_fast.mp4", frames_fast, fps)
            cases.append(_run_variant(f"{tag}_快速运动", out, box, fps))

        if "short_occlusion" in plans:
            start, end, factor = plans["short_occlusion"]
            frames_short = make_occlusion(frames, points, sizes, start, end, factor)
            out = write_frames(VERIFY_DIR / f"{tag}_occlusion_short.mp4", frames_short, fps)
            cases.append(_run_variant(f"{tag}_短遮挡重定位[{start}-{end})", out, box, fps))

        if "scale" in plans:
            start, end, s_from, s_to = plans["scale"]
            frames_scale = make_scale_change(frames, points, sizes, start, end, s_from, s_to)
            out = write_frames(VERIFY_DIR / f"{tag}_scale.mp4", frames_scale, fps)
            cases.append(_run_variant(f"{tag}_目标缩放[{start}-{end})", out, box, fps))

        if "blackout" in plans:
            start, end = plans["blackout"]
            frames_dark = make_blackout(frames, start, end)
            out = write_frames(VERIFY_DIR / f"{tag}_blackout.mp4", frames_dark, fps)
            cases.append(_run_variant(f"{tag}_全屏黑场[{start}-{end})", out, box, fps))

        if "light" in plans:
            start, end, gain = plans["light"]
            frames_light = make_light_change(frames, start, end, gain)
            out = write_frames(VERIFY_DIR / f"{tag}_light.mp4", frames_light, fps)
            cases.append(_run_variant(f"{tag}_光照突变[{start}-{end})", out, box, fps))

    return cases


def _run_variant(name: str, video: Path, box: dict[str, float], fps: float) -> dict[str, Any]:
    print(f"[case] {name} -> {video}", flush=True)
    entry = run_case(name, video, box, "balanced", fps)
    print(
        f"[done] {name} ok={entry.get('ok')} levels={entry.get('levels')} "
        f"reloc={entry.get('relocalization_count')} switch={entry.get('switch_count')} "
        f"fail={entry.get('failure_count')} wall={entry.get('wall_s')}s",
        flush=True,
    )
    return entry


def _level_totals(results: list[dict[str, Any]]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for entry in results:
        for level, count in (entry.get("levels") or {}).items():
            totals[level] = totals.get(level, 0) + int(count)
    return totals


def _level_hits(results: list[dict[str, Any]]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for entry in results:
        for level, count in (entry.get("levels") or {}).items():
            if int(count) > 0:
                hits.setdefault(level, []).append(f"{entry['case']}({count})")
    return hits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--which", choices=["all", "clip", "real"], default="all")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    results = build_cases(args.which)
    aggregate = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "python": sys.version.split()[0],
        "cv2": cv2.__version__,
        "numpy": np.__version__,
        "cases": results,
        "level_totals": _level_totals(results),
        "level_hits": _level_hits(results),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    target = Path(args.out) if args.out else REPORT_DIR / f"third_batch_verify_{stamp}.json"
    payload = json.dumps(aggregate, ensure_ascii=False, indent=2)
    target.write_text(payload, encoding="utf-8")
    (REPORT_DIR / "third_batch_verify_latest.json").write_text(payload, encoding="utf-8")
    print(f"[report] {target}")
    print(json.dumps({"level_totals": aggregate["level_totals"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

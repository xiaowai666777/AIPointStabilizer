"""合成真值验收：已知位移的抖动 + 遮挡 + 重出，检验锁点精度与七级策略通路。

用法（在项目根 D:\\AIPointStabilizer 下，用 .venv311 解释器）：

    .\\.venv311\\Scripts\\python.exe tests\\test_synthetic.py

流程：
1. 生成一段合成视频 cache/synthetic_truth.mp4：场景纹理固定，相机逐帧随机抖动，
   目标是一块高对比棋盘纹理（场景内位置固定），因此**每帧目标中心的真值完全已知**；
   第 OCCLUDED 帧区间用前景实色矩形完全盖住目标，模拟遮挡；
   区间结束后目标原样重出，用于验证「重定位接回」而不是被扔进失败区间。
2. 走真实产品链路 aips.pipeline.run_blocking 做跟踪 + 质量决策（不做任何桩替换）。
3. 从任务目录 tracks.npz 取主点逐帧坐标，与真值比较：
   - 可见区间（遮挡前 + 重出后）RMS 误差 / 最大误差 / 残余抖动（二阶差分 RMS）
   - 遮挡区间处理的合理性（是否停在最后可信位置附近、是否被标注）
   - 重出后是否接回（relocalize 或 keyframe 生效）
4. 打印并落盘真值报告 data/aips/reports/synthetic_truth.json，同时按阈值断言。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE = ROOT / "cache"
REPORTS = ROOT / "data" / "aips" / "reports"

WIDTH, HEIGHT = 640, 360
FPS = 30
FRAMES = 90
PAD = 48
BOX_W, BOX_H = 48, 40
BASE = (330.0, 190.0)      # 目标在场景中的固定位置（含 PAD 偏移）
OCCLUDE_FROM, OCCLUDE_TO = 30, 44   # [from, to] 闭区间，覆盖目标
RNG_SEED = 20261219


# --------------------------------------------------------------------------- #
# 1. 合成视频
# --------------------------------------------------------------------------- #
def _target_texture(rng: np.random.Generator) -> np.ndarray:
    """高对比棋盘 + 随机斑点，保证角点与特征丰富，便于 LK/SIFT 双路径都能锁住。"""
    tile = np.zeros((BOX_H, BOX_W, 3), dtype=np.uint8)
    cell = 8
    for y in range(0, BOX_H, cell):
        for x in range(0, BOX_W, cell):
            on = ((x // cell) + (y // cell)) % 2 == 0
            tile[y:y + cell, x:x + cell] = 235 if on else 20
    spot = rng.integers(0, 255, (BOX_H, BOX_W, 3), dtype=np.uint8)
    mask = rng.random((BOX_H, BOX_W)) < 0.28
    tile[mask] = spot[mask]
    return tile


def _scene(rng: np.random.Generator) -> np.ndarray:
    """背景场景画布（比画幅大 PAD，供相机抖动平移裁剪），内含目标纹理。"""
    h, w = HEIGHT + 2 * PAD, WIDTH + 2 * PAD
    canvas = rng.integers(70, 190, (h, w, 3), dtype=np.uint8)
    # 网格线，增加可跟踪的结构
    for y in range(0, h, 24):
        canvas[y:y + 1, :, :] = 30
    for x in range(0, w, 24):
        canvas[:, x:x + 1, :] = 30
    # 目标纹理画进场景固定位置
    cy, cx = int(BASE[1]), int(BASE[0])
    canvas[cy - BOX_H // 2:cy + BOX_H // 2, cx - BOX_W // 2:cx + BOX_W // 2] = _target_texture(rng)
    return canvas


def _camera_path(rng: np.random.Generator) -> np.ndarray:
    """相机位移（场景坐标 → 帧坐标的偏移），合成抖动：低频漂移 + 逐帧噪声。"""
    path = np.zeros((FRAMES, 2), dtype=np.float64)
    for t in range(FRAMES):
        slow_x = 6.0 * math.sin(2 * math.pi * t / 37.0)
        slow_y = 4.0 * math.sin(2 * math.pi * t / 23.0 + 1.1)
        jitter = rng.normal(0.0, 2.6, size=2)
        path[t, 0] = PAD + slow_x + jitter[0]
        path[t, 1] = PAD + slow_y + jitter[1]
    return path


def build_clip(path: Path) -> dict:
    import cv2

    rng = np.random.default_rng(RNG_SEED)
    canvas = _scene(rng)
    cam = _camera_path(rng)

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"无法创建合成视频：{path}")

    truth: list[list[float]] = []
    occluder = np.full((BOX_H + 14, BOX_W + 14, 3), 145, dtype=np.uint8)  # 前景实色块
    for t in range(FRAMES):
        ox, oy = int(round(cam[t, 0])), int(round(cam[t, 1]))
        frame = canvas[oy:oy + HEIGHT, ox:ox + WIDTH].copy()
        # 真值：场景坐标 BASE（含 PAD 偏移）减去相机偏移即帧内坐标
        gx = BASE[0] - cam[t, 0]
        gy = BASE[1] - cam[t, 1]
        truth.append([float(gx), float(gy)])
        if OCCLUDE_FROM <= t <= OCCLUDE_TO:
            y0 = int(round(gy)) - occluder.shape[0] // 2
            x0 = int(round(gx)) - occluder.shape[1] // 2
            fy0, fx0 = max(0, y0), max(0, x0)
            fy1 = min(HEIGHT, y0 + occluder.shape[0])
            fx1 = min(WIDTH, x0 + occluder.shape[1])
            if fy1 > fy0 and fx1 > fx0:
                frame[fy0:fy1, fx0:fx1] = occluder[
                    fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0
                ]
        writer.write(frame)
    writer.release()

    probe = subprocess.run(
        [str(ROOT / ".venv311" / "Scripts" / "python.exe"), "-c",
         "import cv2,sys;c=cv2.VideoCapture(sys.argv[1]);print(int(c.get(7)),int(c.get(3)),int(c.get(4)))", str(path)],
        capture_output=True, text=True,
    )
    return {
        "path": str(path),
        "frames": FRAMES,
        "fps": FPS,
        "size": [WIDTH, HEIGHT],
        "truth": truth,
        "occluded_range": [OCCLUDE_FROM, OCCLUDE_TO],
        "probe": probe.stdout.strip(),
        "bytes": path.stat().st_size,
    }


# --------------------------------------------------------------------------- #
# 2. 跑真实链路
# --------------------------------------------------------------------------- #
def run_pipeline(clip: dict, profile: str, timeout: float) -> dict:
    from aips import pipeline

    request = {
        "path": clip["path"],
        "box": {
            "x": clip["truth"][0][0] - BOX_W / 2,
            "y": clip["truth"][0][1] - BOX_H / 2,
            "w": BOX_W,
            "h": BOX_H,
        },
        "profile": profile,
        "border": "auto_zoom",
        "frame": 0,
    }
    snap = pipeline.run_blocking(request, timeout=timeout)
    return snap


def load_main_point(snap: dict) -> np.ndarray:
    tracks = Path(snap.get("tracks_path") or "")
    if not tracks.exists():
        raise RuntimeError(f"任务未产出 tracks.npz：{tracks}")
    z = np.load(tracks, allow_pickle=True)
    pts = np.asarray(z["points"], dtype=np.float64)[0]   # 主点 (T, 2)
    conf = np.asarray(z["confidence"], dtype=np.float64)[0]
    visible = np.asarray(z["visible"], dtype=bool)[0]
    z.close()
    return np.stack([pts[:, 0], pts[:, 1], conf, visible.astype(np.float64)], axis=1)


# --------------------------------------------------------------------------- #
# 3. 真值比对
# --------------------------------------------------------------------------- #
def evaluate(clip: dict, track: np.ndarray, snap: dict) -> dict:
    truth = np.asarray(clip["truth"], dtype=np.float64)
    est = track[:, :2]
    conf = track[:, 2]
    visible = track[:, 3] > 0.5
    frames = min(len(truth), len(est))
    err = np.linalg.norm(est[:frames] - truth[:frames], axis=1)

    oc_f, oc_t = clip["occluded_range"]
    visible_mask = np.ones(frames, dtype=bool)
    visible_mask[oc_f:oc_t + 1] = False
    valid = visible_mask & visible[:frames] & np.all(np.isfinite(est[:frames]), axis=1)

    def stats(values: np.ndarray) -> dict:
        if not values.size:
            return {"count": 0}
        return {
            "count": int(values.size),
            "rms": round(float(np.sqrt(np.mean(values ** 2))), 3),
            "mean": round(float(np.mean(values)), 3),
            "max": round(float(np.max(values)), 3),
            "p95": round(float(np.percentile(values, 95)), 3),
        }

    body = slice(0, oc_f)
    after = slice(oc_t + 1, frames)

    # 残余抖动：跟踪轨迹二阶差分（无抖动时为 0），与真值二阶差分对比
    def jitter(series: np.ndarray) -> float:
        if len(series) < 3:
            return 0.0
        d2 = np.diff(series, n=2, axis=0)
        return float(np.sqrt(np.mean(np.sum(d2 ** 2, axis=1))))

    est_jit = jitter(est[:oc_f])
    truth_jit = jitter(truth[:oc_f])

    qc = (snap.get("stats") or {}).get("quality_control") or {}
    levels = qc.get("levels") or {}
    level_counts = {k: (v.get("count") if isinstance(v, dict) else v) for k, v in levels.items()}
    relocs = qc.get("relocalizations") or []
    switches = qc.get("switch_events") or []
    keyframes = qc.get("keyframes") or []
    failure = qc.get("failure_intervals") or []
    occlusion = qc.get("occlusion_intervals") or []

    # 遮挡结束后 10 帧内是否恢复（误差回到 4px 内）——检验「重出接回」
    recover_frame = None
    for t in range(oc_t + 1, min(oc_t + 12, frames)):
        if np.isfinite(err[t]) and err[t] <= 4.0:
            recover_frame = t - oc_t
            break

    # 遮挡区间内估计点应停滞在最后可信位置附近，而不是乱飞
    anchor = truth[oc_f - 1]
    during = est[oc_f:oc_t + 1]
    during_span = float(np.max(np.linalg.norm(during - anchor, axis=1))) if len(during) else 0.0

    return {
        "frames": frames,
        "err_visible_all": stats(err[valid]),
        "err_before_occlusion": stats(err[body]),
        "err_after_occlusion": stats(err[after]),
        "err_occlusion": stats(err[oc_f:oc_t + 1]),
        "jitter_est_px": round(est_jit, 3),
        "jitter_truth_px": round(truth_jit, 3),
        "jitter_ratio": round(est_jit / truth_jit, 3) if truth_jit > 1e-9 else None,
        "detected_visible_ratio": round(float(np.mean(visible[:frames])), 3),
        "recover_after_occlusion_frames": recover_frame,
        "occlusion_drift_max_px": round(during_span, 3),
        "level_counts": level_counts,
        "relocalizations": len(relocs),
        "switches": len(switches),
        "keyframes": len(keyframes),
        "occlusion_intervals": occlusion,
        "failure_intervals": failure,
        "warnings": qc.get("warnings") or [],
        "confidence_mean": (qc.get("stats") or {}).get("mean_confidence"),
        "confidence_min": (qc.get("stats") or {}).get("min_confidence"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="合成真值验收")
    ap.add_argument("--profile", default="quick")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--skip-video", action="store_true")
    args = ap.parse_args()

    clip_path = CACHE / "synthetic_truth.mp4"
    if args.skip_video and clip_path.exists():
        meta_path = CACHE / "synthetic_truth_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        clip = meta
    else:
        print("[1/3] 生成合成真值视频 ...")
        clip = build_clip(clip_path)
        (CACHE / "synthetic_truth_meta.json").write_text(
            json.dumps({k: v for k, v in clip.items() if k != "truth"}, ensure_ascii=False, indent=1),
            encoding="utf-8",
        )
        (CACHE / "synthetic_truth_gt.json").write_text(
            json.dumps(clip["truth"]), encoding="utf-8"
        )
        if args.skip_video:
            return 0

    print(f"      视频 {clip['path']} · {clip['bytes']} B · 探得 {clip.get('probe')}")

    print(f"[2/3] 跑真实链路（profile={args.profile}）...")
    snap = run_pipeline(clip, args.profile, args.timeout)
    print(f"      任务 {snap.get('job_id')} 状态 {snap.get('status')} 耗时 {(snap.get('elapsed') or {}).get('total')}s")
    if snap.get("status") != "done":
        print(f"      失败原因：{snap.get('error')}")
        return 1

    track = load_main_point(snap)
    print("[3/3] 与真值比较 ...")
    report = evaluate(clip, track, snap)
    report["clip"] = {k: v for k, v in clip.items() if k != "truth"}
    report["job_id"] = snap.get("job_id")
    report["profile"] = args.profile
    report["output"] = snap.get("output")
    report["elapsed"] = snap.get("elapsed")

    REPORTS.mkdir(parents=True, exist_ok=True)
    target = REPORTS / "synthetic_truth.json"
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"\n报告已写入 {target}")

    checks = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("  [PASS] " if ok else "  [FAIL] ") + name + " — " + detail)

    e_vis = report["err_visible_all"]
    check("可见区间 RMS 误差 ≤ 3px", e_vis.get("rms", 99) <= 3.0, f"RMS={e_vis.get('rms')}px max={e_vis.get('max')}px")
    check("遮挡前 RMS 误差 ≤ 3px", report["err_before_occlusion"].get("rms", 99) <= 3.0,
          f"RMS={report['err_before_occlusion'].get('rms')}px")
    check("残余抖动不超过真值 1.2 倍", (report["jitter_ratio"] or 99) <= 1.2,
          f"est={report['jitter_est_px']}px truth={report['jitter_truth_px']}px ratio={report['jitter_ratio']}")
    check("遮挡后 12 帧内接回", report["recover_after_occlusion_frames"] is not None,
          f"接回用时={report['recover_after_occlusion_frames']} 帧")
    check("遮挡期间不漂移（≤ 6px）", report["occlusion_drift_max_px"] <= 6.0,
          f"最大偏移={report['occlusion_drift_max_px']}px")

    summary = {
        "total": len(checks),
        "passed": sum(1 for c in checks if c["ok"]),
        "checks": checks,
    }
    report["checks"] = summary
    target.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n验收结果 {summary['passed']}/{summary['total']}")
    return 0 if summary["passed"] == summary["total"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

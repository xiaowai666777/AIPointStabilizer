"""aips 主线端到端验收。

产品入口是 scripts/start_aips.py（拉起 aips.api:app），冒烟脚本只覆盖到 preflight。
本验收补齐"能不能出片"的硬证据：

  Phase A  进程内跑完一次完整闭环（跟踪→质量→求解→渲染→预览），校验成片与指标；
  Phase B  同进程内起 uvicorn 线程，用真实 HTTP 校验 jobs / download / report / preview 路由。

全流程单进程完成（uvicorn 跑在线程里），不 fork 子进程，避免 Windows 管道挂起。
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\AIPointStabilizer")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VIDEO = Path(r"C:\Users\24596\Desktop\6月27日.mp4")
PORT = 2813
BASE = f"http://127.0.0.1:{PORT}"

failures: list[str] = []
t0 = time.time()


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("[PASS] " if cond else "[FAIL] ") + name + ("" if cond else f"  <- {detail}"), flush=True)
    if not cond:
        failures.append(name)


def probe(path: Path) -> dict:
    import av
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        aus = list(c.streams.audio)
        return {
            "width": vs.codec_context.width,
            "height": vs.codec_context.height,
            "duration": round(float(c.duration or 0) / 1e6, 2),
            "vcodec": vs.codec_context.name,
            "audio": [a.codec_context.name for a in aus],
            "sample_rate": aus[0].codec_context.sample_rate if aus else None,
            "nb_frames": vs.frames,
        }


def http_get(path: str, timeout: int = 120):
    req = urllib.request.Request(BASE + path, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def http_json(path: str, timeout: int = 120) -> dict:
    status, blob = http_get(path, timeout=timeout)
    return json.loads(blob.decode() or "{}")


def main() -> int:
    from aips import pipeline
    from aips.api import app

    snap = None
    job_id = None
    source: dict = {}

    # ---------------- Phase A：进程内跑完整闭环 ----------------
    print("== Phase A 进程内完整闭环 ==", flush=True)
    if not VIDEO.exists():
        check("测试视频存在", False, str(VIDEO))
        return 1
    source = probe(VIDEO)
    print(f"   源片 {source['width']}x{source['height']} {source['duration']}s "
          f"音轨={source['audio']}", flush=True)

    request = {
        "path": str(VIDEO),
        "profile": "balanced",
        "mode": "LOCAL_ONLY",
        "at_seconds": 0.0,
        "border": "auto_zoom",
        "points": [{"x": source["width"] / 2.0, "y": source["height"] / 2.0}],
    }
    try:
        snap = pipeline.run_blocking(request, timeout=1200)
    except Exception as exc:  # noqa: BLE001
        check("闭环执行无异常", False, f"{type(exc).__name__}: {exc}")
        print(f"\nFAILURES={len(failures)}", flush=True)
        return 1
    job_id = snap.get("job_id")
    print(f"   用时 {time.time() - t0:.1f}s, elapsed={json.dumps(snap.get('elapsed'), ensure_ascii=False)}", flush=True)

    check("闭环状态 done", snap.get("status") == "done", f"{snap.get('status')} / {snap.get('error')}")
    check("终态阶段 preview", snap.get("stage") == "preview", str(snap.get("stage")))
    check("进度 100%", float(snap.get("progress") or 0) >= 0.999, str(snap.get("progress")))

    out = snap.get("output") or {}
    out_path = Path(str(out.get("path"))) if out.get("path") else None
    check("成片已落盘", bool(out_path) and out_path.exists() and out_path.stat().st_size > 0, str(out_path))
    if out_path and out_path.exists():
        meta = probe(out_path)
        print("   成片 =", json.dumps(meta, ensure_ascii=False), flush=True)
        check("分辨率与源片一致", (meta["width"], meta["height"]) == (source["width"], source["height"]),
              f"{meta['width']}x{meta['height']} vs {source['width']}x{source['height']}")
        check("时长与源片一致（±0.5s）", abs(meta["duration"] - source["duration"]) < 0.5,
              f"{meta['duration']} vs {source['duration']}")
        check("音轨保留", bool(meta["audio"]) == bool(source["audio"]),
              f"{meta['audio']} vs {source['audio']}")
        check("编码可用", meta["vcodec"] in ("h264", "hevc"), meta["vcodec"])

    metrics = snap.get("metrics") or {}
    print("   metrics =", json.dumps(metrics, ensure_ascii=False)[:600], flush=True)
    check("产出质量指标", bool(metrics), str(list(metrics.keys()))[:150])
    check("指标含质量复核", "quality_control" in metrics, str(list(metrics.keys()))[:150])

    shake = metrics.get("shake") or {}
    check("指标含抖动量化", bool(shake) and "verdict" in shake, str(shake)[:200])
    if "verdict" in shake:
        print("   抖动结论 =", shake["verdict"], flush=True)
        print(f"   抖动综合降幅 = {shake['improvement']['combined_pct']}%  "
              f"稳定分 {shake['stability_score']['source']} -> {shake['stability_score']['output']}", flush=True)
        print("   跳变处 =", shake.get("jump_count"), flush=True)

    repair = (snap.get("stats") or {}).get("trajectory_repair") or {}
    check("轨迹净化已执行", "patched" in repair, str(repair)[:200])
    print(f"   轨迹突跳修正帧数 = {repair.get('patched')}", flush=True)

    target_path = (snap.get("stats") or {}).get("target_path") or {}
    check("目标路径平滑自适应已决策",
          "enabled" in target_path and "source" in target_path, str(target_path)[:200])
    print(f"   目标路径平滑 = {target_path.get('smoothing_s')}s（{target_path.get('source')}："
          f"{target_path.get('reason')}）", flush=True)

    previews = snap.get("previews") or []
    check("有预览帧", len(previews) >= 1, str(previews)[:150])
    check("预览图文件存在",
          all(Path(p["path"]).exists() for p in previews if p.get("path")), str(previews)[:150])

    report_path = snap.get("report_path")
    check("报告文件存在", bool(report_path) and Path(report_path).exists(), str(report_path))
    if report_path and Path(report_path).exists():
        rep_txt = Path(report_path).read_text(encoding="utf-8", errors="replace")
        print(f"   报告 {Path(report_path).name} {len(rep_txt)} 字符", flush=True)
        check("报告含关键结论", any(k in rep_txt for k in ("覆盖率", "confidence", "coverage", "渲染", "render")),
              rep_txt[:200])

    job_json = Path(ROOT / "work" / "aips" / "jobs" / str(job_id) / "job.json")
    check("任务快照可回看", job_json.exists() and job_json.stat().st_size > 1000, str(job_json))

    conf = snap.get("confidence_curve") or []
    check("置信度曲线非空", len(conf) > 0, str(len(conf)))
    if conf:
        print(f"   置信度样本 {conf[:3]}", flush=True)

    # ---------------- Phase B：真实 HTTP 路由 ----------------
    print("\n== Phase B 真实 HTTP 路由 ==", flush=True)
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=PORT, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    ready = False
    for _ in range(60):
        time.sleep(0.3)
        try:
            if http_get("/api/health", timeout=3)[0] == 200:
                ready = True
                break
        except Exception:  # noqa: BLE001
            continue
    check("HTTP 服务就绪", ready)
    try:
        if ready:
            h = http_json("/api/health")
            check("健康检查带版本", h.get("ok") is True and bool(h.get("version")), str(h)[:150])

            status, blob = http_get(f"/api/v1/jobs/{job_id}/download", timeout=180)
            check("下载路由体积一致",
                  status == 200 and out_path is not None and len(blob) == out_path.stat().st_size,
                  f"{status} {len(blob)} vs {out_path.stat().st_size if out_path else 'NA'}")

            status, blob = http_get(f"/api/v1/jobs/{job_id}/video", timeout=180)
            check("在线播放路由 200", status == 200 and len(blob) > 10000, str(status))

            rep = http_json(f"/api/v1/jobs/{job_id}/report")
            body = rep.get("report") or {}
            print("   报告接口字段 =", list(rep.keys()), "| report 键 =", list(body.keys())[:12], flush=True)
            check("报告路由返回报告全文",
                  isinstance(body, dict) and len(body) >= 3 and bool(rep.get("path")),
                  str(list(body.keys()))[:150])

            if previews:
                name = previews[0]["name"]
                status, blob = http_get(f"/api/v1/jobs/{job_id}/preview/{name}", timeout=60)
                check("预览图路由 200", status == 200 and len(blob) > 1000, f"{status} {len(blob)}")

            jobs = http_json("/api/v1/jobs")
            check("任务列表可查", bool(jobs.get("jobs")), str(jobs)[:150])

            one = http_json(f"/api/v1/jobs/{job_id}")
            one_job = one.get("job") or {}
            check("任务详情可查",
                  one_job.get("job_id") == job_id and one_job.get("status") == "done",
                  f"{one_job.get('job_id')} {one_job.get('status')}")

            try:
                status, blob = http_get(f"/api/v1/jobs/{job_id}/preview/evil.jpg", timeout=30)
                check("非法预览名被拒", status == 404, str(status))
            except urllib.error.HTTPError as exc:
                check("非法预览名被拒", exc.code == 404, str(exc.code))
    finally:
        server.should_exit = True
        th.join(timeout=15)

    print(f"\nFAILURES={len(failures)}  总用时 {time.time() - t0:.1f}s", flush=True)
    for f in failures:
        print(" -", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

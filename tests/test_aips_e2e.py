"""aips 主线端到端验收：真跑一次 跟踪→求解→渲染→预览→报告。

这是产品真实入口（scripts/start_aips.py 启动的就是 aips.api:app），
冒烟只覆盖到 preflight，本脚本负责补齐"能不能出片"的硬证据。
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\AIPointStabilizer")
PY = ROOT / ".venv311" / "Scripts" / "python.exe"
VIDEO = Path(r"C:\Users\24596\Desktop\6月27日.mp4")
PORT = 2813
BASE = f"http://127.0.0.1:{PORT}"

failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("[PASS] " if cond else "[FAIL] ") + name + ("" if cond else f"  <- {detail}"), flush=True)
    if not cond:
        failures.append(name)


def http(path: str, body: dict | None = None, raw: bool = False, timeout: int = 900):
    req = urllib.request.Request(BASE + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={} if body is None else {"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            return resp.status, (data if raw else json.loads(data.decode() or "{}"))
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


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
        }


def main() -> int:
    srv_log = ROOT / "temp" / "aips_server.log"
    log_fh = open(srv_log, "w", encoding="utf-8", errors="replace")
    srv = subprocess.Popen([str(PY), "-m", "uvicorn", "aips.api:app", "--host", "127.0.0.1",
                            "--port", str(PORT), "--log-level", "warning"],
                           cwd=str(ROOT), stdout=log_fh, stderr=subprocess.STDOUT, text=True)
    try:
        ready = False
        for _ in range(80):
            time.sleep(0.5)
            try:
                if http("/api/health", timeout=3)[0] == 200:
                    ready = True
                    break
            except Exception:  # noqa: BLE001
                continue
        check("服务就绪", ready)
        if not ready:
            return 1

        code, pf = http("/api/v1/preflight", {"path": str(VIDEO), "profile": "balanced",
                                             "mode": "LOCAL_ONLY", "at_seconds": 0.0})
        check("预检 200", code == 200, str(pf)[:200])
        vw, vh = pf["video"]["width"], pf["video"]["height"]
        print(f"   源片 {vw}x{vh}, 档位 {pf['profile']['label']}, 有效模式 {pf['effective_mode']}")

        body = {"path": str(VIDEO), "profile": "balanced", "mode": "LOCAL_ONLY",
                "at_seconds": 0.0, "border": "auto_zoom",
                "points": [{"x": vw / 2.0, "y": vh / 2.0}]}
        t0 = time.time()
        code, job = http("/api/v1/jobs/track", body)
        check("提交跟踪任务 200", code == 200, str(job)[:300])
        job_id = job.get("job_id") or (job.get("job") or {}).get("job_id")
        check("返回 job_id", bool(job_id), str(job)[:200])

        stages: list[str] = []
        snap = {}
        deadline = time.time() + 1500
        while time.time() < deadline:
            _, snap = http(f"/api/v1/jobs/{job_id}")
            st = snap.get("stage")
            if st and (not stages or stages[-1] != st):
                stages.append(st)
                print(f"   [{time.time() - t0:6.1f}s] stage={st} progress={snap.get('progress')} {snap.get('message') or ''}")
            if snap.get("status") in ("done", "failed", "cancelled"):
                break
            time.sleep(1.5)

        print("   stage 序列 =", " -> ".join(stages))
        check("任务状态 done", snap.get("status") == "done", f"{snap.get('status')} {snap.get('error')}")
        check("六阶段全走完",
              all(s in stages for s in ("project", "track", "quality", "solve", "render", "preview")),
              str(stages))

        out = snap.get("output") or {}
        out_path = out.get("path")
        check("output 有路径", bool(out_path), str(out)[:200])
        check("成片落盘非空", bool(out_path) and Path(out_path).exists() and Path(out_path).stat().st_size > 0,
              str(out_path))

        metrics = snap.get("metrics") or {}
        print("   metrics =", json.dumps(metrics, ensure_ascii=False)[:500])
        check("带质量指标", bool(metrics), str(list(metrics.keys()))[:200])
        previews = snap.get("previews") or []
        check("有预览图", len(previews) >= 1, str(previews)[:200])
        check("有报告文件", bool(snap.get("report_path")) and Path(snap["report_path"]).exists(),
              str(snap.get("report_path")))

        if out_path and Path(out_path).exists():
            meta = probe(Path(out_path))
            print("   成片 =", json.dumps(meta, ensure_ascii=False))
            check("成片分辨率等于源片", (meta["width"], meta["height"]) == (vw, vh),
                  f"{meta['width']}x{meta['height']} vs {vw}x{vh}")
            check("成片时长≈源片", abs(meta["duration"] - float(pf["video"]["duration_s"])) < 0.5,
                  f"{meta['duration']} vs {pf['video']['duration_s']}")
            check("成片保留音轨", bool(meta["audio"]), "无音频流")
            check("成片编码可用", meta["vcodec"] in ("h264", "hevc"), meta["vcodec"])

            code, blob = http(f"/api/v1/jobs/{job_id}/download", raw=True)
            check("下载接口体积一致", code == 200 and len(blob) == Path(out_path).stat().st_size,
                  f"{code} {len(blob) if isinstance(blob, bytes) else blob}")

        code, rep = http(f"/api/v1/jobs/{job_id}/report")
        check("报告接口 200", code == 200, str(rep)[:150])
        if code == 200:
            keys = list(rep.keys())
            print("   报告字段 =", keys)
            check("报告含指标或结论", any(k in rep for k in ("metrics", "summary", "quality", "plan")), str(keys))

        code, pv = http(f"/api/v1/jobs/{job_id}/preview/{previews[0]['name']}", raw=True, timeout=60) if previews else (0, b"")
        check("预览图接口 200", code == 200 and isinstance(pv, bytes) and len(pv) > 1000,
              f"{code} {type(pv).__name__}")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv.kill()
            srv.wait(timeout=10)
        log_fh.close()
        log = srv_log.read_text(encoding="utf-8", errors="replace") if srv_log.exists() else ""
        if "Traceback" in log:
            print("--- server log tail ---", flush=True)
            print(log[-3000:], flush=True)

    print(f"\nFAILURES={len(failures)}")
    for f in failures:
        print(" -", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

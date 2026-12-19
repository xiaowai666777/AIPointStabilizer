"""端到端闭环验证：导入 → 起始帧点击 → 跟踪 → 预览 → 导出。

用法：python tests/test_pipeline_e2e.py [视频路径]
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv311" / "Scripts" / "python.exe"
PORT = 7898
BASE = f"http://127.0.0.1:{PORT}"
VIDEO = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\24596\Desktop\6月27日.mp4"


def call(method: str, path: str, payload: dict | None = None, timeout: float = 600.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, json.loads(res.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(body)
        except Exception:  # noqa: BLE001
            return exc.code, {"raw": body}


def wait_task(kind: str, task_id: str, limit_s: float = 1800.0) -> dict:
    end = time.time() + limit_s
    last = ""
    while time.time() < end:
        code, data = call("GET", f"/api/{kind}/{task_id}", timeout=60.0)
        if code != 200:
            raise RuntimeError(f"查询任务失败 {code} {data}")
        cur = f"{data.get('status')} {data.get('stage')} {data.get('progress')}"
        if cur != last:
            print(f"    ... {cur} {data.get('message') or ''}")
            last = cur
        if data.get("status") in ("done", "failed", "cancelled"):
            return data
        time.sleep(0.8)
    raise TimeoutError(f"{kind} 任务超时")


def main() -> int:
    video = Path(VIDEO)
    if not video.is_file():
        print(f"[FAIL] 测试视频不存在：{video}")
        return 1
    proc = subprocess.Popen(
        [str(PY), "-m", "backend.main", "--port", str(PORT), "--no-browser"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    failures: list[str] = []
    try:
        for _ in range(120):
            try:
                if call("GET", "/api/health", timeout=5.0)[0] == 200:
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.4)
        else:
            print("[FAIL] 服务未就绪")
            return 1

        print("[1] 导入视频")
        code, info = call("POST", "/api/video/import", {"path": str(video), "at_seconds": 0.0})
        if code != 200:
            print(f"[FAIL] 导入失败 {code} {info}")
            return 1
        vid = info["video_id"]
        print(f"    video_id={vid} {info['width']}x{info['height']} fps={info['fps']} frames={info['frame_count']} "
              f"proxy={info.get('proxy_short_side')} scale={info.get('proxy_scale')} audio={info.get('has_audio')}")

        print("[2] 取起始帧")
        code, frame = call("GET", f"/api/video/frame?video_id={vid}&frame=0&max_width=720")
        if code != 200:
            print(f"[FAIL] 取帧失败 {code} {frame}")
            return 1
        b64 = frame.get("jpeg_b64") or ""
        print(f"    frame_jpeg_bytes≈{len(b64) * 3 // 4} proxy_scale={frame.get('scale')}")

        px = float(info["width"]) * 0.5
        py = float(info["height"]) * 0.5
        scale = float(info.get("proxy_scale") or 1.0)
        point = {"x": round(px * scale, 2), "y": round(py * scale, 2)}
        print(f"[3] 启动跟踪 点在代理坐标 {point}")
        code, started = call("POST", "/api/tracking/start", {
            "video_id": vid, "point": point, "frame": 0, "at_seconds": 0.0,
            "profile": "balanced", "service_mode": "LOCAL_ONLY", "aux_points": 0,
        })
        if code != 200:
            print(f"[FAIL] 启动跟踪失败 {code} {started}")
            return 1
        job_id = started["job_id"]
        res = wait_task("tracking", job_id)
        if res.get("status") != "done":
            failures.append(f"跟踪失败：{res.get('error')}")
            print(f"[FAIL] 跟踪 {res.get('status')} {res.get('error')}")
        else:
            print(f"[OK] 跟踪完成 progress={res.get('progress')} warnings={res.get('warnings')}")

        code, summ = call("GET", f"/api/tracking/{job_id}/summary")
        if code == 200:
            stats = summ.get("stats") or {}
            print(f"    stats.tracking={json.dumps(stats.get('tracking', {}), ensure_ascii=False)[:220]}")
            plan = stats.get("plan") or summ.get("plan") or {}
            print(f"    plan={json.dumps(plan, ensure_ascii=False)[:220]}")
        else:
            failures.append(f"summary 失败 {code}")

        print("[4] 预览帧")
        code, prev = call("POST", "/api/export/preview", {"job_id": job_id, "frame": 10, "side": "both"})
        if code != 200:
            failures.append(f"预览失败 {code} {prev}")
            print(f"[FAIL] 预览 {code} {prev}")
        else:
            print(f"[OK] 预览 src={len(prev.get('source_jpeg_b64') or '')} dst={len(prev.get('stabilized_jpeg_b64') or '')}")

        print("[5] 导出原分辨率")
        code, exp = call("POST", "/api/export/", {"job_id": job_id, "codec": "auto", "keep_audio": True})
        if code != 200:
            failures.append(f"导出提交失败 {code} {exp}")
            print(f"[FAIL] 导出提交 {code} {exp}")
        else:
            eid = exp["export_id"]
            print(f"    export_id={eid} -> {exp.get('path')}")
            out = wait_task("export", eid)
            if out.get("status") != "done":
                failures.append(f"导出失败：{out.get('error')}")
                print(f"[FAIL] 导出 {out.get('status')} {out.get('error')}")
            else:
                r = out.get("result") or {}
                p = Path(r.get("path") or "")
                ok = p.is_file() and p.stat().st_size > 0
                print(f"[{'OK' if ok else 'FAIL'}] 成片 {p} size_mb={r.get('size_mb')} "
                      f"{r.get('width')}x{r.get('height')} dur={r.get('duration_s')} audio={r.get('audio')}")
                if not ok:
                    failures.append("成片文件缺失")
                code2, rep = call("GET", f"/api/export/{eid}/report")
                if code2 == 200:
                    print(f"    report.audio={json.dumps(rep.get('audio'), ensure_ascii=False)} "
                          f"stream_has_audio={(rep.get('stream') or {}).get('has_audio')}")
    finally:
        proc.terminate()
        try:
            log = proc.communicate(timeout=15)[0]
        except Exception:  # noqa: BLE001
            proc.kill()
            log = ""
        tail = [ln for ln in (log or "").strip().splitlines() if ln.strip()][-15:]
        if tail:
            print("--- server log tail ---")
            for ln in tail:
                print(ln)
    print("FAILURES=", len(failures))
    for f in failures:
        print("  -", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

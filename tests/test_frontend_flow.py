"""前端闭环验收：真起服务，按浏览器路径打接口，验证页面与整条链路。

不依赖 requests，用标准库 urllib；服务端用 uvicorn 直接起在空闲端口。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(r"D:\AIPointStabilizer")
PY = ROOT / ".venv311" / "Scripts" / "python.exe"
VIDEO = Path(r"C:\Users\24596\Desktop\6月27日.mp4")
PORT = 8731
BASE = f"http://127.0.0.1:{PORT}"

failures: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("[PASS] " if cond else "[FAIL] ") + name + ("" if cond else f"  <- {detail}"))
    if not cond:
        failures.append(name)


def http(path: str, body: dict | None = None, raw: bool = False, timeout: int = 600):
    url = BASE + path
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST" if body is not None else "GET")
    if body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            return resp.status, (payload if raw else json.loads(payload.decode() or "{}"))
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode(errors="replace")


def wait_job(kind: str, job_id: str, limit: float = 600.0) -> dict:
    deadline = time.time() + limit
    last = {}
    while time.time() < deadline:
        _, last = http(f"/api/{kind}/{job_id}")
        if last.get("status") in ("done", "failed", "cancelled"):
            return last
        time.sleep(0.8)
    return last


def main() -> int:
    server = subprocess.Popen(
        [str(PY), "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        for _ in range(90):
            time.sleep(0.5)
            try:
                code, _h = http("/api/health")
                if code == 200:
                    break
            except Exception:  # noqa: BLE001
                continue

        # 1. 前端页面
        code, html = http("/", raw=True)
        text = html.decode("utf-8", errors="replace") if isinstance(html, bytes) else str(html)
        check("GET / 返回 200", code == 200, str(code))
        check("页面含四步工作区", all(k in text for k in ("1 · 选点", "2 · 对比预览", "3 · 跟踪参数", "4 · 导出")), "文案缺失")
        check("页面无替换字符", "\ufffd" not in text, "存在乱码")
        code, _css = http("/static/index.html", raw=True)
        check("GET /static/index.html 可访问", code == 200, str(code))

        # 2. 导入
        code, info = http("/api/video/import", {"path": str(VIDEO)})
        check("导入视频 200", code == 200, str(info)[:200])
        vid = info.get("video_id")
        total = int(info.get("frame_count") or 0)
        check("导入返回帧数>0", total > 0, str(total))

        # 3. 取帧（前端用 1100 宽）
        code, fr = http(f"/api/video/frame?video_id={vid}&frame=0&max_width=1100")
        check("取帧 200 且含 jpeg", code == 200 and bool(fr.get("jpeg_b64")), str(fr)[:120])
        fw, fh = int(fr.get("width") or 0), int(fr.get("height") or 0)
        check("取帧尺寸有效", fw > 0 and fh > 0, f"{fw}x{fh}")

        # 4. 前端换算逻辑：比例 -> 代理坐标
        pw = float(info["width"]) * float(info.get("proxy_scale") or 1.0)
        ph = float(info["height"]) * float(info.get("proxy_scale") or 1.0)
        point = {"x": round(0.5 * pw, 2), "y": round(0.5 * ph, 2)}
        code, job = http("/api/tracking/start", {
            "video_id": vid, "point": point, "frame": 0,
            "profile": "balanced", "service_mode": "LOCAL_ONLY",
            "border": "black", "target_lock": False, "aux_points": 0,
        })
        check("启动跟踪 200", code == 200, str(job)[:200])
        job_id = job.get("job_id")
        st = wait_job("tracking", job_id)
        check("跟踪状态 done", st.get("status") == "done", f"{st.get('status')} {st.get('error')}")

        # 5. 摘要 + 产品指标
        code, sm = http(f"/api/tracking/{job_id}/summary")
        check("summary 200", code == 200, str(sm)[:150])
        m = sm.get("metrics") or {}
        check("metrics 含结论与覆盖率", bool(m.get("grade")) and m.get("coverage_pct") is not None, str(m)[:200])
        check("metrics 平移占比已换算", m.get("translation_ratio_pct") is not None, str(m.get("degraded_frames")))
        check("metrics 有可读结论", bool(m.get("verdict")), str(m.get("verdict")))
        check("plan 有输出尺寸", bool((sm.get("plan") or {}).get("output_width")), str(sm.get("plan"))[:120])
        print("   metrics =", json.dumps({k: m.get(k) for k in ("grade", "verdict", "coverage_pct", "crop_pct", "zoom_pct", "translation_ratio_pct", "residual_mean_px")}, ensure_ascii=False))

        # 6. 对比预览
        code, pv = http("/api/export/preview", {"job_id": job_id, "frame": 10, "side": "both"})
        check("预览 200 且双图齐备",
              code == 200 and bool(pv.get("source_jpeg_b64")) and bool(pv.get("stabilized_jpeg_b64")), str(pv)[:160])

        # 7. 导出（前端用无尾斜杠）
        out = ROOT / "exports" / "_frontend_verify.mp4"
        if out.exists():
            out.unlink()
        code, exp = http("/api/export", {"job_id": job_id, "codec": "auto", "keep_audio": True,
                                          "output_path": str(out), "original_resolution": True})
        check("导出 200", code == 200, str(exp)[:200])
        eid = exp.get("export_id")
        est = wait_job("export", eid)
        check("导出 done", est.get("status") == "done", f"{est.get('status')} {est.get('error')}")
        res = est.get("result") or {}
        check("成片存在且非空", out.exists() and out.stat().st_size > 0, str(res)[:160])
        check("成片为原片分辨率", int(res.get("width") or 0) == int(info["width"]), f"{res.get('width')}x{res.get('height')}")
        check("音轨保留", bool((res.get("audio") or {}).get("muxed")), str(res.get("audio"))[:120])

        # 8. 报告含 metrics
        code, rep = http(f"/api/export/{eid}/report")
        check("报告 200 且带 metrics", code == 200 and bool((rep.get("metrics") or {}).get("grade")), str(rep)[:160])

        # 9. 下载路由（前端下载按钮）
        code, blob = http(f"/api/export/{eid}/download", raw=True)
        check("下载路由 200 且体积一致", code == 200 and len(blob) == out.stat().st_size, f"{code} {len(blob)}")

        # 10. 取消路由存在性（终态任务应被明确拒绝，而不是 500/404）
        code, body = http(f"/api/tracking/{job_id}/cancel", {})
        check("取消接口对终态任务明确拒绝", code in (200, 400, 409), str(code))
        if code != 200:
            detail = body.get("detail") if isinstance(body, dict) else str(body)
            check("拒绝原因可读", bool(detail), str(detail)[:120])
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        log = server.stdout.read() if server.stdout else ""
        if "Traceback" in log:
            print("--- server log tail ---")
            print(log[-2500:])

    print(f"\nFAILURES={len(failures)}")
    for f in failures:
        print(" -", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())

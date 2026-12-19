"""用真实浏览器（Edge headless + CDP）跑通 V1.1 前端交互全链路，并截图留证。

只做验证，不改任何产品代码。产出 temp/ui_flow_result.png。

交互按现版 aips/ui/index.html 重写，并拆成多次 evaluate，避免长等待静默：
  1) 挂错误钩子 + 导入视频(btnProbe) + 取帧(btnFrame) + 框选拖拽(box) + 点选(point)
  2) 提交任务(btnStart)
  3) 分片轮询页面自身 poll 的进度，直到第 4 步出现/进度到 100%
  4) 收集结果区、质量报告、补偿策略行、回放按钮状态
"""
from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from websockets.sync.client import connect

ROOT = Path(r"D:\AIPointStabilizer")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TEMP = ROOT / "temp"
TEMP.mkdir(exist_ok=True)

EDGE_CANDIDATES = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]
APP_PORT = 8732
APP = f"http://127.0.0.1:{APP_PORT}/"
CDP = "http://127.0.0.1:9222"
VIDEO = r"C:\Users\24596\Desktop\6月27日.mp4"

JS_PREP = """
(async () => {
  window.__st = { errs: [], cerr: [] };
  window.addEventListener('error', e => window.__st.errs.push(String(e.message)));
  window.addEventListener('unhandledrejection', e => window.__st.errs.push('rejection: ' + String(e.reason)));
  const _ce = console.error;
  console.error = function(){
    window.__st.cerr.push(Array.from(arguments).map(x => String(x)).join(' ').slice(0, 200));
    return _ce.apply(console, arguments);
  };
  window.__wait = ms => new Promise(r => setTimeout(r, ms));
  window.__txt = el => (el ? (el.innerText || el.textContent || '') : '').replace(/\\s+/g, ' ').trim();
  const $ = id => document.getElementById(id);
  const wait = window.__wait, txt = window.__txt;
  const out = { fns: {}, steps: {} };

  out.fns = {
    renderResult: typeof renderResult, renderPreview: typeof renderPreview,
    poll: typeof poll, startJob: typeof startJob,
    probeVideo: typeof probeVideo, refreshFrame: typeof refreshFrame
  };

  // 1. 导入视频
  $('videoPath').value = __VIDEO__;
  $('btnProbe').click();
  let ok = false;
  for (let i = 0; i < __PROBE_TICKS__; i++) {
    await wait(300);
    if ($('videoChips').children.length > 0) { ok = true; break; }
    if (txt($('videoMsg')).includes('读取失败')) break;
  }
  out.steps.probe = { ok, chips: $('videoChips').children.length,
    msg: txt($('videoMsg')).slice(0, 120),
    activeStep: txt(document.querySelector('.step.active')).slice(0, 20) };
  if (!ok) return out;

  // 2. 取首帧
  $('atSec').value = '0';
  $('atSec').dispatchEvent(new Event('change'));
  $('btnFrame').click();
  let img = null;
  for (let i = 0; i < __FRAME_TICKS__; i++) {
    await wait(300);
    img = document.querySelector('#previewArea img');
    if (img && img.complete && img.naturalWidth > 0) break;
  }
  out.steps.frame = { ok: !!(img && img.complete && img.naturalWidth > 0),
    w: img ? img.naturalWidth : 0, h: img ? img.naturalHeight : 0 };
  if (!out.steps.frame.ok) return out;

  const r = img.getBoundingClientRect();
  const fire = (type, x, y) => img.dispatchEvent(new MouseEvent(type,
    { clientX: x, clientY: y, bubbles: true, cancelable: true, button: 0 }));

  // 3. 框选（默认 box）
  const x0 = r.left + r.width * 0.32, y0 = r.top + r.height * 0.30;
  const x1 = r.left + r.width * 0.68, y1 = r.top + r.height * 0.70;
  fire('mousedown', x0, y0);
  window.dispatchEvent(new MouseEvent('mousemove', { clientX: (x0 + x1) / 2, clientY: (y0 + y1) / 2, bubbles: true }));
  window.dispatchEvent(new MouseEvent('mousemove', { clientX: x1, clientY: y1, bubbles: true }));
  window.dispatchEvent(new MouseEvent('mouseup', { clientX: x1, clientY: y1, bubbles: true }));
  await wait(300);
  const rb = $('boxRect');
  out.steps.box = { pickInfo: txt($('pickInfo')).slice(0, 90),
    ok: txt($('pickInfo')).includes('框选') && !!rb && rb.style.display === 'block',
    size: rb ? (rb.style.width + 'x' + rb.style.height) : 'none',
    startEnabled: !$('btnStart').disabled };

  // 4. 点选锁定点
  const bp = document.querySelector('#toolSeg button[data-tool="point"]');
  if (bp) bp.click();
  await wait(200);
  fire('click', r.left + r.width * 0.5, r.top + r.height * 0.5);
  await wait(300);
  const cr = $('cross');
  out.steps.point = { pickInfo: txt($('pickInfo')).slice(0, 90),
    ok: txt($('pickInfo')).includes('锁定点') && !!cr && cr.style.display === 'block',
    startEnabled: !$('btnStart').disabled };

  return out;
})()
"""

JS_START = """
(() => {
  const $ = id => document.getElementById(id);
  if (!$('btnStart').disabled === false) return { clicked: false, reason: '按钮不可用' };
  $('btnStart').click();
  return { clicked: true, jobMsg: window.__txt($('jobMsg')).slice(0, 120) };
})()
"""

JS_POLL = """
(async () => {
  const $ = id => document.getElementById(id), txt = window.__txt, wait = window.__wait;
  const end = Date.now() + __SLICE__;
  let st = {};
  while (Date.now() < end) {
    await wait(500);
    st = {
      jobMsg: txt($('jobMsg')).slice(0, 140),
      jobMeta: txt($('jobMeta')).slice(0, 120),
      width: $('jobBar').style.width,
      step: txt(document.querySelector('.step.active')).slice(0, 20),
      qcLen: txt($('qcSummary')).length
    };
    if (txt(document.querySelector('.step.active')).includes('预览')) return { ...st, done: true };
    if (st.jobMsg.includes('任务失败') || st.jobMsg.includes('提交失败') ||
        st.jobMsg.includes('进度查询失败') || st.jobMsg.includes('结果读取失败'))
      return { ...st, done: true, failed: true };
  }
  return { ...st, done: false };
})()
"""

JS_COLLECT = """
(async () => {
  const $ = id => document.getElementById(id), txt = window.__txt, wait = window.__wait;
  await wait(1200);
  const rows = Array.from(document.querySelectorAll('#resultArea tr')).map(tr => txt(tr));
  const qcRows = document.querySelectorAll('#qcBody tr').length;
  return {
    resultVisible: txt($('resultArea')).length > 0,
    resultRows: rows.length,
    strategyRows: rows.filter(t => t.includes('补偿策略') || t.includes('抖动量化') || t.includes('目标路径平滑')),
    qcRows,
    qcSummary: txt($('qcSummary')).slice(0, 240),
    qcNote: txt($('qcNote')).slice(0, 140),
    qcLevels: txt($('qcLevels')).slice(0, 200),
    curveMeta: txt($('curveMeta')).slice(0, 160),
    curveMeta2: txt($('qcCurveMeta2')).slice(0, 120),
    replayDisabled: $('btnReplay').disabled,
    videoSrc: String($('resultVideo').getAttribute('src') || '').slice(0, 90),
    previewSrcLen: String(document.querySelector('#resultArea img') ? document.querySelector('#resultArea img').getAttribute('src') : '').length,
    step: txt(document.querySelector('.step.active')).slice(0, 20),
    errs: window.__st.errs, cerr: window.__st.cerr
  };
})()
"""


def cdp_send(ws, msg_id: int, method: str, params: dict | None = None, events: list | None = None) -> dict:
    ws.send(json.dumps({"id": msg_id, "method": method, "params": params or {}}))
    while True:
        raw = ws.recv()
        data = json.loads(raw)
        if data.get("id") == msg_id:
            return data
        m = data.get("method")
        if m == "Runtime.exceptionThrown":
            print("  [browser exception]", str(data.get("params"))[:300], flush=True)
        elif m == "Runtime.consoleAPICalled" and events is not None:
            if (data.get("params") or {}).get("type") == "error":
                args = [str(a.get("value", a.get("description", ""))) for a in (data["params"].get("args") or [])]
                events.append(" ".join(args)[:200])
        elif m == "Log.entryAdded" and events is not None:
            e = (data.get("params") or {}).get("entry") or {}
            if e.get("level") == "error":
                events.append(str(e.get("text"))[:200])


def evaluate(ws, msg_id: int, expr: str, timeout_ms: int = 120_000, events: list | None = None):
    res = cdp_send(ws, msg_id, "Runtime.evaluate", {
        "expression": expr, "awaitPromise": True, "returnByValue": True, "timeout": timeout_ms,
    }, events=events)
    return (res.get("result") or {}).get("result", {}).get("value")


def screenshot(ws, out: Path) -> None:
    res = cdp_send(ws, 900, "Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
    out.write_bytes(base64.b64decode(res["result"]["data"]))
    print(f"  截图已存 {out} ({out.stat().st_size} 字节)", flush=True)


def main() -> int:
    edge_path = next((p for p in EDGE_CANDIDATES if Path(p).exists()), None)
    if not edge_path:
        print("[FAIL] 未找到 Edge 可执行文件")
        return 1
    if not Path(VIDEO).exists():
        print("[FAIL] 测试视频不存在:", VIDEO)
        return 1

    import uvicorn
    from aips.api import app

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=APP_PORT, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    ready = False
    for _ in range(80):
        time.sleep(0.3)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{APP_PORT}/api/v1/health", timeout=3) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:  # noqa: BLE001
            continue
    print("[PASS] 服务就绪" if ready else "[FAIL] 服务未就绪", flush=True)
    if not ready:
        return 1

    edge = subprocess.Popen([
        edge_path, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--remote-debugging-port=9222", f"--user-data-dir={TEMP / 'edge_prof'}",
        "--window-size=1520,1400", "about:blank",
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    ok = True
    try:
        target = None
        for _ in range(40):
            time.sleep(0.5)
            try:
                with urllib.request.urlopen(CDP + "/json/list", timeout=3) as resp:
                    for p in json.loads(resp.read().decode()):
                        if p.get("type") == "page":
                            target = p["webSocketDebuggerUrl"]
                            break
                if target:
                    break
            except Exception:  # noqa: BLE001
                continue
        if not target:
            print("[FAIL] 无法连接浏览器调试端口")
            return 1

        console_errors: list[str] = []
        with connect(target, max_size=60 * 1024 * 1024, open_timeout=30) as ws:
            cdp_send(ws, 1, "Page.enable")
            cdp_send(ws, 2, "Runtime.enable")
            cdp_send(ws, 3, "Log.enable")
            cdp_send(ws, 4, "Page.navigate", {"url": APP})
            time.sleep(6)

            prep = evaluate(ws, 10, JS_PREP
                            .replace("__VIDEO__", json.dumps(VIDEO))
                            .replace("__PROBE_TICKS__", "300").replace("__FRAME_TICKS__", "300"),
                            timeout_ms=240_000, events=console_errors)
            print("阶段1（导入/取帧/框选/点选）：", json.dumps(prep, ensure_ascii=False)[:1200], flush=True)
            if not prep:
                print("[FAIL] 阶段1 无返回值")
                return 1

            start = evaluate(ws, 11, JS_START, timeout_ms=60_000, events=console_errors)
            print("阶段2（提交任务）：", json.dumps(start, ensure_ascii=False)[:300], flush=True)

            job_done = False
            failed = False
            last = None
            for i in range(30):
                slice_res = evaluate(ws, 100 + i, JS_POLL.replace("__SLICE__", "10000"),
                                     timeout_ms=60_000, events=console_errors)
                if not slice_res:
                    print("  [warn] 轮询片无返回")
                    continue
                line = (f"  [{i * 10:3d}s] {slice_res.get('jobMeta')} | step={slice_res.get('step')} "
                        f"width={slice_res.get('width')} msg={slice_res.get('jobMsg')}")
                if line != last:
                    print(line, flush=True)
                    last = line
                if slice_res.get("done"):
                    job_done = True
                    failed = bool(slice_res.get("failed"))
                    break
            print("任务结束:", "done" if job_done and not failed else ("failed" if failed else "timeout"), flush=True)

            res = evaluate(ws, 200, JS_COLLECT, timeout_ms=120_000, events=console_errors) or {}
            print("阶段4（结果区）：", json.dumps(res, ensure_ascii=False, indent=2)[:2500], flush=True)

            fns = prep.get("fns") or {}
            steps = prep.get("steps") or {}
            probe = steps.get("probe") or {}
            frame = steps.get("frame") or {}
            box = steps.get("box") or {}
            point = steps.get("point") or {}
            checks = [
                ("核心函数均已定义",
                 all(fns.get(k) == "function" for k in ("renderResult", "renderPreview", "poll", "startJob"))),
                ("导入视频成功", bool(probe.get("ok")) and (probe.get("chips") or 0) >= 5),
                ("自动切到第 2 步", "点选" in str(probe.get("activeStep"))),
                ("取帧成功", bool(frame.get("ok")) and (frame.get("w") or 0) > 0),
                ("框选生效", bool(box.get("ok"))),
                ("点选生效", bool(point.get("ok"))),
                ("标记后开始按钮可用", bool(point.get("startEnabled"))),
                ("任务提交成功", bool((start or {}).get("clicked"))),
                ("任务跑完且未失败", job_done and not failed),
                ("切到第 4 步", "预览" in str(res.get("step"))),
                ("结果表已渲染", (res.get("resultRows") or 0) >= 8),
                ("质控摘要非空", len(str(res.get("qcSummary") or "")) > 0),
                ("补偿策略行存在", any("补偿策略" in s for s in (res.get("strategyRows") or []))),
                ("置信度曲线有样本", "采样" in str(res.get("curveMeta") or "")),
                ("无 JS 运行错误", not (res.get("errs") or [])) ,
                ("无 console.error", not (res.get("cerr") or []) and not console_errors),
            ]
            for name, cond in checks:
                print(("[PASS] " if cond else "[FAIL] ") + name, flush=True)
                ok = ok and cond

            screenshot(ws, TEMP / "ui_flow_result.png")
    finally:
        edge.terminate()
        try:
            edge.wait(timeout=10)
        except subprocess.TimeoutExpired:
            edge.kill()
        try:
            server.should_exit = True
        except Exception:  # noqa: BLE001
            pass

    print("RESULT=" + ("PASS" if ok else "FAIL"), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""V1.1 第一批冒烟验证：起服务 → 打通全部新接口 → 落报告。

覆盖范围（对应本批新增能力）
--------------------------
1. 服务可启动、绑定回环、健康接口可用；
2. 离线守卫：三模式裁决，云端在离线模式下被硬阻断并回落 LOCAL_ONLY；
3. provider 三模式配置与连接测试：本地不可达时给可读原因，云端给出 blocked 原因码；
4. 快速 / 均衡 / 强力三档质量档案的取值与差异；
5. 真实视频探测与取帧（不写任何输出文件）；
6. 预检接口：档位参数正确传导，锁定点坐标校验；
7. 设置读写往返并真实落盘；
8. vendor/Stable-main 只读基线：本批任何操作都不得改动该目录。

用法::

    .venv311\\Scripts\\python.exe scripts\\smoke_test.py
    .venv311\\Scripts\\python.exe scripts\\smoke_test.py --video "C:\\path\\a.mp4"
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aips.config import SMOKE_DIR, SETTINGS_FILE, VENDOR_BASELINE_FILE, VENDOR_DIR  # noqa: E402

RESULTS: list[dict[str, Any]] = []


# ----------------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------------
def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: float = 60.0):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", "replace")
            return resp.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            body = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            body = {"raw": raw[:400]}
        return exc.code, body


def record(name: str, ok: bool, detail: str = "", data: Any = None) -> bool:
    RESULTS.append({"name": name, "ok": bool(ok), "detail": detail, "data": data})
    flag = "PASS" if ok else "FAIL"
    print(f"  [{flag}] {name} — {detail}")
    return ok


def guess_video(explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.exists() else None
    desktop = Path(os.path.expanduser("~")) / "Desktop"
    for cand in ("6月27日.mp4", "VID_20230518_212023.mp4", "VID_20230512_200709.mp4"):
        p = desktop / cand
        if p.exists():
            return p
    if desktop.exists():
        for p in sorted(desktop.glob("*.mp4")):
            return p
    return None


def vendor_snapshot() -> dict[str, Any]:
    """vendor 目录轻量指纹：相对路径 + 大小 + 修改时间，不做全量哈希（目录较大）。"""
    if not VENDOR_DIR.exists():
        return {"exists": False, "count": 0, "fingerprint": ""}
    items: list[str] = []
    newest = 0.0
    for p in sorted(VENDOR_DIR.rglob("*")):
        if not p.is_file():
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        newest = max(newest, st.st_mtime)
        items.append(f"{p.relative_to(VENDOR_DIR).as_posix()}|{st.st_size}|{int(st.st_mtime)}")
    digest = hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()
    return {"exists": True, "count": len(items), "newest_mtime": newest, "fingerprint": digest}


# ----------------------------------------------------------------------------
# 各阶段检查
# ----------------------------------------------------------------------------
def check_health(base: str) -> bool:
    code, h = http_json(f"{base}/api/health")
    ok = code == 200 and h.get("ok") and h.get("local_first") and h.get("vendor_readonly")
    return record(
        "服务健康 / 本地优先标记",
        ok,
        f"HTTP {code} version={h.get('version')} build={h.get('build')} mode={h.get('effective_mode')}",
        h,
    )


def check_ui(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/", timeout=20) as resp:
            html = resp.read().decode("utf-8", "replace")
    except Exception as exc:  # noqa: BLE001
        return record("简易 UI 可访问", False, f"请求失败：{exc}")
    need = ["导入视频", "点选", "跟踪", "预览导出"]
    missing = [n for n in need if n not in html]
    ok = len(html) > 5000 and not missing
    return record("简易 UI 可访问（四步向导）", ok, f"{len(html)} 字节" + (f"，缺 {missing}" if missing else "，四个步骤齐全"))


def check_guard(base: str) -> bool:
    code, g = http_json(f"{base}/api/v1/guard?mode=LOCAL_ONLY")
    ok_local = code == 200 and g.get("effective_mode") == "LOCAL_ONLY" and g.get("degraded") is False

    code2, g2 = http_json(f"{base}/api/v1/guard?mode=CLOUD_VLM")
    cloud_modes = [c for c in g2.get("checks", []) if c.get("name") == "cloud_provider_ready"]
    ok_cloud = (
        code2 == 200
        and g2.get("degraded") is True
        and g2.get("effective_mode") == "LOCAL_ONLY"
        and bool(g2.get("reasons"))
    )
    ok = ok_local and ok_cloud
    first_reason = (g2.get("reasons") or [""])[0][:60]
    return record(
        "离线守卫：LOCAL_ONLY 直通 / CLOUD_VLM 回落",
        ok,
        f"local={g.get('effective_mode')} cloud→{g2.get('effective_mode')} 原因={first_reason}",
        {"local": g, "cloud": g2, "cloud_ready_check": cloud_modes},
    )


def check_provider_catalog(base: str) -> bool:
    code, cat = http_json(f"{base}/api/v1/providers/catalog")
    ok = (
        code == 200
        and cat.get("local_kinds") == ["ollama", "lmstudio", "llamacpp", "custom"]
        and cat.get("cloud_kinds") == ["openai_compatible", "qwen", "gemini", "mimo", "custom"]
        and "LOCAL_ONLY" in cat.get("modes", {})
    )
    return record("provider 目录（本地 4 类 / 云端 5 类）", ok, f"local={len(cat.get('local_kinds', []))} cloud={len(cat.get('cloud_kinds', []))}", cat)


def check_provider_tests(base: str) -> bool:
    # 1) 本地：回环地址允许探测，未启动则必须给出可读失败原因而不是崩
    code, local = http_json(
        f"{base}/api/v1/providers/test",
        "POST",
        {"role": "local", "config": {"kind": "ollama", "base_url": "http://127.0.0.1:11434", "model": "qwen2.5vl:3b"}},
    )
    ok_local = code == 200 and local.get("role") == "local" and local.get("detail", {}).get("blocked") is not True
    # 2) 云端：离线模式下必须被硬阻断，并带 offline_blocked 原因码
    code2, cloud = http_json(
        f"{base}/api/v1/providers/test",
        "POST",
        {"role": "cloud", "config": {"kind": "openai_compatible", "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini", "api_key": "sk-smoke-dummy"}},
    )
    blocked = cloud.get("detail", {}).get("blocked") is True or cloud.get("detail", {}).get("reason_code") == "offline_blocked"
    ok_cloud = code2 == 200 and cloud.get("ok") is False and blocked
    ok = ok_local and ok_cloud
    return record(
        "provider 连接测试（本地可探测 / 云端离线阻断）",
        ok,
        f"local.ok={local.get('ok')} msg={str(local.get('message'))[:40]} | cloud.blocked={blocked}",
        {"local": local, "cloud": cloud},
    )


def check_quality_profiles(base: str) -> bool:
    code, q = http_json(f"{base}/api/v1/quality/profiles")
    profs = {p["name"]: p for p in q.get("profiles", [])}
    ok = (
        code == 200
        and q.get("order") == ["fast", "balanced", "strong"]
        and set(profs) == {"fast", "balanced", "strong"}
    )
    detail = ""
    if ok:
        f, b, s = profs["fast"], profs["balanced"], profs["strong"]
        monotonic = (
            f["proxy_short_side"] < b["proxy_short_side"] < s["proxy_short_side"]
            and f["aux_point_count"] < b["aux_point_count"] < s["aux_point_count"]
            and f["thr_continue"] < b["thr_continue"] < s["thr_continue"]
            and f["keyframe_interval"] > b["keyframe_interval"] > s["keyframe_interval"]
            and f["export_crf"] > b["export_crf"] > s["export_crf"]
        )
        detail = (
            f"代理短边 {f['proxy_short_side']}/{b['proxy_short_side']}/{s['proxy_short_side']}，"
            f"辅助点 {f['aux_point_count']}/{b['aux_point_count']}/{s['aux_point_count']}，"
            f"阈值 {f['thr_continue']}/{b['thr_continue']}/{s['thr_continue']}"
        )
        ok = ok and monotonic and b["proxy_short_side"] == 480 and b["aux_point_count"] == 24
        if not monotonic:
            detail += "（单调性不满足！）"
    return record("三档质量档案差异与单调性", ok, detail, q)


def check_video_probe(base: str, video: Path) -> tuple[bool, dict]:
    code, v = http_json(f"{base}/api/v1/video/probe", "POST", {"path": str(video), "at_seconds": 0.5})
    ok = code == 200 and v.get("width", 0) > 0 and v.get("height", 0) > 0 and v.get("frame_count", 0) > 0
    record(
        "真实视频探测",
        ok,
        f"{v.get('name')} {v.get('width')}×{v.get('height')} {v.get('fps')}fps {v.get('duration_s')}s {v.get('frame_count')} 帧",
        {k: val for k, val in v.items() if k != "preview_jpeg_b64"},
    )
    b64 = v.get("preview_jpeg_b64") or ""
    ok_frame = len(b64) > 2000
    record("预览帧抽取（JPEG base64）", ok_frame, f"{len(b64)} 字符，尺寸 {v.get('preview_size')}")
    return (ok and ok_frame), v


def check_preflight(base: str, video: Path, v: dict) -> bool:
    point = {"x": round(v.get("width", 100) / 2), "y": round(v.get("height", 100) / 2)}
    code, r = http_json(
        f"{base}/api/v1/preflight",
        "POST",
        {"path": str(video), "profile": "strong", "mode": "CLOUD_VLM", "at_seconds": 0.5, "lock_point": point},
    )
    rt = r.get("runtime", {})
    tr = rt.get("tracking", {})
    ql = rt.get("quality", {})
    ok = (
        code == 200
        and r.get("ok") is True
        and r.get("profile", {}).get("name") == "strong"
        and tr.get("proxy_short_side") == 720
        and tr.get("aux_point_count") == 36
        and ql.get("thr_continue") == 0.78
        and r.get("effective_mode") == "LOCAL_ONLY"
        and r.get("ready_for_render") is True
        and isinstance(r.get("warnings"), list)
        and len(r.get("warnings")) >= 1
    )
    record(
        "预检：强力档参数传导 + 模式回落",
        ok,
        f"代理 {tr.get('proxy_short_side')}p 辅助点 {tr.get('aux_point_count')} 阈值 {ql.get('thr_continue')} "
        f"生效模式 {r.get('effective_mode')} 警告 {len(r.get('warnings', []))} 条",
        r,
    )

    # 非法锁定点必须被拒
    code_bad, bad = http_json(
        f"{base}/api/v1/preflight",
        "POST",
        {"path": str(video), "profile": "fast", "mode": "LOCAL_ONLY", "lock_point": {"x": 999999, "y": 999999}},
    )
    ok_bad = code_bad == 422
    record("预检：越界锁定点被拒", ok_bad, f"HTTP {code_bad}（期望 422）", bad)
    return ok and ok_bad


def check_settings_roundtrip(base: str) -> bool:
    code, before = http_json(f"{base}/api/v1/settings")
    orig = before.get("settings", {}).get("quality_profile", "balanced")
    code2, put = http_json(f"{base}/api/v1/settings", "PUT", {"quality_profile": "fast", "service_mode": "LOCAL_VLM"})
    code3, after = http_json(f"{base}/api/v1/settings")
    applied = (
        code2 == 200
        and after.get("settings", {}).get("quality_profile") == "fast"
        and after.get("settings", {}).get("service_mode") == "LOCAL_VLM"
    )
    on_disk = False
    if SETTINGS_FILE.exists():
        try:
            disk = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            on_disk = disk.get("quality_profile") == "fast" and disk.get("service_mode") == "LOCAL_VLM"
        except Exception:  # noqa: BLE001
            on_disk = False
    # 复原
    http_json(f"{base}/api/v1/settings", "PUT", {"quality_profile": orig, "service_mode": "LOCAL_ONLY"})
    _, restored = http_json(f"{base}/api/v1/settings")
    ok = applied and on_disk and restored.get("settings", {}).get("quality_profile") == orig
    record(
        "设置读写往返 + 落盘",
        ok,
        f"写入 fast/LOCAL_VLM → 读回 {after.get('settings', {}).get('quality_profile')}，磁盘一致={on_disk}，已复原为 {orig}",
        {"before": before.get("settings"), "after": after.get("settings")},
    )
    return ok


def check_vendor_readonly() -> bool:
    snap = vendor_snapshot()
    if not snap.get("exists"):
        return record("vendor/Stable-main 只读基线", True, "目录不存在，跳过（不影响本批）")
    baseline = None
    if VENDOR_BASELINE_FILE.exists():
        try:
            baseline = json.loads(VENDOR_BASELINE_FILE.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            baseline = None
    if baseline is None:
        VENDOR_BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        VENDOR_BASELINE_FILE.write_text(json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8")
        return record(
            "vendor/Stable-main 只读基线",
            True,
            f"首次建立基线：{snap['count']} 个文件，指纹 {snap['fingerprint'][:16]}",
        )
    same = baseline.get("fingerprint") == snap.get("fingerprint")
    return record(
        "vendor/Stable-main 只读基线",
        same,
        f"{snap['count']} 个文件，指纹{'一致（未被改动）' if same else '已变化（违反只读约束！）'}",
        {"baseline": baseline.get("fingerprint"), "now": snap.get("fingerprint")},
    )


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AIPS V1.1 第一批冒烟验证")
    parser.add_argument("--video", default=None, help="用于探测的真实视频路径")
    parser.add_argument("--keep-server", action="store_true", help="结束后不关闭服务（便于手工看 UI）")
    args = parser.parse_args(argv)

    SMOKE_DIR.mkdir(parents=True, exist_ok=True)
    port = free_port()
    base = f"http://127.0.0.1:{port}"

    print("=" * 70)
    print(f"  AIPS 冒烟验证 · 服务端口 {port} · 解释器 {sys.executable}")
    print("=" * 70)

    log_path = SMOKE_DIR / f"uvicorn_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log_fp = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable, "-X", "utf8", "-m", "uvicorn", "aips.api:app",
            "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
    )

    started = time.time()
    up = False
    try:
        for _ in range(80):
            if proc.poll() is not None:
                break
            try:
                code, _h = http_json(f"{base}/api/health", timeout=2.0)
                if code == 200:
                    up = True
                    break
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.5)

        record("服务启动", up, f"{round(time.time() - started, 2)}s 内就绪" if up else f"启动失败，见 {log_path}")

        if up:
            check_health(base)
            check_ui(base)
            check_guard(base)
            check_provider_catalog(base)
            check_provider_tests(base)
            check_quality_profiles(base)

            video = guess_video(args.video)
            if video is None:
                record("真实视频探测", False, "未找到可用视频，请用 --video 指定")
            else:
                ok_v, v = check_video_probe(base, video)
                if ok_v:
                    check_preflight(base, video, v)

            check_settings_roundtrip(base)
            check_vendor_readonly()
        else:
            try:
                log_fp.flush()
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            except Exception:  # noqa: BLE001
                tail = ""
            if tail:
                print("\n--- 服务日志尾部 ---\n" + tail)
    finally:
        log_fp.close()
        if not args.keep_server:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()

    passed = sum(1 for r in RESULTS if r["ok"])
    total = len(RESULTS)
    report = {
        "version": "1.1.0.b1",
        "batch": "batch1",
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_s": round(time.time() - started, 2),
        "python": sys.executable,
        "port": port,
        "passed": passed,
        "total": total,
        "all_passed": passed == total and total > 0,
        "results": RESULTS,
        "server_log": str(log_path),
    }

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = SMOKE_DIR / f"smoke_{stamp}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (SMOKE_DIR / "latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 70)
    print(f"  结果：{passed}/{total} 通过 · 用时 {report['duration_s']}s")
    print(f"  报告：{out}")
    print("-" * 70)
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

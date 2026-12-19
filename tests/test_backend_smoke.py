"""后端接口冒烟测试：真实拉起 uvicorn，用标准库 HTTP 客户端逐项请求。"""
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
PORT = 7899
BASE = f"http://127.0.0.1:{PORT}"

CASES = [
    ("GET", "/api/health"),
    ("GET", "/api/hardware"),
    ("GET", "/api/profiles"),
    ("GET", "/api/models"),
    ("GET", "/api/trackers"),
    ("GET", "/api/jobs"),
    ("GET", "/api/doctor"),
    ("GET", "/api/video/list"),
    ("GET", "/api/nope"),
    ("POST", "/api/video/import"),
]


def _call(method: str, path: str, payload: dict | None = None, timeout: float = 120.0):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as res:
            return res.status, res.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", "replace")


def _wait_ready(deadline: float = 90.0) -> bool:
    end = time.time() + deadline
    while time.time() < end:
        try:
            code, _ = _call("GET", "/api/health", timeout=5.0)
            if code == 200:
                return True
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.4)
    return False


def main() -> int:
    proc = subprocess.Popen(
        [str(PY), "-m", "backend.main", "--port", str(PORT), "--no-browser"],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    failures = 0
    try:
        if not _wait_ready():
            print("[FAIL] 服务未在 90s 内就绪")
            return 1
        for method, path in CASES:
            payload = {"path": "D:/__not_exist__.mp4"} if path.endswith("/import") else None
            try:
                code, body = _call(method, path, payload)
                try:
                    parsed = json.loads(body)
                    brief = json.dumps(parsed, ensure_ascii=False)[:300]
                except Exception:  # noqa: BLE001
                    brief = body[:300].replace("\n", " ")
                expect_err = path == "/api/nope" or payload is not None
                ok = (code >= 400) if expect_err else (code < 400)
                if not ok:
                    failures += 1
                print(f"[{'OK' if ok else 'FAIL'}] {code} {method} {path} -> {brief}")
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[FAIL] {method} {path} 异常 {type(exc).__name__}: {exc}")
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=15)[0]
        except Exception:  # noqa: BLE001
            proc.kill()
            out = ""
        if out:
            tail = [ln for ln in out.strip().splitlines() if ln.strip()][-12:]
            print("--- server log tail ---")
            for ln in tail:
                print(ln)
    print("FAILURES=", failures)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

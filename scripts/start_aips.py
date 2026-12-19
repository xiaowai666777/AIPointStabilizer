"""AI Point Stabilizer 一键启动（V1.1 第一批）。

设计要点
--------
- 默认只绑 127.0.0.1:7860，绝不对局域网暴露；要暴露必须显式改设置 allow_lan=true；
- 端口被占用时按 port_auto_switch 在 7860 起往后找 40 个端口，逐个探测可用性；
- 启动前做一次本机自检（解释器 / OpenCV / ffmpeg / vendor 只读基线），失败只告警不阻塞；
- 打印可直接复制的本机 URL，默认自动打开浏览器（可 --no-browser 关闭）。

用法
----
    :: 推荐（走独立虚拟环境）
    scripts\\start_aips.bat

    :: 直接调用
    .venv311\\Scripts\\python.exe scripts\\start_aips.py
    .venv311\\Scripts\\python.exe scripts\\start_aips.py --port 7900 --no-browser
    .venv311\\Scripts\\python.exe scripts\\start_aips.py --check      # 只自检不启动
"""
from __future__ import annotations

import argparse
import socket
import sys
import time
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from aips import __build__, __version__  # noqa: E402
from aips.config import ensure_dirs, settings_store  # noqa: E402

PORT_SCAN_SPAN = 40


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
        return True


def pick_port(host: str, preferred: int, auto: bool) -> tuple[int, bool]:
    """返回 (端口, 是否发生过切换)。"""
    if _port_free(host, preferred):
        return preferred, False
    if not auto:
        raise SystemExit(f"[x] 端口 {preferred} 已被占用，且设置里关闭了自动切换。请换端口或释放该端口。")
    for offset in range(1, PORT_SCAN_SPAN + 1):
        cand = preferred + offset
        if cand > 65535:
            break
        if _port_free(host, cand):
            return cand, True
    raise SystemExit(f"[x] {preferred}~{preferred + PORT_SCAN_SPAN} 范围内没有可用端口。")


def self_check(verbose: bool = True) -> dict:
    """启动前体检：缺什么只告警，不影响服务起来。"""
    report: dict[str, str] = {}
    report["python"] = f"{sys.version.split()[0]} ({sys.executable})"
    try:
        import fastapi

        report["fastapi"] = fastapi.__version__
    except Exception as exc:  # noqa: BLE001
        report["fastapi"] = f"缺失（{exc}）"
    try:
        import uvicorn

        report["uvicorn"] = uvicorn.__version__
    except Exception as exc:  # noqa: BLE001
        report["uvicorn"] = f"缺失（{exc}）"
    try:
        import cv2

        report["opencv"] = cv2.__version__
    except Exception as exc:  # noqa: BLE001
        report["opencv"] = f"缺失（{exc}）"
    try:
        import numpy

        report["numpy"] = numpy.__version__
    except Exception as exc:  # noqa: BLE001
        report["numpy"] = f"缺失（{exc}）"

    try:
        from aips.guard import guard

        report["guard"] = guard.evaluate().effective_mode
    except Exception as exc:  # noqa: BLE001
        report["guard"] = f"异常（{exc}）"

    ui = PROJECT_ROOT / "aips" / "ui" / "index.html"
    report["ui"] = f"就绪（{ui.stat().st_size} 字节）" if ui.exists() else "缺失 index.html"

    vendor = PROJECT_ROOT / "vendor" / "Stable-main"
    report["vendor"] = "存在且只读（本批不修改）" if vendor.exists() else "不存在（不影响本批）"

    if verbose:
        print("-" * 62)
        for key, value in report.items():
            print(f"  {key:<10} {value}")
        print("-" * 62)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI Point Stabilizer 本地服务启动器")
    parser.add_argument("--host", default=None, help="绑定地址，默认取设置（127.0.0.1）")
    parser.add_argument("--port", type=int, default=None, help="端口，默认取设置（7860）")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--check", action="store_true", help="只做自检，不启动服务")
    parser.add_argument("--log-level", default="info", choices=["critical", "error", "warning", "info", "debug"])
    args = parser.parse_args(argv)

    ensure_dirs()
    st = settings_store.settings

    print("=" * 62)
    print(f"  AI Point Stabilizer  {__version__} · {__build__}")
    print("  本地优先：默认不联网、不上传任何画面；vendor/Stable-main 只读")
    print("=" * 62)

    report = self_check()
    if args.check:
        hard_fail = any(str(report.get(k, "")).startswith(("缺失", "异常")) for k in ("fastapi", "uvicorn", "opencv"))
        return 1 if hard_fail else 0

    host = args.host or st.bind_host()
    preferred = int(args.port or st.port)
    port, switched = pick_port(host, preferred, st.port_auto_switch)
    if switched:
        print(f"[!] 端口 {preferred} 被占用，已自动切换到 {port}")

    if host not in ("127.0.0.1", "localhost"):
        print("[!] 注意：当前绑定地址非回环，局域网内其他设备可能访问到本服务。")

    url = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{port}"
    print(f"[*] 服务地址 {url}")
    print(f"[*] 接口文档 {url}/docs")
    print(f"[*] 设置文件 {settings_store.path}")
    print("[*] 停止服务：Ctrl + C")
    print("-" * 62)

    if not args.no_browser:
        try:
            import threading

            threading.Timer(1.6, lambda: webbrowser.open(url)).start()
        except Exception:  # noqa: BLE001
            pass

    import uvicorn

    # 记录实际监听端口，便于 UI/日志核对
    try:
        from aips.config import RUNTIME_FILE
        import json

        RUNTIME_FILE.write_text(
            json.dumps(
                {
                    "host": host,
                    "port": port,
                    "preferred_port": preferred,
                    "switched": switched,
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "python": sys.executable,
                    "version": __version__,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    except Exception:  # noqa: BLE001
        pass

    uvicorn.run(
        "aips.api:app",
        host=host,
        port=port,
        log_level=args.log_level,
        access_log=False,
        reload=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

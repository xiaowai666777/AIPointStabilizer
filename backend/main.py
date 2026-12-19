"""AI Point Stabilizer 后端入口。

启动方式::

    python -m backend.main            # 默认 127.0.0.1:7860，占用则顺延
    python backend/main.py --port 7861

约束：只监听本机回环地址，静态资源由本进程托管，全部能力离线可用。
"""
from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend import config
from backend.api import export as export_api
from backend.api import system as system_api
from backend.api import tracking as tracking_api
from backend.api import video as video_api

APP_NAME = "ai-point-stabilizer"
VERSION = "1.2.0"
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        config.ensure_dirs()
        for d in (config.CACHE_DIR, config.EXPORTS_DIR, config.DATA_DIR):
            d.mkdir(parents=True, exist_ok=True)
        yield

    app = FastAPI(
        title="AI Point Stabilizer",
        version=VERSION,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
        lifespan=lifespan,
    )
    # 仅本机页面调用，允许 localhost 任意端口，不接受外部来源
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^http://(127\.0\.0\.1|localhost)(:\d+)?$",
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(system_api.router)
    app.include_router(video_api.router)
    app.include_router(tracking_api.router)
    app.include_router(export_api.router)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, exc: Exception) -> JSONResponse:  # noqa: ANN001
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": f"{type(exc).__name__}: {exc}", "path": str(request.url.path)},
        )

    if FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def index() -> Any:
            page = FRONTEND_DIR / "index.html"
            if not page.is_file():
                return JSONResponse({"ok": False, "error": "frontend/index.html 缺失"}, status_code=500)
            return FileResponse(str(page), media_type="text/html; charset=utf-8")

        @app.get("/favicon.ico", include_in_schema=False)
        def favicon() -> Any:
            icon = FRONTEND_DIR / "favicon.ico"
            if icon.is_file():
                return FileResponse(str(icon))
            return JSONResponse({"ok": False}, status_code=404)
    else:

        @app.get("/", include_in_schema=False)
        def index_missing() -> Any:
            return JSONResponse(
                {"ok": False, "error": f"前端目录不存在：{FRONTEND_DIR}", "hint": "请先补齐 frontend/ 静态文件"},
                status_code=500,
            )

    return app


app = create_app()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aips", description="AI Point Stabilizer 本地服务")
    parser.add_argument("--host", default=config.DEFAULT_HOST, help="监听地址，默认 127.0.0.1")
    parser.add_argument("--port", type=int, default=0, help="监听端口，0 表示自动挑选（7860 起）")
    parser.add_argument("--no-browser", action="store_true", help="启动后不自动打开浏览器")
    parser.add_argument("--reload", action="store_true", help="开发模式：代码变更自动重载")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    host = args.host or config.DEFAULT_HOST
    if host not in ("127.0.0.1", "localhost", "::1"):
        print(f"[warn] 服务仅支持本机监听，已强制改为 {config.DEFAULT_HOST}")
        host = config.DEFAULT_HOST
    port = args.port or config.pick_port(host)

    try:
        import uvicorn
    except Exception as exc:  # noqa: BLE001
        print(f"[fatal] 缺少 uvicorn：{exc}，请先执行 pip install -r requirements.txt")
        return 2

    url = f"http://{host}:{port}/"
    system_api.set_runtime(host, port)
    print(f"[aips] v{VERSION} 启动中 → {url}")
    print(f"[aips] 模型目录 {config.MODELS_DIR}")
    print(f"[aips] 导出目录 {config.EXPORTS_DIR}")

    if not args.no_browser:
        def _open() -> None:
            try:
                webbrowser.open(url)
            except Exception:  # noqa: BLE001
                pass

        threading.Timer(1.2, _open).start()

    uvicorn.run(
        "backend.main:app" if args.reload else app,
        host=host,
        port=port,
        reload=bool(args.reload),
        log_level="info",
        access_log=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

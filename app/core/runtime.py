"""运行时辅助：端口自动切换、日志、异常类型。"""
from __future__ import annotations

import logging
import socket
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import LOG_DIR


class AppError(Exception):
    """业务异常基类，HTTP 层统一转 4xx/5xx。"""

    status_code = 400

    def __init__(self, message: str, *, status_code: int | None = None, detail: dict | None = None):
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        self.detail = detail or {}


class NotFoundError(AppError):
    status_code = 404


class ConflictError(AppError):
    status_code = 409


class ProviderError(AppError):
    status_code = 503


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def pick_port(host: str, preferred: int, auto: bool = True, span: int = 40) -> int:
    """端口冲突时自动向后寻找可用端口；auto=False 时冲突直接报错。"""
    if port_is_free(host, preferred):
        return preferred
    if not auto:
        raise AppError(f"端口 {preferred} 已被占用，且未开启自动切换", status_code=409)
    for p in range(preferred + 1, preferred + span + 1):
        if port_is_free(host, p):
            return p
    raise AppError(f"端口 {preferred}-{preferred + span} 全部被占用", status_code=409)


_LOG_CONFIGURED = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    global _LOG_CONFIGURED
    logger = logging.getLogger("aips")
    if _LOG_CONFIGURED:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    sh = logging.StreamHandler(stream=sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(
            Path(LOG_DIR) / "server.log", maxBytes=8 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except Exception:  # 日志文件不可写不影响服务启动
        pass
    _LOG_CONFIGURED = True
    return logger


def module_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"aips.{name}")

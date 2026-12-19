"""任务调度与实时事件总线（本地单机）。

- 每个任务在独立线程执行，主线程只负责接口响应；
- 进度、状态、显存占用、错误信息通过订阅队列推送（供 SSE / WebSocket）；
- 支持取消（协作式取消事件）与结果回放（任务完成后新订阅者能拿到历史事件）。
"""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable

from app.core.runtime import AppError, NotFoundError, module_logger

log = module_logger("tasks")

TASK_QUEUED = "queued"
TASK_RUNNING = "running"
TASK_SUCCEEDED = "succeeded"
TASK_FAILED = "failed"
TASK_CANCELLED = "cancelled"


@dataclass
class Task:
    task_id: str
    kind: str
    status: str = TASK_QUEUED
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    events: deque = field(default_factory=lambda: deque(maxlen=400))
    subscribers: list[deque] = field(default_factory=list)
    _lock: threading.RLock = field(default_factory=threading.RLock)

    # ------------------------------------------------ 事件
    def publish(self, event: dict[str, Any]) -> None:
        etype = event.get("type", "update")
        payload = {
            "task_id": self.task_id,
            "kind": self.kind,
            "status": self.status,
            "ts": round(time.time(), 3),
            **event,
        }
        if etype == "progress":
            # 进度高频，只保留最近 40 条；状态与错误全量保留
            if len(self.events) >= 380:
                self.events.popleft()
        with self._lock:
            self.events.append(payload)
            for q in self.subscribers:
                try:
                    q.append(payload)
                except Exception:
                    pass

    def subscribe(self) -> tuple[deque, list[dict]]:
        q: deque = deque(maxlen=200)
        with self._lock:
            history = [e for e in self.events if e.get("type") != "progress"][-20:]
            self.subscribers.append(q)
        return q, history

    def unsubscribe(self, q: deque) -> None:
        with self._lock:
            if q in self.subscribers:
                self.subscribers.remove(q)

    # ------------------------------------------------ 序列化
    def to_dict(self, with_events: bool = False) -> dict[str, Any]:
        d = {
            "task_id": self.task_id,
            "kind": self.kind,
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_s": round((self.finished_at or time.time()) - (self.started_at or self.created_at), 3),
            "cancellable": self.status in (TASK_QUEUED, TASK_RUNNING),
        }
        if with_events:
            d["events"] = list(self.events)
        return d


class TaskManager:
    def __init__(self, max_tasks: int = 64):
        self._tasks: dict[str, Task] = {}
        self._order: deque = deque()
        self._lock = threading.RLock()
        self._max = max_tasks
        self.counters: Counter = Counter()

    # ------------------------------------------------ 生命周期
    def create(self, kind: str) -> Task:
        tid = f"task_{uuid.uuid4().hex[:12]}"
        task = Task(task_id=tid, kind=kind)
        with self._lock:
            self._tasks[tid] = task
            self._order.append(tid)
            while len(self._order) > self._max:
                old = self._order.popleft()
                t = self._tasks.get(old)
                if t and t.status in (TASK_SUCCEEDED, TASK_FAILED, TASK_CANCELLED):
                    self._tasks.pop(old, None)
        return task

    def get(self, task_id: str) -> Task:
        with self._lock:
            t = self._tasks.get(task_id)
        if t is None:
            raise NotFoundError(f"未知任务: {task_id}")
        return t

    def list(self) -> list[dict]:
        with self._lock:
            return [t.to_dict() for t in self._tasks.values()]

    def cancel(self, task_id: str) -> dict:
        t = self.get(task_id)
        if t.status in (TASK_SUCCEEDED, TASK_FAILED, TASK_CANCELLED):
            return {"task_id": task_id, "status": t.status, "cancelled": False, "message": "任务已结束，无需取消"}
        t.cancel_event.set()
        t.publish({"type": "log", "message": "收到取消请求，正在释放资源"})
        return {"task_id": task_id, "status": t.status, "cancelled": True, "message": "已发送取消信号"}

    def run_async(self, task: Task, fn: Callable[[Task], dict], timeout: float | None = None) -> Task:
        def _worker():
            task.status = TASK_RUNNING
            task.started_at = time.time()
            task.publish({"type": "state", "message": "任务开始"})
            try:
                result = fn(task)
                if task.cancel_event.is_set():
                    task.status = TASK_CANCELLED
                    task.result = result
                    task.publish({"type": "state", "message": "任务已取消", "result": _brief(result)})
                else:
                    task.status = TASK_SUCCEEDED
                    task.result = result
                    task.progress = {"percent": 100.0}
                    task.publish({"type": "done", "message": "任务完成", "result": _brief(result)})
            except AppError as exc:
                task.status = TASK_CANCELLED if task.cancel_event.is_set() else TASK_FAILED
                task.error = str(exc)
                task.publish({"type": "error", "message": str(exc), "status_code": getattr(exc, "status_code", 400)})
            except Exception as exc:  # noqa: BLE001
                task.status = TASK_FAILED
                task.error = f"{type(exc).__name__}: {exc}"
                log.error("任务 %s 失败: %s\n%s", task.task_id, exc, traceback.format_exc())
                task.publish({"type": "error", "message": task.error})
            finally:
                task.finished_at = time.time()
                self.counters[task.status] += 1
                if task.status == TASK_FAILED:
                    task.progress = {**task.progress, "percent": task.progress.get("percent", 0.0)}

        th = threading.Thread(target=_worker, name=f"task-{task.task_id}", daemon=True)
        th.start()
        return task


def _brief(result: dict | None) -> dict | None:
    if not isinstance(result, dict):
        return result
    keep = ("task_id", "output_path", "output_width", "output_height", "frames", "stats", "analysis")
    return {k: result[k] for k in keep if k in result}


task_manager = TaskManager()

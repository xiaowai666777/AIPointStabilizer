"""任务管理：后台线程执行 + 事件总线 + SSE 推送。

设计要点
--------
1. **单任务串行**：4GB VRAM 机器上并行跑两个跟踪任务必然 OOM，因此全局只允许
   一个 running 任务，其余排队（``max_concurrency=1``）。
2. **事件驱动**：任务执行体只调 :meth:`TaskRunner.emit`，由总线广播给所有订阅者；
   SSE 端点是纯消费者，断开不影响任务。
3. **终态不可变**：done / failed / cancelled 之后事件列表固定，便于前端重连补发。
4. **可取消**：协作式取消（执行体定期检查 ``task.cancelled``），不 kill 线程。
"""
from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

FINAL_STATES = ("done", "failed", "cancelled")


@dataclass
class Task:
    id: str
    kind: str
    status: str = "queued"
    progress: float = 0.0
    stage: str = ""
    message: str = ""
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    ended_at: float = 0.0
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    cancelled: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "progress": round(self.progress, 4),
            "stage": self.stage,
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed": round((self.ended_at or time.time()) - (self.started_at or time.time()), 3)
            if self.started_at else 0.0,
            "result": self.result,
            "error": self.error,
            "cancelled": self.cancelled,
            "final": self.status in FINAL_STATES,
        }


class _Channel:
    """单任务的事件通道：保留历史事件，向订阅者广播。"""

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._subs: list[list[dict[str, Any]]] = []
        self._closed = False

    def push(self, event: dict[str, Any]) -> None:
        with self._lock:
            self._events.append(event)
            for box in self._subs:
                box.append(event)
            if len(self._events) > 4000:
                del self._events[:1000]
            if event.get("event") in FINAL_STATES:
                self._closed = True

    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)

    def closed(self) -> bool:
        with self._lock:
            return self._closed

    def subscribe(self) -> list[dict[str, Any]]:
        box: list[dict[str, Any]] = []
        with self._lock:
            self._subs.append(box)
        return box

    def unsubscribe(self, box: list[dict[str, Any]]) -> None:
        with self._lock:
            if box in self._subs:
                self._subs.remove(box)


class TaskRunner:
    """全局任务注册表 + 单并发执行器。"""

    def __init__(self, max_concurrency: int = 1) -> None:
        self._tasks: dict[str, Task] = {}
        self._channels: dict[str, _Channel] = {}
        self._lock = threading.RLock()
        self._sem = threading.Semaphore(max(1, max_concurrency))

    # ---------- 生命周期 ----------

    def create(self, kind: str) -> Task:
        task = Task(id=uuid.uuid4().hex[:12], kind=kind)
        with self._lock:
            self._tasks[task.id] = task
            self._channels[task.id] = _Channel()
        return task

    def submit(self, kind: str, fn: Callable[[Task], dict[str, Any]]) -> Task:
        """提交后台任务；fn 收到 Task 对象，返回结果字典。"""
        task = self.create(kind)
        self._emit(task, "queued", {"status": "queued", "message": "任务已入队"})
        threading.Thread(target=self._run, args=(task, fn), name=f"task-{task.id}", daemon=True).start()
        return task

    def _run(self, task: Task, fn: Callable[[Task], dict[str, Any]]) -> None:
        with self._sem:
            task.status = "running"
            task.started_at = time.time()
            self._emit(task, "running", {"status": "running", "message": "任务开始"})
            try:
                result = fn(task) or {}
                if task.cancelled:
                    task.status = "cancelled"
                    self._emit(task, "cancelled", {"status": "cancelled", "message": "任务已取消"})
                else:
                    task.status = "done"
                    task.result = result
                    task.progress = 1.0
                    task.ended_at = time.time()
                    self._emit(task, "done", {"status": "done", "result": result, "message": "任务完成",
                                              "elapsed": round(task.ended_at - task.started_at, 3)})
            except Exception as exc:  # noqa: BLE001
                task.status = "failed"
                task.error = f"{type(exc).__name__}: {exc}"
                task.ended_at = time.time()
                self._emit(task, "failed", {
                    "status": "failed", "message": task.error,
                    "traceback": traceback.format_exc(limit=6),
                })

    def cancel(self, task_id: str) -> dict[str, Any]:
        task = self._get(task_id)
        if task is None:
            return {"ok": False, "reason": "任务不存在"}
        if task.status in FINAL_STATES:
            return {"ok": False, "reason": f"任务已结束（{task.status}）"}
        task.cancelled = True
        self._emit(task, "cancel_requested", {"message": "已请求取消，等待当前阶段收尾"})
        return {"ok": True, "task": task.as_dict()}

    # ---------- 查询 ----------

    def _get(self, task_id: str) -> Task | None:
        with self._lock:
            return self._tasks.get(task_id)

    def get(self, task_id: str) -> dict[str, Any] | None:
        task = self._get(task_id)
        return task.as_dict() if task else None

    def list(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            items = sorted(self._tasks.values(), key=lambda t: t.created_at, reverse=True)[:limit]
        return [t.as_dict() for t in items]

    def running(self) -> dict[str, Any] | None:
        with self._lock:
            for t in self._tasks.values():
                if t.status == "running":
                    return t.as_dict()
        return None

    # ---------- 事件 ----------

    def _channel(self, task_id: str) -> _Channel | None:
        with self._lock:
            return self._channels.get(task_id)

    def _emit(self, task: Task, event: str, payload: dict[str, Any]) -> None:
        payload = {"event": event, "task": task.as_dict(), **payload}
        ch = self._channel(task.id)
        if ch:
            ch.push(payload)

    def emit(self, task: Task, event: str, payload: dict[str, Any] | None = None) -> None:
        """执行体调用：推送 stage/progress 更新。"""
        payload = dict(payload or {})
        if "status" in payload and payload["status"]:
            task.status = payload["status"]
        if "stage" in payload:
            task.stage = str(payload["stage"])
        if "message" in payload:
            task.message = str(payload["message"])
        if "progress" in payload:
            try:
                task.progress = max(0.0, min(1.0, float(payload["progress"])))
            except Exception:  # noqa: BLE001
                pass
        self._emit(task, event, payload)

    def progress(self, task: Task, stage: str, ratio: float, message: str = "") -> None:
        self.emit(task, "progress", {"stage": stage, "progress": ratio, "message": message})

    # ---------- SSE ----------

    def sse(self, task_id: str, *, heartbeat: float = 15.0, from_index: int = 0) -> Iterator[str]:
        """生成 SSE 文本流。先补发历史事件，再实时推送。"""
        task = self._get(task_id)
        if task is None:
            yield _sse("failed", {"message": "任务不存在"})
            return
        ch = self._channel(task_id)
        if ch is None:
            yield _sse("failed", {"message": "任务通道已关闭"})
            return

        box = ch.subscribe()
        try:
            history = ch.events()
            for ev in history[max(0, from_index):]:
                yield _sse("message", ev)
            if ch.closed():
                return
            last = time.time()
            while True:
                if box:
                    for ev in box:
                        yield _sse("message", ev)
                    box.clear()
                    last = time.time()
                if ch.closed():
                    return
                if task.cancelled and task.status in FINAL_STATES:
                    return
                if time.time() - last >= heartbeat:
                    yield ": ping\n\n"
                    last = time.time()
                time.sleep(0.2)
        finally:
            ch.unsubscribe(box)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


TASKS = TaskRunner(max_concurrency=1)

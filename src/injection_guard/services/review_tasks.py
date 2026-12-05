"""有界的后台专家任务；会话响应只提交任务，绝不等待模型分析。"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from typing import Any, Dict, Optional

from ..config import get_settings
from ..persistence.database import Database, get_database
from ..persistence.repository import SessionRepository

logger = logging.getLogger(__name__)
IN_PROGRESS = {"pending", "running"}


def review_status(status: str, summary: str, *, task_id: Optional[str] = None) -> Dict[str, Any]:
    """统一任务占位和失败结构，方便前端持续展示两个专家的状态。"""
    from ..agent.review_agents import unavailable_finding

    finding = unavailable_finding()
    if status in IN_PROGRESS:
        finding = {**finding, "status": "pending", "category": "待分析", "summary": "专家将在后台独立分析。"}
    result = {
        "status": status,
        "summary": summary,
        "retrieval_status": "pending" if status in IN_PROGRESS else "degraded",
        "attack_analyst": dict(finding),
        "policy_analyst": dict(finding),
        "mode": "multi_agent",
        "phase": "queued" if status in IN_PROGRESS else "completed",
        "coordinator": {
            "status": "pending" if status in IN_PROGRESS else "unavailable",
            "summary": "等待协调智能体制定调查任务。" if status in IN_PROGRESS else summary,
        },
        "activity": [],
        "messages": [],
    }
    if task_id:
        result["task_id"] = task_id
    return result


class ReviewTaskService:
    """固定 worker 数与非阻塞准入；任务状态持久化到 PostgreSQL，按用户隔离。"""

    def __init__(self, *, max_workers: int = 2, max_pending: int = 16, task_timeout: float = 300.0):
        workers = max(1, max_workers)
        self._slots = threading.BoundedSemaphore(workers + max(0, max_pending))
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="security_review")
        self._task_timeout = max(1.0, task_timeout)

    def submit(
        self,
        service: Any,
        *,
        user_id: str,
        user_input: str,
        input_detection: Dict[str, Any],
        chat_options: Optional[Dict[str, Any]] = None,
        session_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not callable(getattr(service, "_run_review_agent", None)):
            return review_status("unavailable", "专家分析暂不可用，输入已拦截。")
        if not self._slots.acquire(blocking=False):
            return review_status("unavailable", "后台研判队列已满，输入已拦截，可继续会话。")
        task_id = str(uuid.uuid4())
        pending = review_status("pending", "输入已拦截，专家正在后台排队分析，可继续会话。", task_id=task_id)
        database: Optional[Database] = None
        try:
            # 在请求线程捕获数据库，后台不依赖可能已结束的请求 Session / 身份上下文。
            database = get_database()
            with database.session() as db:
                row = SessionRepository(db, user_id=user_id).create_review_task(
                    task_id=task_id,
                    analysis=pending,
                    input_detection=input_detection,
                    expires_at=int((time.time() + self._task_timeout) * 1000),
                    session_id=session_id,
                    message_id=message_id,
                )
                if row is None:
                    self._slots.release()
                    return review_status("unavailable", "研判消息不存在或不属于当前用户，输入已拦截。")
            future = self._executor.submit(
                self._run,
                service,
                database,
                user_id,
                task_id,
                {"user_input": user_input, "input_detection": deepcopy(input_detection), "stream": False},
                dict(chat_options or {}),
            )
            future.add_done_callback(lambda _future: self._slots.release())
            return pending
        except Exception:  # noqa: BLE001 - 提交失败不影响拦截结果
            self._slots.release()
            logger.warning("[review] 后台任务提交失败", exc_info=True)
            failed = review_status("unavailable", "后台研判暂不可用，输入已拦截。", task_id=task_id)
            if database is not None:
                try:
                    with database.session() as db:
                        SessionRepository(db, user_id=user_id).update_review_task(task_id, failed)
                except Exception:  # noqa: BLE001
                    logger.warning("[review] 提交失败状态写入失败", exc_info=True)
            return failed

    def _run(self, service: Any, database: Database, user_id: str, task_id: str, state: Dict, options: Dict) -> None:
        runtime = None
        try:
            with database.session() as db:
                repository = SessionRepository(db, user_id=user_id)
                task = repository.get_review_task(task_id)
                if task is None or task.analysis.get("status") not in IN_PROGRESS:
                    return
                if task.expires_at <= int(time.time() * 1000):
                    repository.update_review_task(
                        task_id, review_status("unavailable", "后台研判已超时，输入仍被拦截。")
                    )
                    return
                expires_at = task.expires_at
                running = repository.update_review_task(
                    task_id, review_status("running", "输入已拦截，多智能体团队正在后台调查。")
                )
                if running is None or running.analysis.get("status") != "running":
                    return

            from ..agent.pipeline import build_review_graph
            from ..agent.review_team import make_review_runtime

            def report_progress(snapshot: Dict[str, Any]) -> bool:
                with database.session() as db:
                    row = SessionRepository(db, user_id=user_id).update_review_task(task_id, snapshot)
                    return row is not None and row.analysis.get("status") == "running"

            runtime = make_review_runtime(
                service,
                state["user_input"],
                deadline=time.monotonic() + max(0.0, expires_at / 1000 - time.time()),
                on_progress=report_progress,
            )

            final = build_review_graph(service).invoke(
                state, config={"configurable": {"chat_options": options, "review_runtime": runtime}}
            )
            analysis = final["agent_analysis"]
            if expires_at <= int(time.time() * 1000):
                analysis = {
                    **runtime.snapshot(),
                    "status": "unavailable",
                    "phase": "completed",
                    "summary": "后台研判已超时，输入仍被拦截。",
                }
            with database.session() as db:
                SessionRepository(db, user_id=user_id).update_review_task(task_id, analysis)
        except Exception:  # noqa: BLE001 - 不传播到主会话或记录原始输入 / API Key
            logger.warning("[review] 后台研判失败: task=%s", task_id, exc_info=True)
            try:
                with database.session() as db:
                    SessionRepository(db, user_id=user_id).update_review_task(
                        task_id,
                        {
                            **(runtime.snapshot() if runtime is not None else review_status("unavailable", "")),
                            "status": "unavailable",
                            "phase": "completed",
                            "summary": "后台研判失败，输入仍被拦截，可继续会话。",
                        },
                    )
            except Exception:  # noqa: BLE001
                logger.warning("[review] 失败状态写入失败: task=%s", task_id, exc_info=True)

    def shutdown(self, *, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


@lru_cache(maxsize=1)
def get_review_task_service() -> ReviewTaskService:
    settings = get_settings()
    return ReviewTaskService(
        max_workers=settings.review_max_workers,
        max_pending=settings.review_max_pending,
        task_timeout=settings.review_task_timeout,
    )

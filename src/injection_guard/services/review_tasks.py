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


def review_status(task_status: str, analysis_summary: str, *, task_id: Optional[str] = None) -> Dict[str, Any]:
    """统一任务占位和失败结构，方便前端持续展示两个专家的状态。"""
    from ..agent.review_agents import unavailable_finding

    finding = unavailable_finding()
    # 排队/运行中的专家尚未提交，使用 pending 占位；终态失败保留 unavailable，不能伪造完成。
    if task_status in IN_PROGRESS:
        finding = {**finding, "report_status": "pending", "category": "待分析", "finding_summary": "专家将在后台独立分析。"}
    # 统一主任务、两位专家与协调者的展示结构；进行中显示 queued，占位不等于真实调查进度。
    result = {
        "task_status": task_status,
        "analysis_summary": analysis_summary,
        "case_retrieval_status": "pending" if task_status in IN_PROGRESS else "degraded",
        "attack_analyst": dict(finding),
        "policy_analyst": dict(finding),
        "mode": "multi_agent",
        "review_phase": "queued" if task_status in IN_PROGRESS else "completed",
        "coordination_report": {
            "report_status": "pending" if task_status in IN_PROGRESS else "unavailable",
            "coordination_summary": "等待协调智能体制定调查任务。" if task_status in IN_PROGRESS else analysis_summary,
        },
        "activity_events": [],
        "handoff_messages": [],
    }
    # 只有创建或定位过任务才附 ID，避免前端拿空 ID 发无意义查询。
    if task_id:
        result["task_id"] = task_id
    return result


class ReviewTaskService:
    """固定 worker 数与非阻塞准入；任务状态持久化到 PostgreSQL，按用户隔离。"""

    def __init__(self, *, max_workers: int = 2, max_pending: int = 16, task_timeout: float = 300.0):
        workers = max(1, max_workers)
        # 线程池限制同时运行数；额外信号量限制“运行中 + 已排队”总数，避免积压无界增长。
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
        # 步骤 1：先确认服务提供研判能力，没有该接口时直接降级，不占队列名额。
        if not callable(getattr(service, "_run_review_agent", None)):
            return review_status("unavailable", "专家分析暂不可用，输入已拦截。")
        if not self._slots.acquire(blocking=False):
            # 准入非阻塞：队列满就降级解释能力，不拖延主请求，也不撤销已经完成的输入拦截。
            return review_status("unavailable", "后台研判队列已满，输入已拦截，可继续会话。")
        # 步骤 2：准入成功才生成独立任务身份与 pending 响应，后续据此关联进度。
        task_id = str(uuid.uuid4())
        pending = review_status("pending", "输入已拦截，专家正在后台排队分析，可继续会话。", task_id=task_id)
        database: Optional[Database] = None
        try:
            # 在请求线程捕获数据库，后台不依赖可能已结束的请求 Session / 身份上下文。
            database = get_database()
            # 先创建可查询的 pending 记录，再启动 worker；前端拿到 task_id 就有对应状态。
            # 这一步仍在提交线程执行，“后台独立”指不等待模型调查，不代表提交完全没有 I/O。
            with database.session() as db:
                row = SessionRepository(db, user_id=user_id).create_review_task(
                    task_id=task_id,
                    analysis=pending,
                    input_detection=input_detection,
                    expires_at=int((time.time() + self._task_timeout) * 1000),
                    session_id=session_id,
                    message_id=message_id,
                )
                # 消息缺失或不归当前用户时拒绝绑定；归还已占名额，不启动任何模型工作。
                if row is None:
                    self._slots.release()
                    return review_status("unavailable", "研判消息不存在或不属于当前用户，输入已拦截。")
            # 复制请求快照，避免主请求后续修改嵌套检测结果影响正在调查的任务。
            # options 只传给后台执行，不作为聊天连接配置写入任务结果表。
            future = self._executor.submit(
                self._run,
                service,
                database,
                user_id,
                task_id,
                {"user_input": user_input, "input_detection": deepcopy(input_detection), "stream": False},
                dict(chat_options or {}),
            )
            # 无论 worker 正常返回还是异常退出都释放准入名额；提交前失败由 except 负责释放。
            future.add_done_callback(lambda _future: self._slots.release())
            return pending
        except Exception:  # noqa: BLE001 - 提交失败不影响拦截结果
            # 记录创建/线程池提交异常时立即归还名额；返回失败占位，主输入依旧拦截。
            self._slots.release()
            logger.warning("[review] 后台任务提交失败", exc_info=True)
            failed = review_status("unavailable", "后台研判暂不可用，输入已拦截。", task_id=task_id)
            # 已取得数据库对象才尝试回写失败，避免因更早的连接初始化失败再次访问空对象。
            if database is not None:
                try:
                    with database.session() as db:
                        SessionRepository(db, user_id=user_id).update_review_task(task_id, failed)
                except Exception:  # noqa: BLE001
                    # 二次回写也失败时只告警，不能让后台提交设施异常破坏主请求拦截响应。
                    logger.warning("[review] 提交失败状态写入失败", exc_info=True)
            return failed

    def _run(self, service: Any, database: Database, user_id: str, task_id: str, state: Dict, options: Dict) -> None:
        runtime = None
        try:
            # 后台使用自己的数据库 Session 和显式 user_id，不能依赖已经结束的 HTTP 请求上下文。
            with database.session() as db:
                repository = SessionRepository(db, user_id=user_id)
                task = repository.get_review_task(task_id)
                # 步骤 1：任务被删除或已进入终态就退出，避免重复运行并覆盖已有最终结果。
                if task is None or task.analysis.get("task_status") not in IN_PROGRESS:
                    return
                # 排队时间也计入任务总期限，过期任务无需再启动昂贵的模型调查。
                if task.expires_at <= int(time.time() * 1000):
                    repository.update_review_task(
                        task_id, review_status("unavailable", "后台研判已超时，输入仍被拦截。")
                    )
                    return
                expires_at = task.expires_at
                # 步骤 2：排队期限内先把 pending 改 running，再创建团队运行空间。
                running = repository.update_review_task(
                    task_id, review_status("running", "输入已拦截，多智能体团队正在后台调查。")
                )
                # 更新时任务可能已被其他操作终结，确认仍 running 才允许启动调查。
                if running is None or running.analysis.get("task_status") != "running":
                    return

            from ..agent.pipeline import build_review_graph
            from ..agent.review_support import make_review_runtime

            def report_progress(snapshot: Dict[str, Any]) -> bool:
                # 每次更新独立创建 Session；任务已删除或终结时返回 False，runtime 据此协作停止。
                with database.session() as db:
                    row = SessionRepository(db, user_id=user_id).update_review_task(task_id, snapshot)
                    # 只有记录存在且仍 running 才允许后续工作；False 将让 runtime 标记取消。
                    return row is not None and row.analysis.get("task_status") == "running"

            # 数据库保存绝对毫秒时间；执行时转成 monotonic deadline，后续预算检查不受校时影响。
            runtime = make_review_runtime(
                service,
                state["user_input"],
                deadline=time.monotonic() + max(0.0, expires_at / 1000 - time.time()),
                on_progress=report_progress,
            )

            # 这是独立团队图的完整执行，主聊天 SSE 此时无需继续等待或消费专家活动。
            # 状态写入任务表只是公开快照，并不等于进程重启后线程任务会自动恢复。
            final = build_review_graph(service).invoke(
                state, config={"configurable": {"chat_options": options, "review_runtime": runtime}}
            )
            # 步骤 3：取团队最终汇总；若返回时已超过总期限，保留快照但标记不可用。
            analysis = final["agent_analysis"]
            if expires_at <= int(time.time() * 1000):
                # 即使模型刚好返回，超过任务有效期也不能再把整体标为按时完成。
                analysis = {
                    **runtime.snapshot(),
                    "task_status": "unavailable",
                    "review_phase": "completed",
                    "analysis_summary": "后台研判已超时，输入仍被拦截。",
                }
            # 步骤 4：持久化最终报告，前端独立轮询即可读取，不需要保持主聊天流。
            with database.session() as db:
                SessionRepository(db, user_id=user_id).update_review_task(task_id, analysis)
        except Exception:  # noqa: BLE001 - 不传播到主会话或记录原始输入 / API Key
            # 调查链路未恢复异常：优先保留已有活动与报告，没有 runtime 才使用通用失败结构。
            logger.warning("[review] 后台研判失败: task=%s", task_id, exc_info=True)
            try:
                with database.session() as db:
                    SessionRepository(db, user_id=user_id).update_review_task(
                        task_id,
                        {
                            # 尽量保留已完成专家与活动，而不是用一条失败消息抹去整个调查过程。
                            **(runtime.snapshot() if runtime is not None else review_status("unavailable", "")),
                            "task_status": "unavailable",
                            "review_phase": "completed",
                            "analysis_summary": "后台研判失败，输入仍被拦截，可继续会话。",
                        },
                    )
            except Exception:  # noqa: BLE001
                # 最终失败回写不可用时只记录告警，不再递归重试造成线程一直不退出。
                logger.warning("[review] 失败状态写入失败: task=%s", task_id, exc_info=True)

    def shutdown(self, *, wait: bool = False) -> None:
        self._executor.shutdown(wait=wait)


@lru_cache(maxsize=1)
def get_review_task_service() -> ReviewTaskService:
    # 进程内复用线程池；多进程部署时每个进程有自己的容量，不是集群级全局排队器。
    settings = get_settings()
    return ReviewTaskService(
        max_workers=settings.review_max_workers,
        max_pending=settings.review_max_pending,
        task_timeout=settings.review_task_timeout,
    )

"""任务级多智能体运行空间：共享报告、定向通信、预算与公开活动记录。

运行空间只存在于当前后台任务，密钥和模型消息历史不写入公开快照。
"""

from __future__ import annotations

import logging
import threading
import time
from copy import deepcopy
from typing import Any, Callable, Dict, List, Literal, Optional

from .review_errors import ReviewLimitError

logger = logging.getLogger(__name__)
SPECIALISTS = ("attack_analyst", "policy_analyst")
AgentRole = Literal["coordinator", "attack_analyst", "policy_analyst"]


def pending_finding() -> Dict[str, Any]:
    return {
        "status": "pending",
        "category": "待调查",
        "summary": "等待协调智能体分派任务。",
        "evidence": [],
        "recommendation": "保留主检测器的拦截结果。",
    }


class ReviewRuntime:
    """每个后台任务独享；并行工具只通过受锁保护的方法通信。"""

    def __init__(
        self,
        *,
        user_input: str,
        search: Optional[Callable[[str], List[Dict[str, str]]]] = None,
        load_rules: Optional[Callable[[], List[Dict[str, str]]]] = None,
        max_steps: int = 8,
        max_rounds: int = 2,
        model_timeout: float = 45.0,
        model_max_retries: int = 2,
        deadline: Optional[float] = None,
        on_progress: Optional[Callable[[Dict[str, Any]], Optional[bool]]] = None,
    ):
        self.user_input = user_input
        self.search = search
        self.load_rules = load_rules
        self.max_steps = max(1, min(max_steps, 30))
        self.max_rounds = max(1, min(max_rounds, 5))
        self.model_timeout = max(0.1, model_timeout)
        self.model_max_retries = max(0, min(model_max_retries, 3))
        self.deadline = deadline if deadline is not None else time.monotonic() + 300.0
        self.on_progress = on_progress
        self.round = 0
        self.phase = "planning"
        self.summary = "协调智能体正在制定调查任务。"
        self.findings = {role: pending_finding() for role in SPECIALISTS}
        self.coordinator: Dict[str, Any] = {"status": "pending", "summary": self.summary}
        self.activity: List[Dict[str, Any]] = []
        self.messages: List[Dict[str, Any]] = []
        self.model_calls = {role: 0 for role in ("coordinator", *SPECIALISTS)}
        self.model_attempts = {role: 0 for role in self.model_calls}
        self.tool_calls = {role: 0 for role in self.model_calls}
        self.tools_used = {role: [] for role in self.model_calls}
        self.retrieval_status = "not_used"
        self._rules: Optional[List[Dict[str, str]]] = None
        self._cases: Dict[str, List[Dict[str, str]]] = {}
        self._lock = threading.RLock()
        self._publish_lock = threading.Lock()
        self._search_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._sequence = 0

    def check_active(self) -> None:
        if self._cancelled.is_set():
            raise ReviewLimitError("后台任务已结束或被删除")
        if time.monotonic() >= self.deadline:
            raise ReviewLimitError("后台任务超过有效期")

    def record_model_attempt(self, role: str) -> float:
        """记录真实请求尝试；决策限额与重试交给框架中间件。"""
        self.check_active()
        with self._lock:
            self.model_attempts[role] += 1
        self.publish()
        self.check_active()
        return min(self.model_timeout, max(0.01, self.deadline - time.monotonic()))

    def record_model_decision(self, role: str) -> None:
        with self._lock:
            self.model_calls[role] += 1
        self.publish()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return deepcopy(
                {
                    "status": "running",
                    "mode": "multi_agent",
                    "phase": self.phase,
                    "round": self.round,
                    "summary": self.summary,
                    "retrieval_status": self.retrieval_status,
                    "coordinator": self.coordinator,
                    **self.findings,
                    "activity": self.activity,
                    "messages": self.messages,
                    "execution": {
                        "model_calls": self.model_calls,
                        "model_attempts": self.model_attempts,
                        "tool_calls": self.tool_calls,
                        "max_steps_per_agent": self.max_steps,
                        "max_rounds": self.max_rounds,
                    },
                }
            )

    def record_tool_call(self, role: str, name: str) -> None:
        """记录执行和结构化提交；工具限额由 ToolCallLimitMiddleware 执行。"""
        with self._lock:
            self.tool_calls[role] += 1
            if name not in self.tools_used[role]:
                self.tools_used[role].append(name)

    def publish(self) -> None:
        if self.on_progress is None:
            return
        # 发布时重新取快照，避免两个专家把先前的活动快照倒序写入数据库。
        with self._publish_lock:
            try:
                if self.on_progress(self.snapshot()) is False:
                    self._cancelled.set()
            except Exception as exc:  # noqa: BLE001 - 状态上报失败不改变安全结论
                logger.warning("[review] 多智能体进度写入失败（%s）", type(exc).__name__)

    def event(self, agent: str, kind: str, name: str, status: str, summary: str) -> None:
        with self._lock:
            self._sequence += 1
            self.activity.append(
                {
                    "id": self._sequence,
                    "agent": agent,
                    "kind": kind,
                    "name": name,
                    "status": status,
                    "summary": summary[:240],
                    "round": self.round,
                }
            )
            self.activity = self.activity[-120:]
        self.publish()

    def set_finding(self, role: str, finding: Dict[str, Any]) -> None:
        with self._lock:
            self.findings[role] = deepcopy(finding)
        self.publish()

    def set_coordinator(self, report: Dict[str, Any], *, phase: Optional[str] = None) -> None:
        with self._lock:
            self.coordinator = deepcopy(report)
            self.summary = report.get("summary", self.summary)
            if phase:
                self.phase = phase
        self.publish()

    def send_message(
        self, sender: str, recipient: str, kind: str, content: str, *, reply_to: Optional[str] = None
    ) -> str:
        with self._lock:
            message_id = f"message-{len(self.messages) + 1}"
            self.messages.append(
                {
                    "id": message_id,
                    "from_agent": sender,
                    "to_agent": recipient,
                    "kind": kind,
                    "content": content[:400],
                    "round": self.round,
                    "reply_to": reply_to,
                }
            )
        self.publish()
        return message_id

    def unanswered_questions(self) -> List[Dict[str, Any]]:
        with self._lock:
            answered = {message.get("reply_to") for message in self.messages if message["kind"] == "reply"}
            return deepcopy(
                [
                    message
                    for message in self.messages
                    if message["kind"] == "question" and message["id"] not in answered
                ]
            )

    def get_rules(self) -> List[Dict[str, str]]:
        self.check_active()
        if self._rules is None:
            rules = self.load_rules() if self.load_rules is not None else []
            self._rules = [
                {"id": str(rule["id"]), "critique_request": str(rule.get("critique_request", ""))}
                for rule in rules
                if isinstance(rule, dict) and rule.get("id")
            ]
        return deepcopy(self._rules)

    def search_cases(self, query: str) -> List[Dict[str, str]]:
        self.check_active()
        with self._search_lock:
            if query not in self._cases:
                try:
                    cases = self.search(query) if self.search is not None else []
                    self._cases[query] = [
                        {"prompt": str(case.get("prompt", "")), "response": str(case.get("response", ""))}
                        for case in (cases or [])[:3]
                        if isinstance(case, dict)
                    ]
                    if self.retrieval_status != "degraded":
                        self.retrieval_status = "ready" if self._cases[query] else "empty"
                except Exception:
                    self.retrieval_status = "degraded"
                    self.publish()
                    raise
            self.publish()
            return deepcopy(self._cases[query])

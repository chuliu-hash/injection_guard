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
    # 每次创建独立字典和证据列表，避免两个专家共享可变占位结果。
    return {
        "report_status": "pending",
        "category": "待调查",
        "finding_summary": "等待协调智能体分派任务。",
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
        max_model_decisions_per_agent: int = 8,
        max_review_rounds: int = 2,
        model_request_timeout_seconds: float = 45.0,
        max_model_request_retries: int = 2,
        deadline: Optional[float] = None,
        on_progress: Optional[Callable[[Dict[str, Any]], Optional[bool]]] = None,
    ):
        # 外部能力以函数注入：runtime 保存任务数据和预算，不负责创建模型或检索服务。
        self.user_input = user_input
        self.search = search
        self.load_rules = load_rules
        # 限额还受服务端硬边界约束；max_model_decisions_per_agent 是每位角色跨轮累计的模型决策预算。
        self.max_model_decisions_per_agent = max(1, min(max_model_decisions_per_agent, 30))
        self.max_review_rounds = max(1, min(max_review_rounds, 5))
        self.model_request_timeout_seconds = max(0.1, model_request_timeout_seconds)
        self.max_model_request_retries = max(0, min(max_model_request_retries, 3))
        # 用单调时钟检查运行期限，避免系统校时导致任务时长判断跳变。
        self.deadline = deadline if deadline is not None else time.monotonic() + 300.0
        self.on_progress = on_progress
        self.review_round = 0
        self.review_phase = "planning"
        self.analysis_summary = "协调智能体正在制定调查任务。"
        self.specialist_reports = {role: pending_finding() for role in SPECIALISTS}
        self.coordination_report: Dict[str, Any] = {"report_status": "pending", "coordination_summary": self.analysis_summary}
        self.activity_events: List[Dict[str, Any]] = []
        self.handoff_messages: List[Dict[str, Any]] = []
        # 决策次数、真实网络尝试、工具执行分别统计：网络重试不会凭空成为新的调查轮次。
        self.model_decision_counts = {role: 0 for role in ("coordinator", *SPECIALISTS)}
        self.model_request_attempts = {role: 0 for role in self.model_decision_counts}
        self.tool_invocation_counts = {role: 0 for role in self.model_decision_counts}
        self.tool_names_used = {role: [] for role in self.model_decision_counts}
        self.case_retrieval_status = "not_used"
        self._rules: Optional[List[Dict[str, str]]] = None
        self._cases: Dict[str, List[Dict[str, str]]] = {}
        # 状态锁保护共享报告/计数；发布锁保证数据库快照写入顺序；检索锁避免重复查询。
        self._lock = threading.RLock()
        self._publish_lock = threading.Lock()
        self._search_lock = threading.Lock()
        self._cancelled = threading.Event()
        self._sequence = 0

    def check_active(self) -> None:
        # 协作式停止：在模型/工具执行边界检查，不会强行终止已经阻塞的远端请求。
        # 持久化回调已确认任务不再运行时拒绝后续工作，避免删除后继续消耗模型资源。
        if self._cancelled.is_set():
            raise ReviewLimitError("后台任务已结束或被删除")
        # 时间预算独立于次数预算：即使还有调用次数，超过期限也必须停止。
        if time.monotonic() >= self.deadline:
            raise ReviewLimitError("后台任务超过有效期")

    def record_model_attempt(self, role: str) -> float:
        """记录真实请求尝试；决策限额与重试交给框架中间件。"""
        self.check_active()
        with self._lock:
            self.model_request_attempts[role] += 1
        self.publish()
        self.check_active()
        # 单次模型超时不能超过任务剩余时间；发布进度后再次检查任务是否仍有效。
        return min(self.model_request_timeout_seconds, max(0.01, self.deadline - time.monotonic()))

    def record_model_decision(self, role: str) -> None:
        # 在模型正常返回后记录；结构化结果不合格引发的下一次模型决策仍消耗额度。
        with self._lock:
            self.model_decision_counts[role] += 1
        self.publish()

    def snapshot(self) -> Dict[str, Any]:
        # 只复制可公开的业务数据，避免调用者继续修改同一嵌套对象造成进度回退或串写。
        # 快照中的 running 是进度默认值；最终 complete/partial 由团队汇总节点生成。
        with self._lock:
            return deepcopy(
                {
                    "task_status": "running",
                    "mode": "multi_agent",
                    "review_phase": self.review_phase,
                    "review_round": self.review_round,
                    "analysis_summary": self.analysis_summary,
                    "case_retrieval_status": self.case_retrieval_status,
                    "coordination_report": self.coordination_report,
                    **self.specialist_reports,
                    "activity_events": self.activity_events,
                    "handoff_messages": self.handoff_messages,
                    "execution_stats": {
                        "model_decision_counts": self.model_decision_counts,
                        "model_request_attempts": self.model_request_attempts,
                        "tool_invocation_counts": self.tool_invocation_counts,
                        "max_model_decisions_per_agent": self.max_model_decisions_per_agent,
                        "max_review_rounds": self.max_review_rounds,
                    },
                }
            )

    def record_tool_call(self, role: str, name: str) -> None:
        """记录执行和结构化提交；工具限额由 ToolCallLimitMiddleware 执行。"""
        with self._lock:
            self.tool_invocation_counts[role] += 1
            # 总次数每次累加，工具名列表只保留首次出现，用于展示实际使用过哪些能力。
            if name not in self.tool_names_used[role]:
                self.tool_names_used[role].append(name)

    def publish(self) -> None:
        # 独立评估可以不提供数据库回调，此时只更新内存即可，避免强制依赖后台任务表。
        if self.on_progress is None:
            return
        # 发布时重新取快照，避免两个专家把先前的活动快照倒序写入数据库。
        with self._publish_lock:
            try:
                # 仅显式 False 表示任务终止；回调返回 None 不当成取消，兼容只记录进度的回调。
                if self.on_progress(self.snapshot()) is False:
                    # 持久化回调发现任务被删除或已终结时，通知后续工具和模型调用停止。
                    self._cancelled.set()
            except Exception as exc:  # noqa: BLE001 - 状态上报失败不改变安全结论
                logger.warning("[review] 多智能体进度写入失败（%s）", type(exc).__name__)

    def event(self, agent: str, kind: str, name: str, activity_status: str, activity_description: str) -> None:
        # 事件是执行摘要，不是模型内部思维；序号用于前端稳定标识同一条活动。
        with self._lock:
            self._sequence += 1
            self.activity_events.append(
                {
                    "id": self._sequence,
                    "agent": agent,
                    "kind": kind,
                    "name": name,
                    "activity_status": activity_status,
                    "activity_description": activity_description[:240],
                    "review_round": self.review_round,
                }
            )
            # 控制公开快照体积，只保留最近的活动；定向问答使用 handoff_messages 记录。
            self.activity_events = self.activity_events[-120:]
        self.publish()

    def set_specialist_report(self, role: str, specialist_report: Dict[str, Any]) -> None:
        # 模型执行期间也发布 running 占位，结束时再替换为实际报告。
        with self._lock:
            self.specialist_reports[role] = deepcopy(specialist_report)
        self.publish()

    def set_coordination_report(self, coordination_report: Dict[str, Any], *, review_phase: Optional[str] = None) -> None:
        with self._lock:
            self.coordination_report = deepcopy(coordination_report)
            self.analysis_summary = coordination_report.get("coordination_summary", self.analysis_summary)
            # 调用方明确提供阶段才切换；普通报告更新保留当前阶段，避免误重置进度。
            if review_phase:
                self.review_phase = review_phase
        self.publish()

    def send_message(
        self, sender: str, recipient: str, kind: str, content: str, *, reply_to: Optional[str] = None
    ) -> str:
        # 记录分派/问题/回复，不直接唤起收件 Agent；调度仍由团队图决定。
        with self._lock:
            message_id = f"message-{len(self.handoff_messages) + 1}"
            self.handoff_messages.append(
                {
                    "id": message_id,
                    "from_agent": sender,
                    "to_agent": recipient,
                    "kind": kind,
                    "content": content[:400],
                    "review_round": self.review_round,
                    "reply_to": reply_to,
                }
            )
        self.publish()
        return message_id

    def unanswered_questions(self) -> List[Dict[str, Any]]:
        # 用 reply_to 关联原问题；仅存在普通消息或分派记录不能视为已回答。
        with self._lock:
            # 步骤 1：收集真正 reply 的关联 ID；步骤 2：只保留未被回复的 question，排除分派。
            answered = {message.get("reply_to") for message in self.handoff_messages if message["kind"] == "reply"}
            return deepcopy(
                [
                    message
                    for message in self.handoff_messages
                    if message["kind"] == "question" and message["id"] not in answered
                ]
            )

    def get_rules(self) -> List[Dict[str, str]]:
        # 按任务缓存服务端规则，返回副本以免工具调用方修改规则原件。
        self.check_active()
        # 首次查阅才读文件，空列表也是有效缓存，不因“没有规则”反复读取。
        if self._rules is None:
            # 未注入加载器时返回空规则，不能把模型自带知识当作服务端政策。
            rules = self.load_rules() if self.load_rules is not None else []
            # 仅保留带真实编号的对象，并统一字段为字符串，剔除畸形记录。
            self._rules = [
                {"id": str(rule["id"]), "critique_request": str(rule.get("critique_request", ""))}
                for rule in rules
                if isinstance(rule, dict) and rule.get("id")
            ]
        return deepcopy(self._rules)

    def search_cases(self, query: str) -> List[Dict[str, str]]:
        self.check_active()
        with self._search_lock:
            # 相同查询在当前任务内复用结果；最多保留三条案例，限制上下文和快照大小。
            # 相同查询命中任务缓存就直接复用；只有新查询才执行真实检索。
            if query not in self._cases:
                try:
                    # 没有注入检索能力时用空结果；有能力则实际执行，异常留给下方标记降级。
                    cases = self.search(query) if self.search is not None else []
                    # 最多三条且只接受对象，防止畸形结果进入工具；空结果同样缓存。
                    self._cases[query] = [
                        {"prompt": str(case.get("prompt", "")), "response": str(case.get("response", ""))}
                        for case in (cases or [])[:3]
                        if isinstance(case, dict)
                    ]
                    if self.case_retrieval_status != "degraded":
                        # 任一检索曾失败则保留 degraded，后续成功不掩盖先前的依据缺口。
                        # ready 表示有案例，empty 表示检索成功但无命中，二者均区别于 degraded。
                        self.case_retrieval_status = "ready" if self._cases[query] else "empty"
                except Exception:
                    # 检索失败必须标记降级并发布，再抛出让工具循环如实收到失败反馈。
                    self.case_retrieval_status = "degraded"
                    self.publish()
                    raise
            self.publish()
            return deepcopy(self._cases[query])

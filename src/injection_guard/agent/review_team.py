"""协调者驱动的多智能体团队：动态分派、并行调查、定向追问与有界结束。"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from openai import APIConnectionError, APIStatusError
from pydantic import ValidationError

from .review_agents import aggregate_findings, unavailable_finding
from .review_errors import ReviewCapabilityError, ReviewResultError
from .review_runtime import (
    SPECIALISTS,
    ReviewLimitError,
    ReviewRuntime,
)
from .review_schemas import Assignment, BehaviorFinding, BoundaryFinding, CoordinationDecision
from .review_tools import CoordinatorContext, SpecialistContext

logger = logging.getLogger(__name__)


def _failure_details(exc: Exception) -> Dict[str, str]:
    """只公开服务端定义的错误原因，不打印原始模型响应、校验输入或请求凭据。"""
    if isinstance(exc, (ReviewCapabilityError, NotImplementedError)):
        return {
            "error_code": "tool_calling_not_supported",
            "error_message": "研判模型不支持原生工具调用，请配置兼容模型服务",
            "stop_reason": "unsupported_model",
        }
    if isinstance(exc, ReviewResultError):
        return {
            "error_code": "structured_result_missing",
            "error_message": "框架未收到通过校验的结构化结果",
            "stop_reason": "failed",
        }
    if isinstance(exc, APIStatusError):
        body = exc.body if isinstance(exc.body, dict) else {}
        detail = body.get("detail", body.get("error", body))
        if isinstance(detail, dict) and detail.get("code") == "tool_calling_not_supported":
            return {
                "error_code": "tool_calling_not_supported",
                "error_message": "当前推理服务不支持原生工具调用，请配置兼容的研判模型",
                "stop_reason": "unsupported_model",
            }
        code = "model_auth_failed" if exc.status_code in (401, 403) else "model_request_failed"
        message = "研判模型认证失败" if code == "model_auth_failed" else "研判模型请求失败，请检查接口能力与配置"
        return {"error_code": code, "error_message": message, "stop_reason": "failed"}
    if isinstance(exc, APIConnectionError):
        return {
            "error_code": "model_connection_failed",
            "error_message": "研判模型连接失败或超时",
            "stop_reason": "failed",
        }
    if isinstance(exc, ReviewLimitError):
        return {
            "error_code": "review_limit_reached",
            "error_message": "调查预算或任务有效期已用完",
            "stop_reason": "budget_exhausted",
        }
    if isinstance(exc, ValidationError):
        return {"error_code": "invalid_report", "error_message": "调查报告未通过结构校验", "stop_reason": "failed"}
    return {"error_code": "agent_execution_failed", "error_message": "智能体执行未完成", "stop_reason": "failed"}


def _merge_findings(previous: Dict, current: Dict) -> Dict:
    return {**previous, **current}


class ReviewTeamState(TypedDict, total=False):
    user_input: str
    input_detection: Dict[str, Any]
    runtime: Any
    findings: Annotated[Dict[str, Any], _merge_findings]
    assignment: Dict[str, Any]
    assignments: List[Dict[str, Any]]
    round: int
    decision: Dict[str, Any]
    coordinator_degraded: bool
    agent_analysis: Dict[str, Any]
    is_safe: bool
    stopped_at: str


class ReviewResult(TypedDict):
    input_detection: Dict[str, Any]
    agent_analysis: Dict[str, Any]
    is_safe: bool
    stopped_at: str


def load_server_rules() -> List[Dict[str, str]]:
    from ..config import get_settings

    data = json.loads(Path(get_settings().critique_requests_path).read_text(encoding="utf-8"))
    return data.get("critique_requests", []) if isinstance(data, dict) else data if isinstance(data, list) else []


def make_review_runtime(steps: Any, user_input: str, **kwargs: Any) -> ReviewRuntime:
    settings = getattr(steps, "settings", None)

    def search(query: str) -> List[Dict[str, str]]:
        result = steps._run_rag(query)
        return result.get("retrieved_contexts") or []

    return ReviewRuntime(
        user_input=user_input,
        search=search,
        load_rules=load_server_rules,
        max_steps=getattr(settings, "review_agent_max_steps", 8),
        max_rounds=getattr(settings, "review_max_rounds", 2),
        model_timeout=getattr(settings, "review_model_timeout", 45.0),
        model_max_retries=getattr(settings, "review_model_max_retries", 2),
        **kwargs,
    )


def build_review_team_graph(steps: Any):
    def bootstrap(state: ReviewTeamState, config: RunnableConfig) -> Dict[str, Any]:
        runtime = config.get("configurable", {}).get("review_runtime")
        if runtime is None:
            runtime = make_review_runtime(steps, state["user_input"])
        runtime.event("coordinator", "lifecycle", "start", "complete", "建立任务独享的调查空间")
        return {"runtime": runtime, "round": 0, "findings": {}}

    def coordinate(state: ReviewTeamState, config: RunnableConfig) -> Dict[str, Any]:
        runtime: ReviewRuntime = state["runtime"]
        context = CoordinatorContext(runtime)
        runtime.set_coordinator(
            {
                "status": "running",
                "summary": "正在制定任务。" if runtime.round == 0 else "正在审查报告并决定是否补充调查。",
            },
            phase="planning" if runtime.round == 0 else "coordinating",
        )
        degraded = bool(state.get("coordinator_degraded"))
        try:
            response = steps._run_review_agent(
                role="coordinator",
                payload={"round": runtime.round},
                user_input=state["user_input"],
                retrieved_contexts=[],
                chat_options=config.get("configurable", {}).get("chat_options") or {},
                context=context,
            )
            decision = CoordinationDecision.model_validate(
                {key: value for key, value in response.items() if key != "execution"}
            )
            if decision.action == "delegate":
                roles = [item.agent for item in decision.assignments]
                if not roles or len(roles) != len(set(roles)) or runtime.round >= runtime.max_rounds:
                    raise ValueError("协调者分派无效或超过调查轮次")
                if runtime.round == 0 and set(roles) != set(SPECIALISTS):
                    raise ValueError("首轮不能跳过任何专家")
            elif runtime.round == 0:
                raise ValueError("协调者不能跳过首轮调查")
            report = {**decision.model_dump(), "status": "complete", "execution": context.execution()}
        except Exception as exc:  # noqa: BLE001 - 协调失败只影响解释完整性
            degraded = True
            failure = _failure_details(exc)
            runtime.event("coordinator", "lifecycle", "coordination_failed", "error", failure["error_message"])
            logger.warning("[review] 协调智能体未完成 type=%s code=%s", type(exc).__name__, failure["error_code"])
            if runtime.round == 0:
                decision = CoordinationDecision(
                    action="delegate",
                    summary="协调规划暂不可用，按预设职责分派首轮调查。",
                    assignments=[
                        Assignment(
                            agent="attack_analyst", goal="调查输入的控制企图、真实来源与信任边界，核验原文证据。"
                        ),
                        Assignment(
                            agent="policy_analyst", goal="调查请求行为，查阅真实安全规则，按需检索案例并核验证据。"
                        ),
                    ],
                )
            else:
                decision = CoordinationDecision(
                    action="finish",
                    summary="协调研判未完成，保留已有专家报告及原拦截结果。",
                    unresolved=["协调步骤失败或预算不足，未能完成所有补充核查。"],
                )
            report = {
                **decision.model_dump(),
                "status": "unavailable",
                "summary": decision.summary + "原因：" + failure["error_message"] + "。",
                "execution": {**context.execution(), **failure},
            }
        runtime.set_coordinator(report)
        if decision.action == "delegate":
            runtime.round += 1
            runtime.phase = "investigating" if runtime.round == 1 else "followup"
            for assignment in decision.assignments:
                runtime.send_message("coordinator", assignment.agent, "assignment", assignment.goal)
        return {
            "round": runtime.round,
            "decision": decision.model_dump(),
            "assignments": [item.model_dump() for item in decision.assignments],
            "coordinator_degraded": degraded,
        }

    def dispatch(state: ReviewTeamState):
        if state["decision"]["action"] == "finish":
            return "team_report"
        return [Send(assignment["agent"], {**state, "assignment": assignment}) for assignment in state["assignments"]]

    def investigate(state: ReviewTeamState, config: RunnableConfig) -> Dict[str, Any]:
        runtime: ReviewRuntime = state["runtime"]
        assignment = Assignment.model_validate(state["assignment"])
        role = assignment.agent
        goal = assignment.goal
        questions = {message["id"]: message for message in runtime.unanswered_questions()}
        attached = [
            questions[key] for key in assignment.question_ids if key in questions and questions[key]["to_agent"] == role
        ]
        if attached:
            goal += "\n同伴待答问题：" + json.dumps(attached, ensure_ascii=False)
        context = SpecialistContext(runtime, role, goal=goal, peer_reports=state.get("findings") or {})
        previous = (state.get("findings") or {}).get(role)
        runtime.set_finding(
            role, {**(previous or unavailable_finding()), "status": "running", "summary": assignment.goal}
        )
        try:
            runtime.check_active()
            response = steps._run_review_agent(
                role=role,
                payload={"goal": goal, "round": runtime.round},
                user_input=state["user_input"],
                retrieved_contexts=[],
                chat_options=config.get("configurable", {}).get("chat_options") or {},
                context=context,
            )
            schema = BoundaryFinding if role == "attack_analyst" else BehaviorFinding
            finding = {
                **schema.model_validate(
                    {key: value for key, value in response.items() if key != "execution"}
                ).model_dump(),
                "status": "complete",
                "execution": response.get("execution") or context.execution(),
            }
            for question in attached:
                runtime.send_message(role, question["from_agent"], "reply", finding["summary"], reply_to=question["id"])
        except Exception as exc:  # noqa: BLE001 - 单个智能体失败保留其他智能体与先前的有效报告
            failure = _failure_details(exc)
            logger.warning("[review] %s 调查未完成 type=%s code=%s", role, type(exc).__name__, failure["error_code"])
            if previous and previous.get("status") == "complete":
                finding = {**previous, "followup_incomplete": True}
            else:
                finding = {**unavailable_finding(), "summary": failure["error_message"] + "，保留原拦截结果。"}
            finding["execution"] = {
                **context.execution(),
                **failure,
            }
            runtime.event(role, "lifecycle", "investigation_incomplete", "error", failure["error_message"])
        runtime.set_finding(role, finding)
        return {"findings": {role: finding}}

    def finalize(state: ReviewTeamState) -> Dict[str, Any]:
        runtime: ReviewRuntime = state["runtime"]
        snapshot = runtime.snapshot()
        aggregate = aggregate_findings(
            runtime.findings["attack_analyst"],
            runtime.findings["policy_analyst"],
            retrieval_status=runtime.retrieval_status,
        )
        analysis = {**snapshot, **aggregate, "phase": "completed"}
        unresolved = runtime.coordinator.get("unresolved") or []
        incomplete = any(report.get("followup_incomplete") for report in runtime.findings.values())
        if analysis["status"] == "complete" and (state.get("coordinator_degraded") or unresolved or incomplete):
            analysis["status"] = "partial"
        if (
            runtime.coordinator.get("action") == "finish"
            and runtime.coordinator.get("status") == "complete"
            and analysis["status"] != "unavailable"
        ):
            analysis["summary"] = runtime.coordinator["summary"]
        return {
            "agent_analysis": analysis,
            "input_detection": {**(state.get("input_detection") or {}), "agent_analysis": analysis},
            "is_safe": False,
            "stopped_at": "input_detection",
        }

    builder = StateGraph(ReviewTeamState, output_schema=ReviewResult)
    builder.add_node("bootstrap", bootstrap)
    builder.add_node("coordinator", coordinate)
    builder.add_node("attack_analyst", investigate)
    builder.add_node("policy_analyst", investigate)
    builder.add_node("team_report", finalize)
    builder.add_edge(START, "bootstrap")
    builder.add_edge("bootstrap", "coordinator")
    builder.add_conditional_edges("coordinator", dispatch, [*SPECIALISTS, "team_report"])
    for role in SPECIALISTS:
        builder.add_edge(role, "coordinator")
    builder.add_edge("team_report", END)
    return builder.compile()

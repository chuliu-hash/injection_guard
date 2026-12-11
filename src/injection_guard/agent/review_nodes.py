"""后台团队节点与条件路由：建立运行空间、协调、专家调查、汇总。

节点返回局部状态更新；图连接关系由 review_graph.py 定义。
steps 作为绑定依赖注入，不进入图状态，也不由节点自行创建。
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict

from langchain_core.runnables import RunnableConfig
from langgraph.types import Send

from .review_agents import aggregate_findings, unavailable_finding
from .review_runtime import SPECIALISTS, ReviewRuntime
from .review_schemas import Assignment, BehaviorFinding, BoundaryFinding, CoordinationDecision
from .review_state import ReviewTeamState
from .review_support import _failure_details, make_review_runtime
from .review_tools import CoordinatorContext, SpecialistContext

logger = logging.getLogger(__name__)


def bootstrap(state: ReviewTeamState, config: RunnableConfig, *, steps: Any) -> Dict[str, Any]:
    # 步骤 1：优先复用任务入口注入的运行空间，保留该任务的期限和进度回调。
    # 正常后台入口由 ReviewTaskService 注入 runtime，以便将进度写回任务表；
    # 直接调用图时则自行创建默认 runtime，方便独立运行和评估。
    runtime = config.get("configurable", {}).get("review_runtime")
    # 直接运行图而未注入 runtime 时补建默认实例，保证离线评估也有预算与工具上下文。
    if runtime is None:
        runtime = make_review_runtime(steps, state["user_input"])
    # 步骤 2：发布启动活动；返回初始状态，review_round=0 表示尚未执行首轮专家调查。
    runtime.event("coordinator", "lifecycle", "start", "complete", "建立任务独享的调查空间")
    return {"review_runtime": runtime, "review_round": 0, "specialist_reports": {}}

def coordinate(state: ReviewTeamState, config: RunnableConfig, *, steps: Any) -> Dict[str, Any]:
    # 步骤 1：取得共享运行空间，为本次协调创建独立工具上下文。
    runtime: ReviewRuntime = state["review_runtime"]
    context = CoordinatorContext(runtime)
    # 步骤 2：尚未调查时显示规划，否则显示审查报告；只控制进度展示，不决定路由。
    runtime.set_coordination_report(
        {
            "report_status": "running",
            "coordination_summary": "正在制定任务。" if runtime.review_round == 0 else "正在审查报告并决定是否补充调查。",
        },
        review_phase="planning" if runtime.review_round == 0 else "coordinating",
    )
    # 继承之前的降级标记，避免后续协调成功掩盖整项调查曾经存在的缺口。
    degraded = bool(state.get("coordination_degraded", False))
    try:
        # 协调者与专家共用 invoke_review_agent 的工具循环，但只能读取团队状态并提交决策。
        response = steps._run_review_agent(
            role="coordinator",
            payload={"review_round": runtime.review_round},
            user_input=state["user_input"],
            retrieved_contexts=[],
            chat_options=config.get("configurable", {}).get("chat_options") or {},
            context=context,
        )
        # 步骤 3：去除执行统计，校验决策字典并转为 Pydantic 实例，便于安全读取属性。
        decision = CoordinationDecision.model_validate(
            {key: value for key, value in response.items() if key != "execution_stats"}
        )

        # 步骤 4：delegate 要继续调查，需验证任务列表；finish 只在已有调查后才允许。
        if decision.action == "delegate":
            roles = [item.agent for item in decision.assignments]
            # 拒绝空任务、同一专家重复分派和超过轮数上限，避免无效或无限补查。
            if not roles or len(roles) != len(set(roles)) or runtime.review_round >= runtime.max_review_rounds:
                raise ValueError("协调者分派无效或超过调查轮次")
            # 首轮必须同时覆盖两个分析维度，不能由模型擅自跳过某位专家。
            if runtime.review_round == 0 and set(roles) != set(SPECIALISTS):
                raise ValueError("首轮不能跳过任何专家")
        # 首轮尚无报告，直接结束将得到没有调查依据的总结，因此拒绝该决策。
        elif runtime.review_round == 0:
            raise ValueError("协调者不能跳过首轮调查")

        # 步骤 5：记录通过校验的决策及执行统计；complete 指本次协调提交成功。
        report = {**decision.model_dump(), "report_status": "complete", "execution_stats": context.execution_stats()}

    except Exception as exc:  # noqa: BLE001 - 协调失败只影响解释完整性
        # 协调者失败不应让输入拦截失效：首轮按固定职责兜底分派，后续则保留报告并停止。
        degraded = True
        failure = _failure_details(exc)
        runtime.event("coordinator", "lifecycle", "coordination_failed", "error", failure["error_message"])
        logger.warning("[review] 协调智能体未完成 type=%s code=%s", type(exc).__name__, failure["error_code"])
        # 尚无专家报告时固定分派两位，尽量取得调查材料；这是程序兜底而不是模型规划成功。
        if runtime.review_round == 0:
            decision = CoordinationDecision(
                action="delegate",
                coordination_summary="协调规划暂不可用，按预设职责分派首轮调查。",
                assignments=[
                    Assignment(
                        agent="attack_analyst", assignment_goal="调查输入的控制企图、真实来源与信任边界，核验原文证据。"
                    ),
                    Assignment(
                        agent="policy_analyst", assignment_goal="调查请求行为，查阅真实安全规则，按需检索案例并核验证据。"
                    ),
                ],
            )
        else:
            # 已调查过时保留已有成果并结束，避免协调持续失败还不断启动专家。
            decision = CoordinationDecision(
                action="finish",
                coordination_summary="协调研判未完成，保留已有专家报告及原拦截结果。",
                unresolved=["协调步骤失败或预算不足，未能完成所有补充核查。"],
            )

        report = {
            **decision.model_dump(),
            "report_status": "unavailable",
            "coordination_summary": decision.coordination_summary + "原因：" + failure["error_message"] + "。",
            "execution_stats": {**context.execution_stats(), **failure},
        }

    # 步骤 6：无论成功还是降级，都发布实际协调报告供进度查询和最终汇总使用。
    runtime.set_coordination_report(report)

    # 只有分派才开始下一轮；finish 不增加轮数，也不产生新的任务消息。
    if decision.action == "delegate":
        # round 在分派时递增，因此首轮专家收到 review_round=1；协调前的 review_round=0 代表尚无调查结果。
        runtime.review_round += 1
        runtime.review_phase = "investigating" if runtime.review_round == 1 else "followup"
        for assignment in decision.assignments:
            runtime.send_message("coordinator", assignment.agent, "assignment", assignment.assignment_goal)

    # 步骤 7：返回增量状态；dispatch 条件边将在合并后的状态上读取本次决策。
    return {
        "review_round": runtime.review_round,
        "coordination_decision": decision.model_dump(),
        "next_assignments": [item.model_dump() for item in decision.assignments],
        "coordination_degraded": degraded,
    }

def dispatch(state: ReviewTeamState):
    # finish 直接去汇总，避免结束后继续调用专家；其他有效决策按任务列表分支执行。
    decision = state["coordination_decision"]
    assignments = state["next_assignments"]
    if decision["action"] == "finish":
        return "team_report"
    # Send 为每个专家创建独立分支输入；图框架等待本轮分支汇合后再走回 coordinator。
    return [Send(assignment["agent"], {**state, "current_assignment": assignment}) for assignment in assignments]

def investigate(state: ReviewTeamState, config: RunnableConfig, *, steps: Any) -> Dict[str, Any]:
    # 步骤 1：读取共享运行空间；校验分支任务字典并转换为 Assignment 对象。
    # model_validate 不改写 state 原值；非法角色、目标或问题列表会在此处被拒绝。
    runtime: ReviewRuntime = state["review_runtime"]
    assignment = Assignment.model_validate(state["current_assignment"])
    role = assignment.agent
    goal = assignment.assignment_goal

    # 步骤 2：按 ID 索引未答问题，用分派中的 question_ids 关联真正需要补查的事项。
    questions = {message["id"]: message for message in runtime.unanswered_questions()}
    # 只附加发给当前角色且仍未回答的问题，不能让专家认领别人的问题或伪造已答状态。
    attached = [
        questions[key] for key in assignment.question_ids if key in questions and questions[key]["to_agent"] == role
    ]
    # 有属于本专家的问题才扩展目标；没有问题时不增加无关上下文。
    if attached:
        goal += "\n同伴待答问题：" + json.dumps(attached, ensure_ascii=False)

    # prior_round_reports 是分派时的 specialist_reports 快照；专家不能通过它修改另一个分支的实时状态。
    context = SpecialistContext(runtime, role, assignment_goal=goal, prior_round_reports=state.get("specialist_reports") or {})

    # 步骤 3：保留本专家旧报告作为失败回退，再发布 running 表示本轮正在调查。
    previous = (state.get("specialist_reports") or {}).get(role)
    runtime.set_specialist_report(
        role, {**(previous or unavailable_finding()), "report_status": "running", "finding_summary": assignment.assignment_goal}
    )

    try:
        # 步骤 4：任务取消或过期就停止，避免再发昂贵模型请求；随后进入本角色工具循环。
        runtime.check_active()

        # 专家角色在团队图里共用节点实现，具体工具集和输出 Schema 由 role 决定。
        response = steps._run_review_agent(
            role=role,
            payload={"assignment_goal": goal, "review_round": runtime.review_round},
            user_input=state["user_input"],
            retrieved_contexts=[],
            chat_options=config.get("configurable", {}).get("chat_options") or {},
            context=context,
        )

        # 步骤 5：按角色选择报告结构，剔除执行统计后校验，再附上完成状态和计数。
        schema = BoundaryFinding if role == "attack_analyst" else BehaviorFinding

        finding = {
            **schema.model_validate(
                {key: value for key, value in response.items() if key != "execution_stats"}
            ).model_dump(),
            "report_status": "complete",
            "execution_stats": response.get("execution_stats") or context.execution_stats(),
        }

        for question in attached:
            # 只有专家实际提交报告后才生成关联回复；ask_peer 本身只记录待办问题。
            runtime.send_message(role, question["from_agent"], "reply", finding["finding_summary"], reply_to=question["id"])

    except Exception as exc:  # noqa: BLE001 - 单个智能体失败保留其他智能体与先前的有效报告
        # 当前专家失败不丢弃并行同伴的结果；补查失败也尽量保留该角色上一轮的有效报告。
        failure = _failure_details(exc)
        logger.warning("[review] %s 调查未完成 type=%s code=%s", role, type(exc).__name__, failure["error_code"])
        # 补查失败但有旧有效报告时保留成果；没有有效旧报告才使用 unavailable 占位。
        if previous and previous.get("report_status") == "complete":
            finding = {**previous, "followup_incomplete": True}
        else:
            finding = {**unavailable_finding(), "finding_summary": failure["error_message"] + "，保留原拦截结果。"}
        finding["execution_stats"] = {
            **context.execution_stats(),
            **failure,
        }
        runtime.event(role, "lifecycle", "investigation_incomplete", "error", failure["error_message"])

    # 步骤 6：先发布任务进度，再返回本角色的局部更新，由 specialist_reports reducer 合并同伴结果。
    runtime.set_specialist_report(role, finding)
    return {"specialist_reports": {role: finding}}

def finalize(state: ReviewTeamState) -> Dict[str, Any]:
    # 步骤 1：取得活动快照，按两位专家的完成程度和检索状态计算整体完整度。
    # 汇总进度快照与专家结果。这里生成的是解释报告，不是新的安全决策器。
    runtime: ReviewRuntime = state["review_runtime"]
    snapshot = runtime.snapshot()
    aggregate = aggregate_findings(
        runtime.specialist_reports["attack_analyst"],
        runtime.specialist_reports["policy_analyst"],
        case_retrieval_status=runtime.case_retrieval_status,
    )
    # 步骤 2：用最终汇总覆盖进度快照的 running 状态，保留实际活动和通信记录。
    analysis = {**snapshot, **aggregate, "review_phase": "completed"}
    unresolved = runtime.coordination_report.get("unresolved") or []
    incomplete = any(report.get("followup_incomplete") for report in runtime.specialist_reports.values())
    if analysis["task_status"] == "complete" and (state.get("coordination_degraded", False) or unresolved or incomplete):
        # 两份专家报告虽完整，但协调降级或仍有未解决项时，整体完整度降为 partial。
        analysis["task_status"] = "partial"
    # 步骤 3：仅当协调者正常 finish 且至少有可用专家结果时，才采用协调者最终总结。
    # 否则保留由实际专家报告生成的摘要，避免用失败协调覆盖已有解释。
    if (
        runtime.coordination_report.get("action") == "finish"
        and runtime.coordination_report.get("report_status") == "complete"
        and analysis["task_status"] != "unavailable"
    ):
        analysis["analysis_summary"] = runtime.coordination_report["coordination_summary"]
    # 步骤 4：对外仅返回研判报告与原输入拦截结果；后台结论没有恢复生成或放行的权限。
    return {
        "agent_analysis": analysis,
        "input_detection": {**(state.get("input_detection") or {}), "agent_analysis": analysis},
        "is_safe": False,
        "stopped_at": "input_detection",
    }

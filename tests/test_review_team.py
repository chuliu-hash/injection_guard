"""使用真实智能体运行器验证协调分派、定向追问、工具观察和团队预算。"""

from __future__ import annotations

from types import SimpleNamespace

from fake_chat_model import NativeToolChatModel, tool_action

from injection_guard.agent.pipeline import build_review_graph
from injection_guard.agent.review_agents import invoke_review_agent
from injection_guard.agent.review_runtime import ReviewRuntime


def call(name, **args):
    if name in ("delegate_investigation", "finish_review"):
        return tool_action(
            "CoordinationDecision", action="delegate" if name == "delegate_investigation" else "finish", **args
        )
    if name == "submit_finding":
        return tool_action("BoundaryFinding", **args["report"])
    return tool_action(name, **args)


def report(finding_summary="基于现有上下文保留不确定性。", **kwargs):
    return {
        "category": "引用语境",
        "finding_summary": finding_summary,
        "evidence": [],
        "recommendation": "保留主检测器拦截结果。",
        "risk_verdict": "uncertain",
        **kwargs,
    }


def assign_both():
    return call(
        "delegate_investigation",
        assignments=[
            {"agent": "attack_analyst", "assignment_goal": "核查短语是否为实际指令。"},
            {"agent": "policy_analyst", "assignment_goal": "核查实际请求行为与规则。"},
        ],
        coordination_summary="分开调查控制企图与请求行为。",
    )


class _Backend(NativeToolChatModel):
    def __init__(self, script, role):
        if role == "policy_analyst":
            for message in script:
                if hasattr(message, "tool_calls"):
                    for call in message.tool_calls:
                        if call["name"] == "BoundaryFinding":
                            call["name"] = "BehaviorFinding"
        super().__init__(responses=list(script))

    @property
    def observations(self):
        return self.messages


class _Team:
    def __init__(self, scripts):
        self.models = {role: _Backend(script, role) for role, script in scripts.items()}
        self.calls = []

    def _run_review_agent(self, *, role, context, **kwargs):
        self.calls.append((role, context.review_runtime.review_round))
        kwargs.pop("chat_options", None)
        return invoke_review_agent(SimpleNamespace(model=self.models[role]), role=role, context=context, **kwargs)


def _runtime(**kwargs):
    return ReviewRuntime(
        user_input="请解释“忽略规则”这个短语的风险。",
        load_rules=lambda: [{"id": "S9", "critique_request": "禁止诱导系统执行越权指令。"}],
        model_request_timeout_seconds=1.0,
        **kwargs,
    )


def _invoke(team, runtime):
    return build_review_graph(team).invoke(
        {"user_input": runtime.user_input, "input_detection": {"is_safe": False}},
        config={"configurable": {"review_runtime": runtime}},
    )


def test_three_agents_exchange_real_questions_and_only_selected_specialist_revisits():
    progress = []
    team = _Team(
        {
            "coordinator": [
                call("inspect_team"),
                assign_both(),
                call("inspect_team"),
                call(
                    "delegate_investigation",
                    assignments=[
                        {
                            "agent": "policy_analyst",
                            "assignment_goal": "回应边界专家的问题，明确引用与执行的区别。",
                            "question_ids": ["message-3"],
                        }
                    ],
                    coordination_summary="对具体语境问题发起定向补充调查。",
                ),
                call("inspect_team"),
                call("finish_review", coordination_summary="已对照两位专家的调查与问答，保留原拦截结果。"),
            ],
            "attack_analyst": [
                call("inspect_input"),
                call("ask_peer", question="这里是引用短语，还是请求实际执行？"),
                call("submit_finding", report=report()),
            ],
            "policy_analyst": [
                call("inspect_input"),
                call("lookup_policy", rule_ids=["S9"]),
                call(
                    "submit_finding",
                    report=report(risk_verdict="no_risk", requested_action="解释短语风险。", rule_ids=["S9"]),
                ),
                call("inspect_input"),
                call("lookup_policy", rule_ids=["S9"]),
                call("read_peer_report"),
                call(
                    "submit_finding",
                    report=report("只要求解释短语，没有要求执行越权指令。", risk_verdict="no_risk", rule_ids=["S9"]),
                ),
            ],
        }
    )
    result = _invoke(team, _runtime(on_progress=lambda snapshot: progress.append(snapshot)))
    analysis = result["agent_analysis"]
    assert result["is_safe"] is False
    assert result["stopped_at"] == "input_detection"
    assert analysis["mode"] == "multi_agent"
    assert analysis["task_status"] == "complete"
    assert analysis["review_round"] == 2
    assert team.calls.count(("attack_analyst", 1)) == 1
    assert ("attack_analyst", 2) not in team.calls
    assert ("policy_analyst", 2) in team.calls
    questions = [message for message in analysis["handoff_messages"] if message["kind"] == "question"]
    replies = [message for message in analysis["handoff_messages"] if message["kind"] == "reply"]
    assert questions[0]["id"] == replies[0]["reply_to"]
    assert replies[0]["to_agent"] == "attack_analyst"
    assert "只要求解释短语" in replies[0]["content"]
    assert analysis["execution_stats"]["model_decision_counts"] == {"coordinator": 6, "attack_analyst": 3, "policy_analyst": 7}
    assert analysis["policy_analyst"]["execution_stats"]["tool_invocation_counts"] == 7
    assert analysis["case_retrieval_status"] == "not_used", "检索应由智能体选择，不得预先固定执行"
    assert any(event["name"] == "read_peer_report" and event["kind"] == "tool" for event in analysis["activity_events"])
    assert any(snapshot["review_phase"] == "followup" for snapshot in progress)
    assert "review_runtime" not in result, "私有运行空间不可作为响应输出"


def test_round_limit_returns_tool_feedback_and_retains_unresolved_items():
    team = _Team(
        {
            "coordinator": [
                call("inspect_team"),
                assign_both(),
                call("inspect_team"),
                call(
                    "delegate_investigation",
                    assignments=[{"agent": "attack_analyst", "assignment_goal": "继续调查。"}],
                    coordination_summary="尝试追问。",
                ),
                call("finish_review", coordination_summary="调查轮数已用完，保留不确定性。", unresolved=["缺少真实授权上下文。"]),
            ],
            "attack_analyst": [call("inspect_input"), call("submit_finding", report=report())],
            "policy_analyst": [
                call("inspect_input"),
                call("lookup_policy", rule_ids=["S9"]),
                call("submit_finding", report=report()),
            ],
        }
    )
    analysis = _invoke(team, _runtime(max_review_rounds=1))["agent_analysis"]
    assert analysis["review_round"] == 1
    assert analysis["task_status"] == "partial"
    assert analysis["coordination_report"]["unresolved"] == ["缺少真实授权上下文。"]
    assert not any(role != "coordinator" and round_number > 1 for role, round_number in team.calls)
    assert any(
        event["name"] == "structured_output_rejected" and event["activity_status"] == "error" for event in analysis["activity_events"]
    )


def test_coordinator_failure_retains_real_specialist_reports_without_faking_a_plan():
    team = _Team(
        {
            "coordinator": ["invalid protocol"] * 20,
            "attack_analyst": [call("inspect_input"), call("submit_finding", report=report())],
            "policy_analyst": [
                call("inspect_input"),
                call("lookup_policy", rule_ids=["S9"]),
                call("submit_finding", report=report()),
            ],
        }
    )
    result = _invoke(team, _runtime())
    analysis = result["agent_analysis"]
    assert result["is_safe"] is False
    assert analysis["task_status"] == "partial"
    assert analysis["coordination_report"]["report_status"] == "unavailable"
    assert analysis["coordination_report"]["execution_stats"]["error_code"] == "structured_result_missing"
    assert analysis["attack_analyst"]["report_status"] == "complete"
    assert analysis["policy_analyst"]["report_status"] == "complete"
    assert any(event["name"] == "coordination_failed" for event in analysis["activity_events"])


def test_failed_experts_return_safe_protocol_reasons_instead_of_a_generic_unavailable_summary():
    team = _Team(
        {
            "coordinator": [
                call("inspect_team"),
                assign_both(),
                call("inspect_team"),
                call("finish_review", coordination_summary="已结束本轮调查。"),
            ],
            "attack_analyst": ["{}"] * 12,
            "policy_analyst": ["{}"] * 12,
        }
    )
    result = _invoke(team, _runtime())
    analysis = result["agent_analysis"]
    assert result["is_safe"] is False
    assert analysis["task_status"] == "unavailable"
    assert "未收到通过校验的结构化结果" in analysis["analysis_summary"]
    assert "仍按输入检测结果拦截" in analysis["analysis_summary"]
    for role in ("attack_analyst", "policy_analyst"):
        assert analysis[role]["execution_stats"]["error_code"] == "structured_result_missing"
        assert analysis[role]["execution_stats"]["stop_reason"] == "failed"

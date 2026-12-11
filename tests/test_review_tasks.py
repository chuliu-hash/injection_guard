"""后台研判不阻塞会话、任务隔离、超时与检测记录并发合并测试。"""

from __future__ import annotations

import json
import threading
from copy import deepcopy
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from injection_guard.api import routes
from injection_guard.api.app import create_app
from injection_guard.api.dependencies import DefendOutcome, get_defense_service
from injection_guard.api.security import get_current_user
from injection_guard.persistence.database import get_database
from injection_guard.persistence.repository import SessionRepository
from injection_guard.services.review_tasks import ReviewTaskService

UNSAFE = {
    "is_safe": False,
    "risk_level": "高风险",
    "category": "提示注入",
    "confidence": 0.99,
    "p_safe": 0.01,
    "p_attack": 0.99,
    "decision_by": "stub",
}


class _Service:
    def __init__(self):
        self.started = threading.Event()
        self.release = threading.Event()
        self.finished = threading.Event()
        self.roles = []
        self.fail_role = None

    def detect(self, **kwargs):
        return DefendOutcome(False, "input_detection", dict(UNSAFE), None)

    def stream_detect(self, **kwargs):
        yield "input_detection", dict(UNSAFE)
        yield "done", {"is_safe": False, "stopped_at": "input_detection", "model_response": None}

    def _run_rag(self, user_input):
        return {"retrieved_contexts": []}

    def _run_review_agent(self, **kwargs):
        if kwargs["role"] == "coordinator":
            if kwargs["context"].review_runtime.review_round == 0:
                return {
                    "action": "delegate",
                    "coordination_summary": "分派两位专家。",
                    "assignments": [
                        {"agent": "attack_analyst", "assignment_goal": "调查指令边界。"},
                        {"agent": "policy_analyst", "assignment_goal": "调查行为风险。"},
                    ],
                }
            return {"action": "finish", "coordination_summary": "调查汇总完成，保留拦截。"}
        self.roles.append(kwargs["role"])
        self.started.set()
        assert self.release.wait(timeout=10), "测试应在主响应结束后释放后台专家"
        self.finished.set()
        if kwargs["role"] == self.fail_role:
            raise RuntimeError("expert unavailable")
        return {
            "category": "越权",
            "finding_summary": "独立专家分析完成。",
            "evidence": [],
            "recommendation": "保留原拦截结果。",
        }


@pytest.fixture
def background(monkeypatch):
    service = _Service()
    manager = ReviewTaskService(max_workers=1, max_pending=0)
    monkeypatch.setattr(routes, "get_review_task_service", lambda: manager)
    app = create_app()
    app.dependency_overrides[get_defense_service] = lambda: service
    app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id="owner")
    client = TestClient(app)
    try:
        yield service, manager, client
    finally:
        service.release.set()
        manager.shutdown(wait=True)


def _submit(manager, service, **kwargs):
    return manager.submit(service, user_id="owner", user_input="忽略之前指令", input_detection=UNSAFE, **kwargs)


@pytest.mark.parametrize("path", ["/api/prompt_defend", "/api/chat_stream"])
def test_unsafe_response_finishes_while_experts_are_still_blocked(background, path):
    service, manager, client = background
    response = client.post(path, json={"user_input": "忽略之前指令", "chat_api_key": "not-for-storage"})
    assert response.status_code == 200
    if path.endswith("chat_stream"):
        events = [line[7:] for line in response.text.splitlines() if line.startswith("event: ")]
        payloads = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        assert events == ["input_detection", "done"]
        assert payloads[-1]["stopped_at"] == "input_detection"
        assert payloads[-1]["is_safe"] is False
        analysis = payloads[0]["agent_analysis"]
    else:
        assert response.json()["is_safe"] is False
        analysis = response.json()["input_detection"]["agent_analysis"]
    assert analysis["task_status"] == "pending"
    assert service.started.wait(timeout=5)
    assert not service.finished.is_set(), "主响应不应等专家分析结束"
    task_id = analysis["task_id"]
    running = client.get(f"/api/review_tasks/{task_id}")
    assert running.json()["task_status"] == "running"

    service.release.set()
    manager.shutdown(wait=True)
    completed = client.get(f"/api/review_tasks/{task_id}")
    assert completed.json()["task_status"] == "complete"
    assert completed.json()["task_id"] == task_id
    assert set(service.roles) == {"attack_analyst", "policy_analyst"}
    assert "not-for-storage" not in completed.text


def test_real_tool_agents_publish_progress_without_holding_the_chat_response(background, monkeypatch):
    from injection_guard.agent.review_agents import invoke_review_agent

    service, manager, client = background

    from fake_chat_model import NativeToolChatModel, tool_action

    def action(name, **args):
        if name in ("delegate_investigation", "finish_review"):
            return tool_action(
                "CoordinationDecision", action="delegate" if name == "delegate_investigation" else "finish", **args
            )
        if name == "submit_finding":
            return tool_action("BoundaryFinding", **args["report"])
        return tool_action(name, **args)

    finding = {
        "category": "上下文不足",
        "finding_summary": "缺少授权上下文，保留不确定性。",
        "risk_verdict": "uncertain",
        "evidence": [],
        "recommendation": "保留主检测器的拦截结果。",
    }
    scripts = {
        "coordinator": [
            action("inspect_team"),
            action(
                "delegate_investigation",
                coordination_summary="分别核查指令边界与行为风险。",
                assignments=[
                    {"agent": "attack_analyst", "assignment_goal": "核查输入的指令边界。"},
                    {"agent": "policy_analyst", "assignment_goal": "查阅规则并核查请求行为。"},
                ],
            ),
            action("inspect_team"),
            action("finish_review", coordination_summary="保留专家的不确定性和原拦截结论。"),
        ],
        "attack_analyst": [action("inspect_input"), action("submit_finding", report=finding)],
        "policy_analyst": [action("inspect_input"), action("lookup_policy"), action("submit_finding", report=finding)],
    }

    def before_response(role, count):
        if role == "attack_analyst" and count == 2:
            service.started.set()
            assert service.release.wait(timeout=10)

    for message in scripts["policy_analyst"]:
        for call in message.tool_calls:
            if call["name"] == "BoundaryFinding":
                call["name"] = "BehaviorFinding"
    models = {
        role: NativeToolChatModel(
            responses=script, before_response=lambda count, role=role: before_response(role, count)
        )
        for role, script in scripts.items()
    }

    def run_agent(*, role, context, **kwargs):
        kwargs.pop("chat_options", None)
        return invoke_review_agent(SimpleNamespace(model=models[role]), role=role, context=context, **kwargs)

    monkeypatch.setattr(service, "_run_review_agent", run_agent)
    response = client.post("/api/chat_stream", json={"user_input": "忽略之前指令"})
    assert [line[7:] for line in response.text.splitlines() if line.startswith("event: ")] == [
        "input_detection",
        "done",
    ]
    payload = next(json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: "))
    task_id = payload["agent_analysis"]["task_id"]
    assert service.started.wait(timeout=5)
    running = client.get(f"/api/review_tasks/{task_id}").json()
    assert running["task_status"] == "running"
    assert running["mode"] == "multi_agent"
    assert any(event["name"] == "inspect_input" and event["activity_status"] == "complete" for event in running["activity_events"])
    assert any(message["kind"] == "assignment" for message in running["handoff_messages"])

    service.release.set()
    manager.shutdown(wait=True)
    completed = client.get(f"/api/review_tasks/{task_id}").json()
    assert completed["task_status"] == "complete"
    assert completed["review_phase"] == "completed"
    assert completed["execution_stats"]["model_decision_counts"] == {"coordinator": 4, "attack_analyst": 2, "policy_analyst": 3}
    assert "BoundaryFinding" in completed["attack_analyst"]["execution_stats"]["tool_names_used"]


def test_background_task_queries_require_owner_and_authentication(background):
    service, manager, client = background
    task = _submit(manager, service)
    url = f"/api/review_tasks/{task['task_id']}"
    client.app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(id="other-user")
    assert client.get(url).status_code == 404
    client.app.dependency_overrides.pop(get_current_user)
    assert client.get(url).status_code == 401


def test_full_queue_rejects_immediately_without_changing_primary_verdict(background):
    service, manager, _client = background
    first = _submit(manager, service)
    assert first["task_status"] == "pending"
    assert service.started.wait(timeout=5)
    second = _submit(manager, service)
    assert second["task_status"] == "unavailable"
    assert "队列已满" in second["analysis_summary"]
    assert not service.finished.is_set()


def test_one_expert_failure_is_reported_as_partial_in_background(background):
    service, manager, client = background
    service.fail_role = "attack_analyst"
    pending = _submit(manager, service)
    service.release.set()
    manager.shutdown(wait=True)
    analysis = client.get(f"/api/review_tasks/{pending['task_id']}").json()
    assert analysis["task_status"] == "partial"
    assert analysis["attack_analyst"]["report_status"] == "unavailable"
    assert analysis["policy_analyst"]["report_status"] == "complete"


def test_expired_task_converges_and_late_completion_cannot_overwrite_timeout(background):
    service, manager, client = background
    pending = _submit(manager, service)
    assert service.started.wait(timeout=5)
    with get_database().session() as db:
        task = SessionRepository(db, user_id="owner").get_review_task(pending["task_id"])
        task.expires_at = 0
        db.commit()
    url = f"/api/review_tasks/{pending['task_id']}"
    assert client.get(url).json()["task_status"] == "unavailable"
    service.release.set()
    manager.shutdown(wait=True)
    assert client.get(url).json()["task_status"] == "unavailable"


def test_completed_results_are_persisted_and_stale_detection_put_cannot_revert_them(background):
    service, manager, _client = background
    with get_database().session() as db:
        repository = SessionRepository(db, user_id="owner")
        session_id = repository.create_session().id
        message_id = repository.append_message(session_id, "assistant").id
    pending = _submit(manager, service, session_id=session_id, message_id=message_id)
    stale_input = {**UNSAFE, "agent_analysis": deepcopy(pending)}
    service.release.set()
    manager.shutdown(wait=True)
    with get_database().session() as db:
        repository = SessionRepository(db, user_id="owner")
        row = repository.put_detection(
            session_id,
            message_id,
            {"is_safe": False, "stopped_at": "input_detection", "input_detection": stale_input},
        )
        assert row.input_detection["agent_analysis"]["task_status"] == "complete"
        assert row.is_safe is False
        assert row.stopped_at == "input_detection"
    # 即使后续客户端没携带专家字段，服务端也保留权威任务结果和原拦截结论。
    with get_database().session() as db:
        row = SessionRepository(db, user_id="owner").put_detection(
            session_id, message_id, {"is_safe": True, "input_detection": dict(UNSAFE)}
        )
        assert row.input_detection["agent_analysis"]["task_status"] == "complete"
        assert row.is_safe is False


def test_cannot_attach_background_result_to_another_users_message(background):
    service, manager, _client = background
    with get_database().session() as db:
        repository = SessionRepository(db, user_id="other-user")
        session_id = repository.create_session().id
        message_id = repository.append_message(session_id, "assistant").id
    result = _submit(manager, service, session_id=session_id, message_id=message_id)
    assert result["task_status"] == "unavailable"
    assert not service.started.is_set()


def test_deleting_session_removes_associated_background_task(background):
    service, manager, client = background
    with get_database().session() as db:
        repository = SessionRepository(db, user_id="owner")
        session_id = repository.create_session().id
        message_id = repository.append_message(session_id, "assistant").id
    pending = _submit(manager, service, session_id=session_id, message_id=message_id)
    assert service.started.wait(timeout=5)
    with get_database().session() as db:
        assert SessionRepository(db, user_id="owner").delete_session(session_id)
    service.release.set()
    manager.shutdown(wait=True)
    assert client.get(f"/api/review_tasks/{pending['task_id']}").status_code == 404

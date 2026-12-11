"""框架优先契约：原生工具、ToolStrategy、内置限额与重试，以及业务前置校验。"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from fake_chat_model import NativeToolChatModel, RecordingChatModel, tool_action
from fastapi import HTTPException
from langchain_core.messages import AIMessage, ToolMessage
from openai import APIConnectionError, AuthenticationError
from pydantic import ValidationError

from injection_guard.agent.review_agents import invoke_review_agent
from injection_guard.agent.review_errors import ReviewCapabilityError, ReviewLimitError, ReviewResultError
from injection_guard.agent.review_runtime import ReviewRuntime
from injection_guard.agent.review_support import _failure_details
from injection_guard.agent.review_tools import SpecialistContext
from injection_guard.config import Settings
from injection_guard.services import llm_server
from injection_guard.services.chat_client import ChatClient


def report(**updates):
    return {
        "category": "上下文不足",
        "finding_summary": "保留不确定性。",
        "recommendation": "保留拦截。",
        "risk_verdict": "uncertain",
        **updates,
    }


def invoke(model, runtime=None):
    runtime = runtime or ReviewRuntime(user_input="待调查输入")
    return invoke_review_agent(
        SimpleNamespace(model=model),
        role="attack_analyst",
        payload={},
        user_input=runtime.user_input,
        retrieved_contexts=[],
        context=SpecialistContext(runtime, "attack_analyst", assignment_goal="独立调查并提交结构化报告。"),
    )


def test_framework_binds_native_tools_and_returns_a_validated_structured_response():
    model = NativeToolChatModel(responses=[tool_action("inspect_input"), tool_action("BoundaryFinding", **report())])
    result = invoke(model)
    assert result["execution_stats"]["tool_names_used"] == ["inspect_input", "BoundaryFinding"]
    assert any(isinstance(message, ToolMessage) for message in model.messages[-1])
    for binding in model.bindings:
        names = {item["function"]["name"] for item in binding["tools"]}
        assert {"inspect_input", "BoundaryFinding"} <= names
        assert "submit_finding" not in names
        assert "response_format" not in binding
        assert binding["parallel_tool_calls"] is False


def test_toolstrategy_corrects_invalid_fields_without_exposing_the_original_response(caplog):
    model = NativeToolChatModel(
        responses=[
            tool_action("BoundaryFinding", **report(category=123, finding_summary="private-response-must-not-leak")),
            tool_action("inspect_input"),
            tool_action("BoundaryFinding", **report()),
        ]
    )
    runtime = ReviewRuntime(user_input="待调查输入")
    result = invoke(model, runtime)
    assert result["execution_stats"]["model_decision_counts"] == 3
    assert any(isinstance(message, ToolMessage) and "Schema" in str(message.content) for message in model.messages[1])
    assert "private-response-must-not-leak" not in json.dumps(runtime.snapshot())
    assert "private-response-must-not-leak" not in caplog.text


def test_business_guard_is_a_pydantic_validator_retried_by_toolstrategy():
    model = NativeToolChatModel(
        responses=[
            tool_action("BoundaryFinding", **report()),
            tool_action("inspect_input"),
            tool_action("BoundaryFinding", **report()),
        ]
    )
    result = invoke(model)
    assert result["execution_stats"]["model_decision_counts"] == 3
    assert any(
        isinstance(message, ToolMessage) and "尚未读取真实输入" in str(message.content) for message in model.messages[1]
    )


def test_model_retry_middleware_retries_connections_but_does_not_consume_extra_decisions():
    failure = APIConnectionError(request=httpx.Request("POST", "https://model.invalid/chat/completions"))
    model = NativeToolChatModel(
        responses=[failure, failure, tool_action("inspect_input"), tool_action("BoundaryFinding", **report())]
    )
    result = invoke(model)
    assert result["execution_stats"]["model_decision_counts"] == 2
    assert result["execution_stats"]["model_request_attempts"] == 4
    assert len(model.calls) == 4


def test_model_authentication_error_is_not_retried_and_public_failure_is_safe():
    response = httpx.Response(401, request=httpx.Request("POST", "https://model.invalid/chat/completions"))
    failure = AuthenticationError(
        "private-error-must-not-leak", response=response, body={"error": "private-error-must-not-leak"}
    )
    model = NativeToolChatModel(responses=[failure, tool_action("inspect_input")])
    with pytest.raises(AuthenticationError) as caught:
        invoke(model)
    assert len(model.calls) == 1
    assert _failure_details(caught.value)["error_code"] == "model_auth_failed"
    assert "private-error-must-not-leak" not in json.dumps(_failure_details(caught.value))


def test_framework_tool_budget_blocks_an_oversized_batch_before_any_tool_executes():
    calls = [{"name": "inspect_input", "args": {}, "id": str(index), "type": "tool_call"} for index in range(5)]
    model = NativeToolChatModel(responses=[AIMessage(content="", tool_calls=calls)])
    runtime = ReviewRuntime(user_input="待调查输入", max_model_decisions_per_agent=1)
    with pytest.raises(ReviewLimitError):
        invoke(model, runtime)
    assert runtime.tool_invocation_counts["attack_analyst"] == 0


def test_builtin_model_limit_preserves_the_cross_round_remaining_budget():
    runtime = ReviewRuntime(user_input="待调查输入", max_model_decisions_per_agent=3)
    model = NativeToolChatModel(
        responses=[
            tool_action("inspect_input"),
            tool_action("BoundaryFinding", **report()),
            tool_action("inspect_input"),
            tool_action("BoundaryFinding", **report()),
        ]
    )
    invoke(model, runtime)
    with pytest.raises(ReviewLimitError):
        invoke(model, runtime)
    assert len(model.calls) == 3
    assert runtime.model_decision_counts["attack_analyst"] == 3


def test_plain_json_text_is_not_interpreted_as_a_tool_call_or_a_report():
    model = NativeToolChatModel(responses=[json.dumps({"tool_calls": [{"name": "inspect_input", "args": {}}]})])
    runtime = ReviewRuntime(user_input="待调查输入")
    with pytest.raises(ReviewResultError):
        invoke(model, runtime)
    assert runtime.tool_invocation_counts["attack_analyst"] == 0


def test_model_without_native_tool_binding_fails_explicitly():
    with pytest.raises(ReviewCapabilityError):
        invoke(RecordingChatModel(replies=["{}"]))


def test_agent_client_disables_sdk_retries_so_framework_owns_attempts():
    client = ChatClient(base_url="http://model.invalid/v1", model_name="stub", api_key="test-placeholder")
    assert client.agent_model is client.agent_model
    assert client.agent_model.max_retries == 0


def test_local_text_inference_rejects_tools_before_loading_a_model(monkeypatch):
    monkeypatch.setattr(llm_server, "_ensure_model_loaded", lambda: pytest.fail("不应加载 GPU 模型"))
    request = llm_server.ChatCompletionRequest(
        messages=[{"role": "user", "content": "hello"}], tools=[{"type": "function"}]
    )
    with pytest.raises(HTTPException) as caught:
        asyncio.run(llm_server.create_chat_completion(request))
    assert caught.value.status_code == 400
    assert caught.value.detail["code"] == "tool_calling_not_supported"


@pytest.mark.parametrize(
    "values", [{"review_agent_max_steps": 0}, {"review_max_rounds": 6}, {"review_model_max_retries": -1}]
)
def test_invalid_execution_budgets_are_rejected_at_configuration_load(values):
    with pytest.raises(ValidationError):
        Settings(**values)

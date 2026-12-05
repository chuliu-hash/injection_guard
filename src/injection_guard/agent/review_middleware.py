"""框架执行扩展：任务期限、业务审计与安全错误反馈；不实现模型或工具执行循环。"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from openai import APIConnectionError, APIStatusError

from .review_errors import ReviewInvariantError, ReviewLimitError


def retryable_model_error(exc: Exception) -> bool:
    """仅重试连接故障、限流及服务端故障；鉴权和参数错误直接降级。"""
    return isinstance(exc, APIConnectionError) or (
        isinstance(exc, APIStatusError) and (exc.status_code in (408, 409, 429) or exc.status_code >= 500)
    )


def structured_error_feedback(context, exc: Exception) -> str:
    """由 ToolStrategy 调用；只反馈服务端校验提示，不回显原始模型内容。"""
    seen = set()
    pending = [exc]
    message = "结构化结果未通过 Schema 校验，请检查必填字段、类型和枚举。"
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        if isinstance(error, ReviewInvariantError):
            message = str(error)
            break
        pending.extend(
            item
            for item in (getattr(error, "source", None), error.__cause__, error.__context__)
            if isinstance(item, Exception)
        )
        # Pydantic 会把业务校验错误包在标准 ValidationError 的上下文内。
        errors = getattr(error, "errors", None)
        if callable(errors):
            for item in errors(include_input=False, include_url=False):
                wrapped = (item.get("ctx") or {}).get("error")
                if isinstance(wrapped, ReviewInvariantError):
                    pending.append(wrapped)
    context.runtime.event(context.role, "validation", "structured_output_rejected", "error", message)
    return message + " 请先完成必要的工具调查，再提交符合结构的结果；不得编造证据。"


class ReviewTelemetryMiddleware(AgentMiddleware):
    """在框架完成模型步骤后发布摘要；原始消息仅留在本次执行状态。"""

    def __init__(self, context, response_name: str, tool_names: set[str]):
        self.context = context
        self.response_name = response_name
        self.tool_names = tool_names

    def after_model(self, state, runtime) -> dict[str, Any] | None:
        context = self.context
        output = next((message for message in reversed(state["messages"]) if isinstance(message, AIMessage)), None)
        if output is None:
            return None
        names = [
            call["name"] if call["name"] in self.tool_names | {self.response_name} else "unknown_tool"
            for call in output.tool_calls
        ]
        context.runtime.event(context.role, "decision", "select_tools", "complete", "框架工具选择：" + "、".join(names))
        for name in names:
            if name == self.response_name:
                context.runtime.record_tool_call(context.role, name)
                accepted = state.get("structured_response") is not None
                context.runtime.event(
                    context.role,
                    "structured_output",
                    name,
                    "complete" if accepted else "error",
                    "框架已校验结构化结果" if accepted else "框架已反馈结构或业务校验错误",
                )
        return None


class ReviewExecutionMiddleware(AgentMiddleware):
    """只接入任务生命周期、审计和安全错误边界，执行由框架 handler 完成。"""

    def __init__(self, context):
        self.context = context

    def wrap_model_call(self, request, handler):
        context = self.context
        timeout = context.runtime.record_model_attempt(context.role)
        response = handler(
            request.override(
                model_settings={
                    **request.model_settings,
                    "temperature": 0.0,
                    "max_tokens": 1024,
                    "timeout": timeout,
                    "parallel_tool_calls": False,
                }
            )
        )
        context.runtime.record_model_decision(context.role)
        return response

    def wrap_tool_call(self, request, handler):
        context = self.context
        with context._lock:
            context.runtime.check_active()
            name = request.tool.name if request.tool is not None else "unknown_tool"
            context.runtime.record_tool_call(context.role, name)
            context.runtime.event(context.role, "tool", name, "running", "框架正在执行工具")
            try:
                result = handler(request)
            except ReviewLimitError:
                raise
            except Exception:
                result = ToolMessage(
                    content="工具暂不可用，请使用已有依据或保留不确定性，不得编造工具观察。",
                    tool_call_id=request.tool_call["id"],
                    name=name,
                    status="error",
                )
            failed = isinstance(result, ToolMessage) and result.status == "error"
            context.runtime.event(
                context.role,
                "tool",
                name,
                "error" if failed else "complete",
                "工具未完成，框架已返回错误反馈" if failed else "工具已执行并返回真实观察",
            )
            return result

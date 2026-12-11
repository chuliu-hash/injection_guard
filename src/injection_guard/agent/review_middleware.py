"""框架执行扩展：任务期限、业务审计与安全错误反馈；不实现模型或工具执行循环。"""

from __future__ import annotations

from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, ToolMessage
from openai import APIConnectionError, APIStatusError

from .review_errors import ReviewInvariantError, ReviewLimitError


def retryable_model_error(exc: Exception) -> bool:
    """仅重试连接故障、限流及服务端故障；鉴权和参数错误直接降级。"""
    # 连接错误、超时/冲突/限流和 5xx 可能暂时恢复；401/403、一般 4xx 不靠重复请求解决。
    return isinstance(exc, APIConnectionError) or (
        isinstance(exc, APIStatusError) and (exc.status_code in (408, 409, 429) or exc.status_code >= 500)
    )


def structured_error_feedback(context, exc: Exception) -> str:
    """由 ToolStrategy 调用；只反馈服务端校验提示，不回显原始模型内容。"""
    # 框架和 Pydantic 可能多层包装异常：沿异常链寻找服务端业务提示，并用 seen 防止循环。
    seen = set()
    pending = [exc]
    message = "结构化结果未通过 Schema 校验，请检查必填字段、类型和枚举。"
    while pending:
        # 步骤 1：遍历异常包装链；同一个异常对象可能多路引用，先去重以防循环。
        error = pending.pop()
        # 已处理过的异常跳过，避免 cause/context 互引时无限遍历。
        if id(error) in seen:
            continue
        seen.add(id(error))
        # 找到服务端定义的业务错误后优先使用其补查提示，不再暴露底层框架异常文本。
        if isinstance(error, ReviewInvariantError):
            message = str(error)
            break
        # 步骤 2：只把真正异常对象加入待查列表，忽略缺失的 source/cause/context。
        pending.extend(
            item
            for item in (getattr(error, "source", None), error.__cause__, error.__context__)
            if isinstance(item, Exception)
        )
        # Pydantic 会把业务校验错误包在标准 ValidationError 的上下文内。
        errors = getattr(error, "errors", None)
        # 仅带有可调用 errors 方法时按 Pydantic 校验错误展开，兼容其他异常类型。
        if callable(errors):
            # 不把校验失败时的完整输入回传给模型或公开活动记录。
            for item in errors(include_input=False, include_url=False):
                wrapped = (item.get("ctx") or {}).get("error")
                # 校验上下文里的其他对象不能直接公开，仅取专用业务错误继续检查。
                if isinstance(wrapped, ReviewInvariantError):
                    pending.append(wrapped)
    # 步骤 3：记录一次提交被拒事件，并将安全补查提示交还 ToolStrategy 继续预算内修正。
    context.review_runtime.event(context.role, "validation", "structured_output_rejected", "error", message)
    return message + " 请先完成必要的工具调查，再提交符合结构的结果；不得编造证据。"


class ReviewTelemetryMiddleware(AgentMiddleware):
    """在框架完成模型步骤后发布摘要；原始消息仅留在本次执行状态。"""

    def __init__(self, context, response_name: str, tool_names: set[str]):
        self.context = context
        self.response_name = response_name
        self.tool_names = tool_names

    def after_model(self, state, runtime) -> dict[str, Any] | None:
        # 只读取最新 AIMessage 的工具选择；普通自然语言不被视为已执行工具。
        context = self.context
        output = next((message for message in reversed(state["messages"]) if isinstance(message, AIMessage)), None)
        # 这一阶段没有模型消息则无可记录的决策，直接返回，不编造工具活动。
        if output is None:
            return None
        # 未知名称统一归一化，防止把模型随意生成的内容直接写进活动工具名称。
        names = [
            call["name"] if call["name"] in self.tool_names | {self.response_name} else "unknown_tool"
            for call in output.tool_calls
        ]
        context.review_runtime.event(context.role, "decision", "select_tools", "complete", "框架工具选择：" + "、".join(names))
        # 逐个记录结构化提交；普通业务工具的执行记录由 wrap_tool_call 产生，避免重复记账。
        for name in names:
            # 名字与本角色报告 Schema 一致，才属于 ToolStrategy 的结构化提交。
            if name == self.response_name:
                # ToolStrategy 的报告提交不是普通业务工具，需要在此补记一次提交工具活动。
                context.review_runtime.record_tool_call(context.role, name)
                # 依据当前框架状态标记是否已接受，不只凭模型发出了提交调用就宣告报告成功。
                accepted = state.get("structured_response") is not None
                context.review_runtime.event(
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
        # 步骤 1：检查期限并登记网络尝试；步骤 2：覆盖单次调用约束，再交给框架 handler。
        context = self.context
        # 重试中间件每次真实网络尝试都会经过这里，尝试次数与成功返回的决策次数分开统计。
        timeout = context.review_runtime.record_model_attempt(context.role)
        response = handler(
            request.override(
                model_settings={
                    **request.model_settings,
                    "temperature": 0.0,
                    "max_tokens": 1024,
                    "timeout": timeout,
                    # 同一角色内顺序执行工具，便于查阅/核验前置状态保持明确；
                    # 不影响团队图把两位专家分派到并行分支。
                    "parallel_tool_calls": False,
                }
            )
        )
        # 步骤 3：handler 正常返回才累加决策数；抛出连接异常的尝试不被当成成功决策。
        context.review_runtime.record_model_decision(context.role)

        return response

    def wrap_tool_call(self, request, handler):
        # 步骤 1：取得本角色上下文锁，检查任务是否有效，登记工具次数并发布 running。
        context = self.context
        with context._lock:
            # 锁只覆盖当前角色的工具上下文；任务共享计数与报告还有 runtime 自己的锁。
            context.review_runtime.check_active()
            # 框架未解析到工具实例时使用占位名，避免访问 None，也不采信任意模型文本作名称。
            name = request.tool.name if request.tool is not None else "unknown_tool"
            context.review_runtime.record_tool_call(context.role, name)
            context.review_runtime.event(context.role, "tool", name, "running", "框架正在执行工具")
            try:
                # 步骤 2：由框架实际执行工具并包装观察；这里不手动解释模型动作文本。
                result = handler(request)
            except ReviewLimitError:
                # 预算耗尽或任务结束必须停止，不能转换成可继续尝试的普通工具错误。
                raise
            except Exception:
                # 只返回服务端定义的错误反馈，不回显异常中的凭据、原始响应等内部内容。
                result = ToolMessage(
                    content="工具暂不可用，请使用已有依据或保留不确定性，不得编造工具观察。",
                    tool_call_id=request.tool_call["id"],
                    name=name,
                    status="error",
                )

            # 步骤 3：工具可能返回错误消息而不抛异常，必须检查状态才能如实记录失败活动。
            failed = isinstance(result, ToolMessage) and result.status == "error"
            context.review_runtime.event(
                context.role,
                "tool",
                name,
                "error" if failed else "complete",
                "工具未完成，框架已返回错误反馈" if failed else "工具已执行并返回真实观察",
            )
            return (
                result)

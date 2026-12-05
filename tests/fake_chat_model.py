"""测试用 LangChain 假 ChatModel：记录消息与调用参数，按预设回复返回，不发网络请求。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class RecordingChatModel(BaseChatModel):
    """把每次调用的 messages / kwargs 记进 ``calls``，并弹出 ``replies`` 作为回复。"""

    replies: List[str] = Field(default_factory=list)
    logprob_values: List[Optional[float]] = Field(default_factory=list)
    raise_exc: Any = None
    calls: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "recording-stub"

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        if self.raise_exc is not None:
            raise self.raise_exc

        content = self.replies.pop(0) if self.replies else ""
        metadata: Dict[str, Any] = {}
        if self.logprob_values:
            logprob = self.logprob_values.pop(0)
            if logprob is not None:
                # 与 OpenAI 兼容服务返回的 choices[0].logprobs 结构一致
                metadata["logprobs"] = {
                    "content": [{"token": content[:4] or "tok", "logprob": logprob, "top_logprobs": []}]
                }
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content, response_metadata=metadata))])


def prompt_text(messages: Sequence[BaseMessage]) -> str:
    """把消息列表拼成纯文本，便于断言 prompt 内容。"""
    parts = []
    for message in messages:
        content = message.content
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)


class NativeToolChatModel(BaseChatModel):
    """原生工具协议测试桩；生产框架真实绑定工具、执行 ToolNode 并解析 ToolStrategy。"""

    responses: List[Any] = Field(default_factory=list)
    calls: List[Dict[str, Any]] = Field(default_factory=list)
    bindings: List[Dict[str, Any]] = Field(default_factory=list)
    before_response: Any = None

    @property
    def _llm_type(self) -> str:
        return "native-tool-recording-stub"

    @property
    def messages(self):
        return [call["messages"] for call in self.calls]

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        from langchain_core.utils.function_calling import convert_to_openai_tool

        schemas = [convert_to_openai_tool(tool) for tool in tools]
        self.bindings.append({"tools": schemas, "tool_choice": tool_choice, **kwargs})
        return self.bind(tools=schemas, tool_choice=tool_choice, **kwargs)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.calls.append({"messages": list(messages), "kwargs": dict(kwargs)})
        if self.before_response is not None:
            self.before_response(len(self.calls))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        message = response if isinstance(response, AIMessage) else AIMessage(content=response)
        return ChatResult(generations=[ChatGeneration(message=message)])


def tool_action(name: str, **args) -> AIMessage:
    """构造模型真实返回的 AIMessage.tool_calls，不通过文本 JSON 模拟。"""
    import uuid

    return AIMessage(
        content="", tool_calls=[{"name": name, "args": args, "id": str(uuid.uuid4()), "type": "tool_call"}]
    )

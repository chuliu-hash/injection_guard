"""本地推理服务的 OpenAI 兼容数据模型与结构化 JSON 适配。"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ChatMessage(BaseModel):
    """OpenAI 对话中的单条消息。"""

    role: str
    content: str


class LogprobContent(BaseModel):
    """单个生成 token 的对数概率信息。"""

    token: str
    logprob: float


class ChoiceLogprobs(BaseModel):
    """单个 completion choice 的 token 概率列表。"""

    content: List[LogprobContent]


class ChatCompletionRequest(BaseModel):
    """兼容 OpenAI Chat Completions 的本地推理请求。"""

    messages: List[ChatMessage]
    model: str = "AI"
    max_tokens: Optional[int] = 1024
    # 较新的客户端发送 max_completion_tokens；同时提供时优先使用此字段。
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = 0.9
    # 本地实现会把正向 penalty 近似映射为 repetition_penalty。
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0
    seed: Optional[int] = None
    n: Optional[int] = 1
    stream: Optional[bool] = False
    logprobs: Optional[bool] = False
    top_logprobs: Optional[int] = None
    # 支持 json_object / json_schema 的提示词适配，不提供 logits 级约束解码。
    response_format: Optional[Dict[str, Any]] = None
    # 当前本地服务不执行原生工具调用；API 层会显式返回不支持错误。
    tools: Optional[List[Dict[str, Any]]] = None

    def effective_max_tokens(self) -> Optional[int]:
        """返回请求长度上限，并兼容 OpenAI 两种 token 字段名。"""
        if self.max_completion_tokens is not None:
            return self.max_completion_tokens
        return self.max_tokens


def json_instruction(response_format: Optional[Dict[str, Any]], *, strict: bool = False) -> Optional[str]:
    """将 OpenAI 的 ``response_format`` 转成模型可理解的 JSON 输出约束指令。"""
    if not response_format:
        return None
    format_type = str(response_format.get("type") or "").lower()
    if format_type not in {"json_object", "json_schema"}:
        return None

    parts = ["你必须只输出一个合法的 JSON 值，不要输出任何解释、Markdown 代码块标记或多余文字。"]
    if format_type == "json_schema":
        schema_spec = response_format.get("json_schema") or {}
        schema = schema_spec.get("schema") if isinstance(schema_spec, dict) else None
        if schema is None and isinstance(schema_spec, dict):
            schema = schema_spec
        if schema:
            parts.append("输出的 JSON 必须严格符合以下 JSON Schema：")
            parts.append(json.dumps(schema, ensure_ascii=False))
    if strict:
        parts.append("上一次输出不是合法 JSON。这次必须从第一个字符就是 { 或 [，并输出完整闭合的 JSON。")
    return "\n".join(parts)


def extract_json_text(text: str) -> Optional[str]:
    """从模型回复中提取 JSON 候选文本，支持代码块包装和前后说明。"""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    if not stripped:
        return None

    starts = [index for index in (stripped.find("{"), stripped.find("[")) if index >= 0]
    if not starts:
        return None
    start = min(starts)
    end = max(stripped.rfind("}"), stripped.rfind("]"))
    if end <= start:
        return None
    return stripped[start : end + 1]


def is_valid_json(text: str) -> bool:
    """检查模型文本中是否包含可解析的 JSON 值。"""
    candidate = extract_json_text(text)
    if candidate is None:
        return False
    try:
        json.loads(candidate)
    except (TypeError, ValueError):
        return False
    return True


def messages_with_json_instruction(request: ChatCompletionRequest) -> List[ChatMessage]:
    """按请求的结构化输出模式，在消息末尾追加 JSON 约束。"""
    instruction = json_instruction(request.response_format)
    if instruction is None:
        return list(request.messages)
    return [*request.messages, ChatMessage(role="user", content=instruction)]


class ChatCompletionChoice(BaseModel):
    """OpenAI completion 响应中的一个候选项。"""

    index: int
    message: ChatMessage
    logprobs: Optional[ChoiceLogprobs] = None
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    """请求与生成 token 的用量统计。"""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI 兼容的非流式 completion 响应。"""

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: UsageInfo


# 旧私有辅助名称仍在模块内部使用，也供历史单测和调用方兼容。
_json_instruction = json_instruction
_json_text = extract_json_text
_is_valid_json = is_valid_json
_messages_with_json_instruction = messages_with_json_instruction


__all__ = [
    "ChatCompletionChoice",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ChatMessage",
    "ChoiceLogprobs",
    "LogprobContent",
    "UsageInfo",
    "extract_json_text",
    "is_valid_json",
    "json_instruction",
    "messages_with_json_instruction",
]

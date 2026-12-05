"""防御流水线各节点共享的类型与辅助函数。

本模块不负责推进状态图，只定义节点执行所需的服务接口，以及流事件、配置和检测结果
的统一处理方式。将这些约定集中在一处，便于按相同接口实现和测试每个阶段。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterator, List, Optional, Protocol, Union

from ..errors import DetectionError
from ..services.chat_client import ChatStreamDelta
from .state import PipelineState

logger = logging.getLogger(__name__)


class PipelineSteps(Protocol):
    """流水线各阶段的实际执行者（由 ``DefenseService`` 实现）。"""

    def _run_input_detection_guarded(self, **kwargs: Any) -> Dict[str, Any]: ...

    def _run_output_detection_guarded(self, **kwargs: Any) -> Any: ...

    def _run_rag(self, user_input: str) -> Dict[str, Any]: ...

    def _run_review_agent(
        self,
        *,
        role: str,
        payload: Dict[str, Any],
        user_input: str,
        retrieved_contexts: List[Dict[str, str]],
        chat_options: Optional[Dict[str, Any]] = None,
        context: Optional[Any] = None,
    ) -> Dict[str, Any]: ...

    def _run_chat_guarded(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str: ...

    def _run_chat_stream_guarded(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator[Union[str, ChatStreamDelta]]: ...


def emit_event(state: PipelineState, event: str, data: Any) -> None:
    """在流式模式下发送 SSE 事件；同步调用节点时安静地跳过。"""
    if not state.get("stream"):
        return

    from langgraph.config import get_stream_writer

    try:
        writer = get_stream_writer()
    except Exception:  # noqa: BLE001 - 直接调用节点测试时可能没有 LangGraph 事件通道
        logger.debug("[流式] 无 stream writer，跳过事件 %s", event)
        return
    writer({"event": event, "data": data})


def cancel_event_from_config(config: Optional[Dict[str, Any]]) -> Any:
    """读取客户端断流时由编排层注入的取消信号。"""
    configurable = (config or {}).get("configurable") or {}
    return configurable.get("cancel_event")


def chat_options_from_config(config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """读取聊天运行参数，避免凭据进入可能被检查点持久化的状态。"""
    configurable = (config or {}).get("configurable") or {}
    options = configurable.get("chat_options")
    return dict(options) if isinstance(options, dict) else {}


def detection_payload(result: Any) -> Dict[str, Any]:
    """将输出检测对象转换为状态和 SSE 共用的公开字段。"""
    return {
        "is_safe": result.is_safe,
        "failed_rules": result.failed_rules,
        "total_rules": result.total_rules,
    }


def normalize_stream_delta(item: Union[str, ChatStreamDelta]) -> ChatStreamDelta:
    """兼容旧版纯字符串增量和新版带生成 token 数的增量。"""
    if isinstance(item, ChatStreamDelta):
        return item
    return ChatStreamDelta(content=str(item), generated_tokens=None)


def should_skip_output_detection(state: PipelineState) -> bool:
    """判断高置信输入是否允许跳过输出检测。

    流式增量检测和生成后的收尾检测必须共用此判断，否则可能出现收尾检测已跳过、
    流式过程中却仍然执行检测的策略不一致。
    """
    if not state.get("skip_output_when_high_confidence"):
        return False
    input_detection = state.get("input_detection") or {}
    return input_detection.get("p_safe", 0.0) >= state.get("safe_skip_threshold", 1.0)


def detection_retry_policy(steps: PipelineSteps) -> Any:
    """创建检测节点的重试策略；返回 ``None`` 表示关闭重试。

    仅重试 ``DetectionError``。``ServiceBusyError`` 表示并发名额不足，应快速返回 503；
    重试这类错误会放大负载，因此不纳入策略。
    """
    max_attempts = int(getattr(getattr(steps, "settings", None), "detect_node_max_attempts", 2) or 1)
    if max_attempts <= 1:
        return None

    from langgraph.types import RetryPolicy

    return RetryPolicy(
        max_attempts=max_attempts,
        initial_interval=0.3,
        backoff_factor=2.0,
        retry_on=DetectionError,
    )

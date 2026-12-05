"""主防御流水线的公开入口。

具体职责按模块拆分：

- ``pipeline_nodes``：输入检测、RAG、输出检测与条件路由；
- ``pipeline_generation``：同步回复生成与流式增量安全检测；
- ``pipeline_graph``：状态图装配、错误重试和节点追踪；
- ``pipeline_support``：节点协议及共享运行时辅助函数。

本模块保留原有导入路径，避免服务代码和测试因内部重构而需要同步迁移。
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..observability import new_trace, trace_payload
from .pipeline_generation import generation_node
from .pipeline_graph import build_defense_graph, build_review_graph
from .pipeline_nodes import (
    input_detection_node,
    output_detection_node,
    rag_retrieval_node,
    route_after_input,
    route_after_policy,
    skip_policy_node,
)
from .pipeline_support import PipelineSteps
from .state import PipelineState


class DefenseAgent:
    """主防御图的同步与流式执行封装。"""

    def __init__(
        self,
        steps: PipelineSteps,
        *,
        checkpointer: Optional[Any] = None,
        interrupt_before: Optional[List[str]] = None,
    ) -> None:
        self._steps = steps
        self.graph = build_defense_graph(steps, checkpointer=checkpointer, interrupt_before=interrupt_before)

    def run(
        self,
        payload: Dict[str, Any],
        *,
        thread_id: Optional[str] = None,
        trace: Optional[Any] = None,
        chat_options: Optional[Dict[str, Any]] = None,
    ) -> PipelineState:
        """同步执行完整流水线，并将线程与追踪信息附加到最终状态。"""
        trace = trace or new_trace(thread_id=thread_id)
        config = {
            "configurable": {
                "thread_id": trace.thread_id,
                "trace": trace,
                "chat_options": chat_options or {},
            }
        }
        final = self.graph.invoke(dict(payload), config=config)
        result = dict(final)
        result["thread_id"] = trace.thread_id
        result["trace"] = trace_payload(trace)
        return result

    def stream(
        self,
        payload: Dict[str, Any],
        cancel_event: Optional[Any] = None,
        *,
        thread_id: Optional[str] = None,
        trace: Optional[Any] = None,
        chat_options: Optional[Dict[str, Any]] = None,
    ) -> Iterator[Tuple[str, Any]]:
        """流式执行并逐个产出 ``(event, data)``。

        图节点通过 LangGraph 自定义事件发送检测、RAG 和回复增量；图结束后统一补发
        ``done`` 事件。客户端断开时，取消信号由生成节点在下一个模型增量处处理。
        """
        trace = trace or new_trace(thread_id=thread_id)
        config = {
            "configurable": {
                "cancel_event": cancel_event,
                "thread_id": trace.thread_id,
                "trace": trace,
                "chat_options": chat_options or {},
            }
        }
        final: Optional[PipelineState] = None
        for mode, chunk in self.graph.stream(dict(payload), config=config, stream_mode=["custom", "values"]):
            if mode == "custom":
                yield chunk["event"], chunk["data"]
            elif mode == "values":
                final = chunk

        state: PipelineState = final if final is not None else dict(payload)
        yield (
            "done",
            {
                "is_safe": bool(state.get("is_safe", False)),
                "stopped_at": state.get("stopped_at"),
                "model_response": state.get("model_response"),
                "thread_id": trace.thread_id,
                "trace": trace_payload(trace),
            },
        )


__all__ = [
    "DefenseAgent",
    "PipelineSteps",
    "PipelineState",
    "build_defense_graph",
    "build_review_graph",
    "generation_node",
    "input_detection_node",
    "output_detection_node",
    "rag_retrieval_node",
    "route_after_input",
    "route_after_policy",
    "skip_policy_node",
]

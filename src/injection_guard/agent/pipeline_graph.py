"""防御状态图的装配与节点级追踪。"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from ..observability import node_span, record_node, trace_from_config
from .pipeline_generation import generation_node
from .pipeline_nodes import (
    input_detection_node,
    output_detection_node,
    rag_retrieval_node,
    route_after_input,
    route_after_policy,
    skip_policy_node,
)
from .pipeline_support import PipelineSteps, detection_retry_policy
from .state import PipelineState


def _bind_node(
    node: Callable[..., PipelineState], steps: PipelineSteps
) -> Callable[[PipelineState, RunnableConfig], PipelineState]:
    """为状态图节点注入服务依赖，并记录每次执行的时长与错误状态。"""

    def runner(state: PipelineState, config: RunnableConfig) -> PipelineState:
        started = time.perf_counter()
        trace = trace_from_config(config)
        node_name = node.__name__.removesuffix("_node")
        try:
            with node_span(node_name):
                result = node(state, steps, config)
        except Exception as exc:
            record_node(trace, node_name, started, status="error", error=exc)
            raise
        record_node(trace, node_name, started)
        return result

    runner.__name__ = node.__name__
    return runner


def build_defense_graph(
    steps: PipelineSteps,
    *,
    checkpointer: Optional[Any] = None,
    interrupt_before: Optional[List[str]] = None,
):
    """构建并编译主防御图。

    安全输入按“输入检测 → RAG → 回复生成 → 输出检测”执行；不安全输入会在输入检测
    后直接结束，让 API 能立即返回拦截结果并异步启动独立的多智能体研判。
    """
    builder = StateGraph(PipelineState)
    retry_policy = detection_retry_policy(steps)
    builder.add_node("input_detection", _bind_node(input_detection_node, steps), retry_policy=retry_policy)
    builder.add_node("rag_retrieval", _bind_node(rag_retrieval_node, steps))
    builder.add_node("generation", _bind_node(generation_node, steps))
    builder.add_node("skip_policy", _bind_node(skip_policy_node, steps))
    builder.add_node("output_detection", _bind_node(output_detection_node, steps), retry_policy=retry_policy)

    builder.add_edge(START, "input_detection")
    builder.add_conditional_edges(
        "input_detection",
        route_after_input,
        {"stop": END, "rag": "rag_retrieval"},
    )
    builder.add_edge("rag_retrieval", "generation")
    builder.add_edge("generation", "skip_policy")
    builder.add_conditional_edges(
        "skip_policy", route_after_policy, {"stop": END, "output_detection": "output_detection"}
    )
    builder.add_edge("output_detection", END)
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def build_review_graph(steps: PipelineSteps):
    """构建与主会话隔离的后台多智能体研判图。"""
    from .review_graph import build_review_team_graph

    return build_review_team_graph(steps)

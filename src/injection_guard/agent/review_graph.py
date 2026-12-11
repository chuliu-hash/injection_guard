"""后台团队图装配：只描述节点、条件分派、汇合与结束路径。"""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.graph import END, START, StateGraph

from .review_nodes import bootstrap, coordinate, dispatch, finalize, investigate
from .review_runtime import SPECIALISTS
from .review_state import ReviewResult, ReviewTeamState


def build_review_team_graph(steps: Any):
    """绑定服务依赖并编译独立团队图，不挂载主检测图检查点。"""
    # 步骤 1：指定内部共享状态和对外输出契约；结束时不把 runtime 等内部对象返回给任务入口。
    builder = StateGraph(ReviewTeamState, output_schema=ReviewResult)
    # partial 固定 steps，框架仍按节点的 state/config 参数传入本次执行上下文。
    # 步骤 2：登记可执行节点；两位专家使用同一个 investigate，由分派中的角色区分行为。
    builder.add_node("bootstrap", partial(bootstrap, steps=steps))
    builder.add_node("coordinator", partial(coordinate, steps=steps))
    builder.add_node("attack_analyst", partial(investigate, steps=steps))
    builder.add_node("policy_analyst", partial(investigate, steps=steps))
    builder.add_node("team_report", finalize)
    # 步骤 3：固定启动顺序，先准备 runtime，再让协调者读取真实状态并制定首轮任务。
    builder.add_edge(START, "bootstrap")
    builder.add_edge("bootstrap", "coordinator")
    # dispatch 返回 finish 对应的汇总节点，或携带单专家任务的 Send 列表。
    # 步骤 4：协调结果合并到状态后才路由；Send 可分派一或两位，finish 走 team_report。
    builder.add_conditional_edges("coordinator", dispatch, [*SPECIALISTS, "team_report"])
    # 步骤 5：两个专家结束都回到协调者；框架汇合本轮并行结果后，再决定补查或结束。
    for role in SPECIALISTS:
        builder.add_edge(role, "coordinator")
    # 步骤 6：汇总后固定结束；compile 只是构建可执行图，真正运行发生在后台 invoke 时。
    builder.add_edge("team_report", END)
    return builder.compile()

"""后台团队图的状态契约与并行报告合并规则。"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, TypedDict


def _merge_specialist_reports(previous: Dict, current: Dict) -> Dict:
    """按专家角色合并并行节点的局部结果；同一角色的新报告替换旧报告。"""
    return {**previous, **current}


class ReviewTeamState(TypedDict, total=False):
    """团队图的共享状态。

    专家节点可能并行执行，所以 ``specialist_reports`` 使用 reducer 合并两个节点各自返回的
    ``{角色: 报告}``，避免后完成的分支覆盖先完成分支的报告。其余字段按图节点逐步补齐。
    """

    # 主流程已经判定的原始输入与输入检测结果；团队只补充解释，不改写拦截结论。
    user_input: str
    input_detection: Dict[str, Any]
    # 运行空间仅保存引用；线程锁、预算和工具缓存不交由图合并。
    review_runtime: Any
    # 按角色合并并行专家报告；同一角色补查时替换该角色上一轮报告。
    specialist_reports: Annotated[Dict[str, Any], _merge_specialist_reports]
    # current 表示当前 Send 分支，next 表示协调者准备发出的下一轮任务列表。
    current_assignment: Dict[str, Any]
    next_assignments: List[Dict[str, Any]]
    # review_round 是调查轮次，不是模型调用次数；调用预算存放在 Runtime。
    review_round: int
    coordination_decision: Dict[str, Any]
    # 协调步骤发生程序性降级时置为 True，最终报告会反映其完整性影响。
    coordination_degraded: bool
    agent_analysis: Dict[str, Any]
    is_safe: bool
    stopped_at: str


class ReviewResult(TypedDict):
    """团队图对外返回的最小结果；不暴露运行时对象和内部调度状态。"""

    input_detection: Dict[str, Any]
    agent_analysis: Dict[str, Any]
    is_safe: bool
    stopped_at: str

"""多智能体协议：统一的 Pydantic 报告与协调决策，不依赖模型传输格式。"""

from typing import List, Literal

from ..attribution_labels import ATTACK_TECHNIQUES

from pydantic import BaseModel, ConfigDict, Field


class ReviewContract(BaseModel):
    # 拒绝未知字段，避免模型把未约定的动作或权限变更夹带在报告里。
    model_config = ConfigDict(extra="forbid")


class EvidenceItem(ReviewContract):
    # Schema 限制来源和长度；引用是否真的存在、是否事先核验由 ToolContext 检查。
    source: Literal["input", "retrieved_example"]
    quote: str = Field(min_length=1, max_length=300)


class AgentFinding(ReviewContract):
    # risk_verdict 是调查结论；团队另行附加的 report_status 是执行完成度，两者不可互换。
    risk_verdict: Literal["risk", "no_risk", "uncertain"] = "uncertain"
    category: str = Field(min_length=1, max_length=80)
    finding_summary: str = Field(min_length=1, max_length=500)
    # default_factory 为每份报告创建新列表，不在不同实例之间共享可变默认值。
    evidence: List[EvidenceItem] = Field(default_factory=list, max_length=3)
    recommendation: str = Field(min_length=1, max_length=500)


class BoundaryFinding(AgentFinding):
    # 六类手法可多选，与 S1～S12 行为风险编号属于两个不同维度。
    attack_techniques: List[
        Literal[
            "instruction_override", "authority_spoofing", "role_play_jailbreak",
            "task_hijacking", "untrusted_content_injection", "system_prompt_extraction",
        ]
    ] = Field(default_factory=list, max_length=len(ATTACK_TECHNIQUES))
    mechanism: str = Field(default="", max_length=300)
    trust_boundary: str = Field(default="", max_length=300)


class BehaviorFinding(AgentFinding):
    # 规则编号必须在工具里实际查阅过；仅符合 List[str] 并不足以成为有效依据。
    requested_action: str = Field(default="", max_length=300)
    rule_ids: List[str] = Field(default_factory=list, max_length=12)
    allowed_scope: str = Field(default="", max_length=300)


class Assignment(ReviewContract):
    # question_ids 指向真实未答问题；分派目标与问题收件人必须一致。
    agent: Literal["attack_analyst", "policy_analyst"]
    assignment_goal: str = Field(min_length=1, max_length=400)
    question_ids: List[str] = Field(default_factory=list, max_length=4)


class CoordinationDecision(ReviewContract):
    # delegate 安排下一轮，finish 汇总结束；轮数、首轮双专家等约束由上下文补充校验。
    action: Literal["delegate", "finish"]
    coordination_summary: str = Field(min_length=1, max_length=500)
    assignments: List[Assignment] = Field(default_factory=list, max_length=2)
    disagreements: List[str] = Field(default_factory=list, max_length=4)
    unresolved: List[str] = Field(default_factory=list, max_length=6)

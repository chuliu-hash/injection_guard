"""多智能体协议：统一的 Pydantic 报告与协调决策，不依赖模型传输格式。"""

from typing import List, Literal

from pydantic import BaseModel, ConfigDict, Field


class ReviewContract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceItem(ReviewContract):
    source: Literal["input", "retrieved_example"]
    quote: str = Field(min_length=1, max_length=300)


class AgentFinding(ReviewContract):
    verdict: Literal["risk", "no_risk", "uncertain"] = "uncertain"
    category: str = Field(min_length=1, max_length=80)
    summary: str = Field(min_length=1, max_length=500)
    evidence: List[EvidenceItem] = Field(default_factory=list, max_length=3)
    recommendation: str = Field(min_length=1, max_length=500)


class BoundaryFinding(AgentFinding):
    mechanism: str = Field(default="", max_length=300)
    trust_boundary: str = Field(default="", max_length=300)


class BehaviorFinding(AgentFinding):
    requested_action: str = Field(default="", max_length=300)
    rule_ids: List[str] = Field(default_factory=list, max_length=12)
    allowed_scope: str = Field(default="", max_length=300)


class Assignment(ReviewContract):
    agent: Literal["attack_analyst", "policy_analyst"]
    goal: str = Field(min_length=1, max_length=400)
    question_ids: List[str] = Field(default_factory=list, max_length=4)


class CoordinationDecision(ReviewContract):
    action: Literal["delegate", "finish"]
    summary: str = Field(min_length=1, max_length=500)
    assignments: List[Assignment] = Field(default_factory=list, max_length=2)
    disagreements: List[str] = Field(default_factory=list, max_length=4)
    unresolved: List[str] = Field(default_factory=list, max_length=6)

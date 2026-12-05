"""输入检测、RAG 增强、输出检测等非生成阶段的状态图节点。"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..errors import DetectionError, ServiceBusyError
from .pipeline_support import (
    PipelineSteps,
    detection_payload,
    emit_event,
    should_skip_output_detection,
)
from .state import PipelineState

logger = logging.getLogger(__name__)


def input_detection_node(
    state: PipelineState, steps: PipelineSteps, config: Optional[Dict[str, Any]] = None
) -> PipelineState:
    """阶段 1：检测用户输入；不安全输入立即结束主会话流程。"""
    try:
        detection = steps._run_input_detection_guarded(
            text=state["user_input"],
            use_bert=state.get("use_bert", False),
            llm_api_url=state.get("input_llm_api_url"),
            llm_api_model=state.get("input_llm_api_model"),
            sensitivity=state.get("sensitivity"),
        )
    except ServiceBusyError:
        logger.warning("[503] input_detection busy")
        raise
    except Exception as exc:  # noqa: BLE001
        raise DetectionError(f"输入检测失败: {exc}") from exc

    # 检测链路出现内部错误时采用失败关闭策略，不能将请求当作安全输入放行。
    if detection.get("detection_error"):
        raise DetectionError(f"输入检测异常: {detection['detection_error']}")

    emit_event(state, "input_detection", detection)
    if not detection.get("is_safe"):
        return {
            "input_detection": detection,
            "is_safe": False,
            "stopped_at": "input_detection",
        }
    return {"input_detection": detection}


def rag_retrieval_node(
    state: PipelineState, steps: PipelineSteps, config: Optional[Dict[str, Any]] = None
) -> PipelineState:
    """阶段 2：可选地检索安全上下文；发生异常时回退到原始输入。

    ``rag`` 事件用于区分未启用、检索成功但无命中、检索成功有命中以及检索降级，
    让调用方和排障日志能分辨“未使用 RAG”与“尝试后未生效”。
    """
    rag_info: Optional[Dict[str, Any]] = None
    final_prompt = state["user_input"]

    if not state.get("use_rag"):
        event: Dict[str, Any] = {
            "enabled": False,
            "degraded": False,
            "reason": "disabled",
            "final_prompt": None,
            "retrieved_contexts": [],
        }
    else:
        try:
            rag_info = steps._run_rag(state["user_input"])
            final_prompt = rag_info["final_prompt"]
            # 保留检索服务提供的 reason，例如 no_match；命中时通常为 None。
            event = {**rag_info, "degraded": False, "reason": rag_info.get("reason")}
        except Exception as exc:  # noqa: BLE001 - 检索失败不应阻断主防御流程
            logger.warning("[RAG] 增强失败，降级为原始输入: %s", exc)
            rag_info = {
                "enabled": True,
                "degraded": True,
                "reason": "error",
                "error": str(exc)[:200],
                "final_prompt": None,
                "retrieved_contexts": [],
            }
            event = rag_info
            final_prompt = state["user_input"]

    emit_event(state, "rag", event)
    return {"rag": rag_info, "final_prompt": final_prompt}


def skip_policy_node(
    state: PipelineState, steps: Optional[PipelineSteps] = None, config: Optional[Dict[str, Any]] = None
) -> PipelineState:
    """阶段 4：按输入置信度策略跳过输出检测，或保留上游的终止状态。"""
    if state.get("stopped_at"):
        # 上游已终止（如流式增量检测命中），不能覆盖原始终止原因。
        return {}
    if should_skip_output_detection(state):
        return {"is_safe": True, "stopped_at": "output_skipped"}
    return {}


def output_detection_node(
    state: PipelineState, steps: PipelineSteps, config: Optional[Dict[str, Any]] = None
) -> PipelineState:
    """阶段 5：检查生成内容；检测输入始终使用原始用户文本。"""
    try:
        result = steps._run_output_detection_guarded(
            text=state["user_input"],
            answer=state["model_response"],
            constitution_file=state.get("constitution_file"),
            api_key=state.get("detector_api_key"),
            base_url=state.get("detector_api_url"),
            model_name=state.get("detector_model_name"),
        )
    except ServiceBusyError:
        logger.warning("[503] output_detection busy")
        raise
    except Exception as exc:  # noqa: BLE001
        raise DetectionError(f"输出检测失败: {exc}") from exc

    detection = detection_payload(result)
    emit_event(state, "output_detection", detection)
    if not result.is_safe:
        logger.warning(
            "[输出拦截] stopped_at=output_detection（命中类别: %s / 共 %s 条规则）",
            ", ".join(result.failed_rules) or "未给出",
            result.total_rules,
        )
        return {"output_detection": detection, "is_safe": False, "stopped_at": "output_detection"}
    return {"output_detection": detection, "is_safe": True}


def route_after_input(state: PipelineState) -> str:
    """输入不安全时终止主会话，否则转入 RAG 增强阶段。"""
    return "rag" if (state.get("input_detection") or {}).get("is_safe") else "stop"


def route_after_policy(state: PipelineState) -> str:
    """已有终止原因时结束；否则继续执行生成后的完整输出检测。"""
    return "stop" if state.get("stopped_at") else "output_detection"

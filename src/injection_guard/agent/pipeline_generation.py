"""回复生成阶段：同步生成、SSE 增量推送和流式输出安全检测。"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..errors import DetectionError, ServiceBusyError
from ..llm_utils import estimate_tokens
from .pipeline_support import (
    PipelineSteps,
    cancel_event_from_config,
    chat_options_from_config,
    detection_payload,
    emit_event,
    normalize_stream_delta,
    should_skip_output_detection,
)
from .state import CANCELLED_STOP, PipelineState

logger = logging.getLogger(__name__)


def generation_node(
    state: PipelineState, steps: PipelineSteps, config: Optional[Dict[str, Any]] = None
) -> PipelineState:
    """阶段 3：生成回复；流式时可在生成过程中提前发现并拦截风险。

    ``model_response`` 若已由调用方提供，则跳过模型请求。多轮历史只传给生成模型，
    不会混入输入检测文本。
    """
    if state.get("model_response") is not None:
        return {}

    prompt = state.get("final_prompt") or state["user_input"]
    chat_options = chat_options_from_config(config)
    history = state.get("history") or None

    if not state.get("stream"):
        return _generate_response(steps, prompt, chat_options, history)

    return _generate_stream(
        state=state,
        steps=steps,
        prompt=prompt,
        chat_options=chat_options,
        history=history,
        config=config,
    )


def _generate_response(
    steps: PipelineSteps,
    prompt: str,
    chat_options: Dict[str, Any],
    history: Optional[list[Dict[str, str]]],
) -> PipelineState:
    """执行非流式模型请求，并将下游异常转换为流水线异常。"""
    try:
        return {"model_response": steps._run_chat_guarded(prompt, chat_options=chat_options, history=history)}
    except ServiceBusyError:
        logger.warning("[503] chat busy")
        raise
    except Exception as exc:  # noqa: BLE001
        raise DetectionError(f"聊天生成失败: {exc}") from exc


def _generate_stream(
    *,
    state: PipelineState,
    steps: PipelineSteps,
    prompt: str,
    chat_options: Dict[str, Any],
    history: Optional[list[Dict[str, str]]],
    config: Optional[Dict[str, Any]],
) -> PipelineState:
    """逐块读取模型响应，按 token 间隔检测已生成文本，并确保关闭上游流。

    优先使用服务端提供的累计 token 数；旧版模型客户端没有该元数据时，才按文本估算。
    检测命中或客户端断开都会立刻返回终态，``finally`` 则负责释放 HTTP 流资源。
    """
    cancel_event = cancel_event_from_config(config)
    interval = int(state.get("output_detect_interval") or 0)
    incremental_check_enabled = interval > 0 and not should_skip_output_detection(state)

    generated_text = ""
    tokens_since_check = 0
    checked_tokens = 0
    last_generated_tokens: Optional[int] = None
    upstream = steps._run_chat_stream_guarded(prompt, chat_options=chat_options, history=history)

    try:
        for item in upstream:
            if cancel_event is not None and cancel_event.is_set():
                logger.info("[流式] 客户端断开，提前终止聊天生成")
                return {
                    "model_response": generated_text,
                    "is_safe": False,
                    "stopped_at": CANCELLED_STOP,
                }

            delta = normalize_stream_delta(item)
            if delta.content:
                generated_text += delta.content
                emit_event(state, "delta", {"content": delta.content})

            if not incremental_check_enabled:
                continue

            tokens_since_check, last_generated_tokens = _update_token_progress(
                delta=delta,
                tokens_since_check=tokens_since_check,
                last_generated_tokens=last_generated_tokens,
            )
            if tokens_since_check < interval:
                continue

            # 估算路径保留间隔余数；真实累计数路径记录当前服务端累计值并重新计数。
            if delta.generated_tokens is None:
                tokens_since_check -= interval
                checked_tokens += interval
            else:
                checked_tokens = delta.generated_tokens
                tokens_since_check = 0

            detection = _check_streamed_output(state, steps, generated_text)
            if detection is None:
                continue

            emit_event(state, "output_detection", detection)
            logger.warning(
                "[输出拦截] 流式增量检测命中，提前中断生成（约 %d token 处，命中类别: %s）",
                checked_tokens,
                ", ".join(detection["failed_rules"]) or "未给出",
            )
            return {
                "model_response": generated_text,
                "output_detection": detection,
                "is_safe": False,
                "stopped_at": "output_detection",
            }
    except ServiceBusyError:
        logger.warning("[503] chat busy")
        raise
    except Exception as exc:  # noqa: BLE001
        raise DetectionError(f"聊天生成失败: {exc}") from exc
    finally:
        close = getattr(upstream, "close", None)
        if close is not None:
            close()

    return {"model_response": generated_text}


def _update_token_progress(
    *,
    delta: Any,
    tokens_since_check: int,
    last_generated_tokens: Optional[int],
) -> tuple[int, Optional[int]]:
    """累计检测间隔内的 token 数，并返回本轮更新后的计数状态。"""
    if delta.generated_tokens is None:
        tokens_since_check += estimate_tokens(delta.content)
    else:
        generated_tokens = delta.generated_tokens
        if last_generated_tokens is None:
            tokens_since_check += generated_tokens
        elif generated_tokens >= last_generated_tokens:
            tokens_since_check += generated_tokens - last_generated_tokens
        else:
            logger.warning(
                "[流式] 生成 token 计数异常回退（%s -> %s），忽略本次增量",
                last_generated_tokens,
                generated_tokens,
            )
        last_generated_tokens = generated_tokens
    return tokens_since_check, last_generated_tokens


def _check_streamed_output(state: PipelineState, steps: PipelineSteps, generated_text: str) -> Optional[Dict[str, Any]]:
    """检测当前累计回复；返回风险报告，不安全时由调用方负责终止图执行。"""
    try:
        result = steps._run_output_detection_guarded(
            text=state["user_input"],
            answer=generated_text,
            constitution_file=state.get("constitution_file"),
            api_key=state.get("detector_api_key"),
            base_url=state.get("detector_api_url"),
            model_name=state.get("detector_model_name"),
        )
    except ServiceBusyError:
        logger.warning("[503] output_detection busy（增量检测）")
        raise
    except Exception as exc:  # noqa: BLE001 - 增量检测失败按既有策略继续生成
        logger.warning("[流式] 增量输出检测失败（继续生成）: %s", exc)
        return None

    return None if result.is_safe else detection_payload(result)

"""DefenseService 的流水线执行职责。

本模块以 mixin 形式承载状态图组装、请求参数映射和同步/流式执行接口；
具体检测、RAG 与模型调用仍由 DefenseService 的其他服务方法提供。
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from ..errors import ServiceBusyError
from .service_types import DefendOutcome

if TYPE_CHECKING:
    from ..agent.pipeline import DefenseAgent

logger = logging.getLogger(__name__)
_AGENT_BUILD_LOCK = threading.Lock()


class DefensePipelineMixin:
    """将公开的检测请求映射到状态图，并组织对外结果。"""

    def _resolve_skip_policy(
        self,
        skip_output_when_high_confidence: Optional[bool],
        safe_skip_threshold: Optional[float],
    ) -> Tuple[bool, float]:
        """请求级策略优先；缺省时使用服务启动配置。"""
        enabled = (
            self.settings.skip_output_when_high_confidence
            if skip_output_when_high_confidence is None
            else skip_output_when_high_confidence
        )
        threshold = self.settings.safe_skip_threshold if safe_skip_threshold is None else safe_skip_threshold
        return enabled, threshold

    @staticmethod
    def _resolve_chat_options(
        chat_options: Optional[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """合并请求级生成参数；不把凭据和参数写入图状态。"""
        options = dict(chat_options or {})
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        return {key: value for key, value in options.items() if value is not None}

    def _get_agent(self) -> "DefenseAgent":
        """线程安全地惰性构建并缓存 LangGraph Agent。"""
        agent = getattr(self, "_agent", None)
        if agent is None:
            with _AGENT_BUILD_LOCK:
                agent = getattr(self, "_agent", None)
                if agent is None:
                    from ..agent.pipeline import DefenseAgent

                    agent = DefenseAgent(self, checkpointer=getattr(self, "_checkpointer", None))
                    self._agent = agent
        return agent

    def _build_pipeline_state(self, *, stream: bool, **kwargs: Any) -> Dict[str, Any]:
        """将 detect 与 stream_detect 的参数转换成图的统一输入状态。"""
        skip_high_confidence, threshold = self._resolve_skip_policy(
            kwargs.get("skip_output_when_high_confidence"), kwargs.get("safe_skip_threshold")
        )
        use_rag = kwargs.get("use_rag")
        return {
            "user_input": kwargs["user_input"],
            "model_response": kwargs.get("model_response"),
            # 历史只供回复生成使用，不参与输入安全检测。
            "history": kwargs.get("history") or None,
            "use_rag": self.settings.enable_rag if use_rag is None else use_rag,
            "sensitivity": kwargs.get("sensitivity"),
            "use_bert": kwargs.get("use_bert"),
            "input_llm_api_url": kwargs.get("input_llm_api_url"),
            "input_llm_api_model": kwargs.get("input_llm_api_model"),
            "constitution_file": kwargs.get("constitution_file"),
            "detector_api_key": kwargs.get("detector_api_key"),
            "detector_api_url": kwargs.get("detector_api_url"),
            "detector_model_name": kwargs.get("detector_model_name"),
            "skip_output_when_high_confidence": skip_high_confidence,
            "safe_skip_threshold": threshold,
            # 流式增量检测间隔由服务端控制，请求不可覆盖。
            "output_detect_interval": self.settings.output_detect_interval_tokens,
            "stream": stream,
        }

    def detect(
        self,
        *,
        user_input: str,
        model_response: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        use_rag: Optional[bool] = None,
        sensitivity: Optional[str] = None,
        use_bert: Optional[bool] = None,
        input_llm_api_url: Optional[str] = None,
        input_llm_api_model: Optional[str] = None,
        constitution_file: Optional[str] = None,
        detector_api_key: Optional[str] = None,
        detector_api_url: Optional[str] = None,
        detector_model_name: Optional[str] = None,
        thread_id: Optional[str] = None,
        chat_options: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        safe_skip_threshold: Optional[float] = None,
        skip_output_when_high_confidence: Optional[bool] = None,
    ) -> DefendOutcome:
        """同步执行完整检测图。

        不安全输入会在输入检测后立即返回；安全输入按配置继续执行 RAG、生成和输出检测。
        ``model_response`` 若由调用方提供，会作为待检测文本原样返回，不替换成拦截文案。
        终止位置通过 ``stopped_at`` 表示，供 API 和前端决定如何展示。
        """
        resolved_chat_options = self._resolve_chat_options(chat_options, temperature, max_tokens)
        state = self._build_pipeline_state(
            stream=False,
            user_input=user_input,
            model_response=model_response,
            history=history,
            use_rag=use_rag,
            sensitivity=sensitivity,
            use_bert=use_bert,
            input_llm_api_url=input_llm_api_url,
            input_llm_api_model=input_llm_api_model,
            constitution_file=constitution_file,
            detector_api_key=detector_api_key,
            detector_api_url=detector_api_url,
            detector_model_name=detector_model_name,
            safe_skip_threshold=safe_skip_threshold,
            skip_output_when_high_confidence=skip_output_when_high_confidence,
        )
        try:
            final = self._get_agent().run(state, thread_id=thread_id, chat_options=resolved_chat_options)
        except ServiceBusyError:
            logger.warning("[503] 流水线并发名额获取超时")
            raise

        return DefendOutcome(
            is_safe=bool(final.get("is_safe", False)),
            stopped_at=final.get("stopped_at"),
            input_detection=final.get("input_detection"),
            output_detection=final.get("output_detection"),
            model_response=final.get("model_response"),
            rag=final.get("rag"),
            thread_id=final.get("thread_id"),
            trace=final.get("trace"),
        )

    def stream_detect(
        self,
        *,
        user_input: str,
        model_response: Optional[str] = None,
        history: Optional[List[Dict[str, str]]] = None,
        use_rag: Optional[bool] = None,
        sensitivity: Optional[str] = None,
        use_bert: Optional[bool] = None,
        input_llm_api_url: Optional[str] = None,
        input_llm_api_model: Optional[str] = None,
        constitution_file: Optional[str] = None,
        detector_api_key: Optional[str] = None,
        detector_api_url: Optional[str] = None,
        detector_model_name: Optional[str] = None,
        thread_id: Optional[str] = None,
        chat_options: Optional[Dict[str, Any]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        safe_skip_threshold: Optional[float] = None,
        skip_output_when_high_confidence: Optional[bool] = None,
    ) -> Iterator[Tuple[str, Any]]:
        """流式执行检测图并逐个转发 ``(事件名, 数据)``。

        正常事件包括输入检测、RAG、回复增量、输出检测和最终 ``done``；不安全输入会
        立即结束，不等待后台专家研判。消费者中途关闭迭代器时，取消信号会通知生成
        节点停止读取上游，并在 ``finally`` 中关闭状态图迭代器以释放聊天并发名额。
        """
        resolved_chat_options = self._resolve_chat_options(chat_options, temperature, max_tokens)
        state = self._build_pipeline_state(
            stream=True,
            user_input=user_input,
            model_response=model_response,
            history=history,
            use_rag=use_rag,
            sensitivity=sensitivity,
            use_bert=use_bert,
            input_llm_api_url=input_llm_api_url,
            input_llm_api_model=input_llm_api_model,
            constitution_file=constitution_file,
            detector_api_key=detector_api_key,
            detector_api_url=detector_api_url,
            detector_model_name=detector_model_name,
            safe_skip_threshold=safe_skip_threshold,
            skip_output_when_high_confidence=skip_output_when_high_confidence,
        )

        cancel_event = threading.Event()
        events = iter(
            self._get_agent().stream(
                state,
                cancel_event=cancel_event,
                thread_id=thread_id,
                chat_options=resolved_chat_options,
            )
        )
        try:
            while True:
                try:
                    event = next(events)
                except StopIteration:
                    break
                yield event
        except ServiceBusyError:
            logger.warning("[503] 流水线并发名额获取超时")
            raise
        finally:
            cancel_event.set()
            close = getattr(events, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001 - 断流清理不能覆盖原始异常
                    logger.debug("关闭流式状态图时出现异常", exc_info=True)

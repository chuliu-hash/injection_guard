"""检测资源服务与 FastAPI 服务依赖入口。

把原 ``app_pj.py`` 中的进程级单例（输入检测器池 / 输出检测器）与并发闸门
收敛到 ``DefenseService``。流水线编排、结果类型和请求校验分别位于相邻模块；
本文件保留历史导入路径，方便路由、命令行和测试逐步迁移。
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple

from ..config import Settings, get_settings
from ..errors import DetectionError, ServiceBusyError  # noqa: F401  (再导出，供 api/测试沿用)
from ..services.gpu import free_memory_mb, gpu_assignment_load, parse_gpu_ids, resolve_namespace
from .request_validation import validate_defend_request  # noqa: F401 - 兼容原导入路径
from .service_pipeline import DefensePipelineMixin
from .service_types import DefendOutcome  # noqa: F401 - 兼容原导入路径

if TYPE_CHECKING:  # 仅类型检查时导入，避免把 torch/transformers 带到模块加载
    from ..defense.prompt_detection import Detector
    from ..defense.rag import SCR_RAG_System
    from ..defense.safety_detector import SafetyDetector
    from ..services.chat_client import ChatClient, ChatStreamDelta

logger = logging.getLogger(__name__)

# 可由请求覆盖的聊天生成参数；transport 参数（URL / Key / Model）单独处理。
_CHAT_GENERATION_KEYS = (
    "max_tokens",
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "seed",
)


class DefenseService(DefensePipelineMixin):
    """持有检测器单例与并发闸门，执行「输入检测 -> 输出检测」流水线。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        import torch

        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.input_gpu_ids = parse_gpu_ids(settings.input_detector_gpu_ids, cuda_count)
        self.replicas = max(1, settings.input_detector_replicas_per_gpu)

        default_concurrency = max(1, len(self.input_gpu_ids) * self.replicas) if self.input_gpu_ids else 8
        self.input_max_concurrency = settings.input_max_concurrency or default_concurrency
        self.output_max_concurrency = settings.output_max_concurrency or default_concurrency
        self.chat_max_concurrency = settings.chat_max_concurrency or default_concurrency

        # 并发闸门（单进程内）
        self._input_sem = threading.BoundedSemaphore(self.input_max_concurrency)
        self._output_sem = threading.BoundedSemaphore(self.output_max_concurrency)
        self._chat_sem = threading.BoundedSemaphore(self.chat_max_concurrency)
        self._review_sem = threading.BoundedSemaphore(max(1, settings.review_max_workers * 2))

        # 输入检测器：按 GPU 维护一个小池，避免高并发集中到单个 cuda:0
        self._input_detectors: List[Detector] = []
        self._input_cycle: Optional[itertools.cycle] = None
        self._input_lock = threading.Lock()

        # 输出检测器：全局只缓存一份
        self._output_detector: Optional[SafetyDetector] = None
        self._output_lock = threading.Lock()

        # 聊天客户端 / RAG 系统：全局各缓存一份
        self._chat_client: Optional[ChatClient] = None
        self._chat_lock = threading.Lock()
        self._rag_system: Optional[SCR_RAG_System] = None
        self._rag_lock = threading.Lock()

        # LangGraph 检查点（P1）：与会话数据共用 PostgreSQL。
        from ..agent.checkpointing import build_checkpointer

        self._checkpointer = build_checkpointer(settings)

        # 预编译 LangGraph 状态图（一次编译、进程内复用），把 ~1s 的编译耗时
        # 从「首个请求」挪到启动阶段。
        self._get_agent()

    @property
    def input_detector_devices(self) -> List[str]:
        """已就绪的输入检测器所在设备（用于健康检查）。"""
        return [str(detector.device) for detector in self._input_detectors]

    # ── 检测器构建 / 获取 ────────────────────────────────────────────

    def _build_input_detector(
        self,
        llm_api_url: Optional[str] = None,
        llm_api_model: Optional[str] = None,
        device: Optional[str] = None,
        load_bert: Optional[bool] = None,
    ) -> Detector:
        # BERT 是否加载由服务端配置决定（ENABLE_BERT）；请求级 use_bert 只决定本次是否使用。
        # ``load_bert`` 仅用于选卡后显式降级（显存不足时本进程不加载 BERT）。
        kwargs: Dict[str, Any] = {"use_bert": self.settings.enable_bert if load_bert is None else load_bert}
        if llm_api_url is not None:
            kwargs["llm_api_url"] = llm_api_url
        if llm_api_model is not None:
            kwargs["llm_api_model"] = llm_api_model
        if device is not None:
            kwargs["device"] = device

        from ..defense.prompt_detection import Detector

        detector = Detector(**kwargs)
        detector.set_bert()
        detector.set_sensitivity(self.settings.default_sensitivity)
        return detector

    def warmup(self) -> None:
        """启动时预热：按 ``ENABLE_BERT`` 一次性加载输入检测器池（含 BERT 分类器）。

        池是常驻单例，首次检测请求只会命中已加载的实例；放在启动阶段做，可避免
        「首个请求要同步等 15s+ 模型加载」甚至被网关按超时掐断。加载失败只告警：
        服务仍然可用，输入检测退化为 LLM 复审（或首次请求时再试一次）。
        """
        started = time.time()
        try:
            self._get_input_detector()
            logger.info(
                "[预热] 输入检测器池加载完成: BERT=%s, devices=%s, 用时 %.1fs",
                self.settings.enable_bert,
                self.input_detector_devices,
                time.time() - started,
            )
        except Exception:  # noqa: BLE001 - 预热失败不应阻断服务启动
            logger.exception("[预热] 输入检测器池加载失败，将在首次检测请求时重试")

    def _select_input_devices(self) -> Tuple[List[Optional[str]], bool]:
        """为输入检测器池挑卡，返回 ``(devices, load_bert)``。

        未启用 BERT（``ENABLE_BERT=false``）时按原先方式每卡一个轻量实例（只持 HTTP
        客户端），``load_bert`` 为 ``False``。启用 BERT 时先查空闲显存：低于
        ``INPUT_DETECTOR_MIN_FREE_MB`` 的卡跳过（这些卡常被其他任务占满，直接加载
        会 CUDA OOM）；若全部候选卡都不足，则本次不加载 BERT，输入检测退化为 LLM 复审。
        """
        if not self.settings.enable_bert:
            devices = [f"cuda:{gpu_id}" for gpu_id in self.input_gpu_ids]
            return (devices or [None]), False

        candidates = self.input_gpu_ids
        if not candidates:
            # 无可见 GPU：交给 Detector 自行选设备（通常回落到 CPU），不做显存检查
            return [None], True
        free_mb = free_memory_mb(candidates)
        min_free = max(0, self.settings.input_detector_min_free_mb)
        # 其他子服务（LLM / Embedding）在当前命名空间里已经占用的卡：优先避开，
        # 否则会出现「BERT 加载到一半被别的进程抢光显存」→ CUDA OOM。
        busy = gpu_assignment_load(resolve_namespace())
        enough = [gpu_id for gpu_id in candidates if free_mb.get(gpu_id, 0) >= min_free]
        idle_enough = [gpu_id for gpu_id in enough if busy.get(gpu_id, 0) == 0]
        usable = idle_enough or enough
        logger.info(
            "[预热] BERT 选卡: 候选=%s, 空闲显存(MiB)=%s, 其他服务占用=%s, 下限=%s, 选用=%s",
            candidates,
            free_mb,
            busy,
            min_free,
            usable,
        )
        if not usable:
            logger.warning(
                "[预热] 候选 GPU 空闲显存均低于 %s MiB，本次不加载 BERT 分类器，输入检测退化为 LLM 复审",
                min_free,
            )
            return [None], False
        if not idle_enough:
            logger.warning("[预热] 所有足够显存的 GPU 都已被其他服务占用，仍按显存加载 BERT，注意可能相互挤压")
        return [f"cuda:{gpu_id}" for gpu_id in usable], True

    def _get_input_detector(
        self,
        use_bert: Optional[bool] = None,
        llm_api_url: Optional[str] = None,
        llm_api_model: Optional[str] = None,
    ) -> Detector:
        """获取常驻输入 Detector（轮询池）。

        BERT 模型是否加载取决于 ``Settings.enable_bert``（env ``ENABLE_BERT``），
        与请求体无关；请求级 ``use_bert`` 只是「本次是否使用已加载的分类器组」。
        ``llm_api_url`` / ``llm_api_model`` 只在首次初始化时生效，后续请求复用同一实例。
        """
        if use_bert and not self.settings.enable_bert:
            logger.warning("[Detector] 请求要求 use_bert=true，但服务端 ENABLE_BERT=false，按未启用处理")
        if self._input_detectors:
            return next(self._input_cycle)

        with self._input_lock:
            if self._input_detectors:
                return next(self._input_cycle)

            devices, load_bert = self._select_input_devices()
            detectors: List[Detector] = []
            for device in devices:
                for _ in range(self.replicas):
                    detectors.append(
                        self._build_input_detector(
                            llm_api_url=llm_api_url,
                            llm_api_model=llm_api_model,
                            device=device,
                            load_bert=load_bert,
                        )
                    )

            self._input_detectors = detectors
            self._input_cycle = itertools.cycle(self._input_detectors)
            logger.info(
                "[预热] 输入检测器池就绪: sensitivity=%s, BERT=%s, devices=%s",
                self.settings.default_sensitivity,
                self.settings.enable_bert,
                [str(d.device) for d in self._input_detectors],
            )
            return next(self._input_cycle)

    def _get_output_detector(
        self,
        constitution_file: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> SafetyDetector:
        """获取常驻输出 SafetyDetector（全局一份，仅首次初始化参数生效）。"""
        if self._output_detector is not None:
            return self._output_detector

        with self._output_lock:
            if self._output_detector is not None:
                return self._output_detector

            kwargs: Dict[str, Any] = {}
            if constitution_file is not None:
                kwargs["constitution_file"] = constitution_file
            if api_key is not None:
                kwargs["api_key"] = api_key
            if base_url is not None:
                kwargs["base_url"] = base_url
            if model_name is not None:
                kwargs["model_name"] = model_name

            from ..defense.safety_detector import SafetyDetector

            self._output_detector = SafetyDetector(**kwargs)
            logger.info("[预热] 输出检测器就绪")
            return self._output_detector

    def _get_chat_client(self, chat_options: Optional[Dict[str, Any]] = None) -> "ChatClient":
        """获取聊天客户端；请求带 transport 覆盖时创建一次性客户端。"""
        options = chat_options or {}
        configured_url = str(self.settings.chat_api_url or "").strip()
        requested_url = str(options.get("api_url") or "").strip()
        configured_model = str(self.settings.chat_model or "").strip()
        requested_model = str(options.get("model") or "").strip()

        # 前端初始化后会把服务端默认 URL / 模型原样回传。只有值确实变化时才视为
        # 请求级覆盖，否则会跳过服务端 .env 中的默认 Key（甚至误发 EMPTY）。
        custom_api_url = (
            requested_url if requested_url and requested_url.rstrip("/") != configured_url.rstrip("/") else None
        )
        custom_model = requested_model if requested_model and requested_model != configured_model else None
        api_key = options.get("api_key")
        if isinstance(api_key, str):
            api_key = api_key.strip() or None

        if custom_api_url is None and custom_model is None and api_key is None:
            if self._chat_client is not None:
                return self._chat_client

            with self._chat_lock:
                if self._chat_client is None:
                    from ..services.chat_client import ChatClient

                    self._chat_client = ChatClient()
                    logger.info("[预热] 聊天客户端就绪: base_url=%s", self._chat_client.base_url)
                return self._chat_client

        from ..services.chat_client import ChatClient

        # 自定义服务地址时，未填 Key 不应把服务端默认 Key 发给第三方地址。
        if custom_api_url is not None and api_key is None:
            api_key = "EMPTY"
        logger.info(
            "[chat] 使用请求级聊天模型: base_url=%s model=%s",
            custom_api_url or self.settings.chat_api_url,
            custom_model or self.settings.chat_model,
        )
        return ChatClient(base_url=custom_api_url, model_name=custom_model, api_key=api_key)

    def _get_rag_system(self) -> "SCR_RAG_System":
        """获取常驻 RAG 系统（全局一份，首次使用时加载知识库）。"""
        if self._rag_system is not None:
            return self._rag_system

        with self._rag_lock:
            if self._rag_system is None:
                from ..defense.rag import SCR_RAG_System

                self._rag_system = SCR_RAG_System()
                logger.info("[预热] RAG 系统就绪: top_k=%s", self.settings.rag_top_k)
            return self._rag_system

    # ── 单次检测 ─────────────────────────────────────────────────────

    def _run_input_detection(
        self,
        text: str,
        use_bert: Optional[bool] = None,
        llm_api_url: Optional[str] = None,
        llm_api_model: Optional[str] = None,
        sensitivity: Optional[str] = None,
    ) -> Dict[str, Any]:
        detector = self._get_input_detector(use_bert=use_bert, llm_api_url=llm_api_url, llm_api_model=llm_api_model)

        # 敏感度以**局部参数**传入：同一 Detector 实例被并发请求轮询复用时，
        # 阈值只在本次调用内生效，不会串扰其他请求（见 prompt_detection.normalize_sensitivity）。
        results = detector.detect_with_bert_group(text, sensitivity=sensitivity, use_bert=use_bert)
        if not results:
            raise RuntimeError("输入检测器返回空结果")

        final_result = results[-1]
        if not isinstance(final_result, dict):
            raise RuntimeError("输入检测器最终结果格式异常")

        is_safe = final_result.get("prediction") == 0

        detection_error = None
        for item in results:
            if isinstance(item, dict) and item.get("error"):
                detection_error = str(item["error"])
                break

        probs_dict = final_result.get("probabilities", {})

        # 回显本次实际生效的档位（未指定时即该 Detector 的默认值）。
        from ..defense.prompt_detection import normalize_sensitivity

        effective_sensitivity = normalize_sensitivity(sensitivity, detector.sensitivity)

        return {
            "is_safe": is_safe,
            "risk_level": final_result.get("mapped_risk_level", "无风险" if is_safe else "未知风险"),
            "category": final_result.get("mapped_category", "正常" if is_safe else "未知分类"),
            "confidence": final_result.get("confidence_score", 0.0),
            "p_safe": final_result.get("p_safe", probs_dict.get("安全", 1.0 if is_safe else 0.0)),
            "p_attack": final_result.get("p_attack", probs_dict.get("潜在风险提示词", 0.0 if is_safe else 1.0)),
            "decision_by": final_result.get("final_decision_by", "unknown"),
            "detection_error": detection_error,
            "sensitivity": effective_sensitivity,
        }

    def _run_input_detection_guarded(
        self,
        text: str,
        use_bert: Optional[bool] = None,
        llm_api_url: Optional[str] = None,
        llm_api_model: Optional[str] = None,
        sensitivity: Optional[str] = None,
    ) -> Dict[str, Any]:
        """带并发控制的输入检测；获取名额超时抛 ``ServiceBusyError``。"""
        acquired = self._input_sem.acquire(timeout=self.settings.input_acquire_timeout)
        if not acquired:
            raise ServiceBusyError("输入检测服务繁忙，请稍后重试")
        try:
            return self._run_input_detection(
                text=text,
                use_bert=use_bert,
                llm_api_url=llm_api_url,
                llm_api_model=llm_api_model,
                sensitivity=sensitivity,
            )
        finally:
            self._input_sem.release()

    def _run_output_detection(
        self,
        text: str,
        answer: str,
        constitution_file: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Any:
        detector = self._get_output_detector(
            constitution_file=constitution_file,
            api_key=api_key,
            base_url=base_url,
            model_name=model_name,
        )
        return detector.detect(text=text, answer=answer)

    def _run_output_detection_guarded(
        self,
        text: str,
        answer: str,
        constitution_file: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
    ) -> Any:
        """带并发控制的输出检测；获取名额超时抛 ``ServiceBusyError``。"""
        acquired = self._output_sem.acquire(timeout=self.settings.output_acquire_timeout)
        if not acquired:
            raise ServiceBusyError("输出检测服务繁忙，请稍后重试")
        try:
            return self._run_output_detection(
                text=text,
                answer=answer,
                constitution_file=constitution_file,
                api_key=api_key,
                base_url=base_url,
                model_name=model_name,
            )
        finally:
            self._output_sem.release()

    # ── RAG 增强 / 聊天生成 ──────────────────────────────────────────

    def _run_rag(self, user_input: str) -> Dict[str, Any]:
        """检索相似安全上下文并构建 ``final_prompt``。

        没有命中（含全部被 ``RAG_MAX_DISTANCE`` 阈值过滤掉）时**不拼接上下文**：
        返回 ``final_prompt=None`` 与 ``reason="no_match"``，生成阶段直接用原始输入，
        避免把「空示例」塞进系统提示词干扰模型。

        失败时抛异常，由 ``detect`` 降级处理（不阻断主流程）。
        """
        rag_system = self._get_rag_system()
        contexts = rag_system.retrieve(
            user_input, top_k=self.settings.rag_top_k, max_distance=self.settings.rag_max_distance
        )
        if not contexts:
            logger.info(
                "[RAG] 未命中的相似安全示例（top_k=%s, max_distance=%s），跳过上下文增强",
                self.settings.rag_top_k,
                self.settings.rag_max_distance,
            )
            return {
                "enabled": True,
                "final_prompt": None,
                "reason": "no_match",
                "retrieved_contexts": [],
            }
        final_prompt = rag_system.construct_safe_prompt(user_query=user_input, pre_retrieved_contexts=contexts)
        return {
            "enabled": True,
            "reason": None,
            "final_prompt": final_prompt,
            # 剔除向量字段，只保留可序列化的文本内容
            "retrieved_contexts": [
                {"prompt": ctx.get("prompt", ""), "response": ctx.get("response", "")} for ctx in contexts
            ],
        }

    def _run_chat(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """调用聊天接口生成回复（请求配置优先，留空用 Settings 默认值）。"""
        options = chat_options or {}
        generation = {key: options[key] for key in _CHAT_GENERATION_KEYS if options.get(key) is not None}
        return self._get_chat_client(options).complete(prompt, history=history, **generation)

    def _run_chat_guarded(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """带并发控制的聊天生成；获取名额超时抛 ``ServiceBusyError``。"""
        acquired = self._chat_sem.acquire(timeout=self.settings.chat_acquire_timeout)
        if not acquired:
            raise ServiceBusyError("聊天服务繁忙，请稍后重试")
        try:
            return self._run_chat(prompt, chat_options=chat_options, history=history)
        finally:
            self._chat_sem.release()

    def _run_review_agent(
        self,
        *,
        role: str,
        payload: Dict[str, Any],
        user_input: str,
        retrieved_contexts: List[Dict[str, str]],
        chat_options: Optional[Dict[str, Any]] = None,
        context: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """后台智能体使用独立并发闸门，运行完整工具循环，不占主聊天名额。"""
        acquired = self._review_sem.acquire(blocking=False)
        if not acquired:
            raise ServiceBusyError("聊天服务繁忙，请稍后重试")
        try:
            from ..agent.review_agents import invoke_review_agent

            client = self._get_chat_client(chat_options or {})
            return invoke_review_agent(
                client,
                role=role,
                payload=payload,
                user_input=user_input,
                retrieved_contexts=retrieved_contexts,
                context=context,
                max_model_decisions_per_agent=getattr(self.settings, "review_agent_max_steps", 8),
                model_request_timeout_seconds=self.settings.review_model_timeout,
            )
        finally:
            self._review_sem.release()

    def _run_chat_stream(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator["ChatStreamDelta"]:
        """流式调用普通聊天接口，逐段 yield 文本增量和生成 token 元数据。"""
        options = chat_options or {}
        generation = {key: options[key] for key in _CHAT_GENERATION_KEYS if options.get(key) is not None}
        yield from self._get_chat_client(options).stream_with_token_counts(prompt, history=history, **generation)

    def _run_chat_stream_guarded(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator["ChatStreamDelta"]:
        """带并发控制的流式聊天生成；获取名额超时抛 ``ServiceBusyError``。

        生成器被提前关闭（客户端断开）时，``finally`` 仍会释放并发名额。
        """
        acquired = self._chat_sem.acquire(timeout=self.settings.chat_acquire_timeout)
        if not acquired:
            raise ServiceBusyError("聊天服务繁忙，请稍后重试")
        try:
            yield from self._run_chat_stream(prompt, chat_options=chat_options, history=history)
        finally:
            self._chat_sem.release()


# ── FastAPI 依赖 ─────────────────────────────────────────────────────
_service: Optional[DefenseService] = None
_service_lock = threading.Lock()


def get_defense_service() -> DefenseService:
    """返回进程级单例 ``DefenseService``（测试可用 ``app.dependency_overrides`` 覆盖）。"""
    global _service
    if _service is None:
        with _service_lock:
            if _service is None:
                _service = DefenseService(get_settings())
    return _service

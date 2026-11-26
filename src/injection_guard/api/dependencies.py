"""防御流水线的服务层与 FastAPI 依赖。

把原 ``app_pj.py`` 中的进程级单例（输入检测器池 / 输出检测器）与并发闸门
收敛到 ``DefenseService``，通过 FastAPI 依赖注入，便于测试替换。
"""

from __future__ import annotations

import itertools
import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional, Tuple
from urllib.parse import urlsplit

from ..config import SENSITIVITY_LEVELS, Settings, get_settings
from ..errors import DetectionError, ServiceBusyError  # noqa: F401  (再导出，供 api/测试沿用)
from ..services.gpu import free_memory_mb, gpu_assignment_load, parse_gpu_ids, resolve_namespace

if TYPE_CHECKING:  # 仅类型检查时导入，避免把 torch/transformers 带到模块加载
    from ..agent.pipeline import DefenseAgent
    from ..defense.prompt_detection import Detector
    from ..defense.rag import SCR_RAG_System
    from ..defense.safety_detector import SafetyDetector
    from ..services.chat_client import ChatClient, ChatStreamDelta

logger = logging.getLogger(__name__)

# LangGraph Agent 惰性构建锁（跨实例共享，避免并发重复编译状态图）
_AGENT_BUILD_LOCK = threading.Lock()

# 可由请求覆盖的聊天生成参数；transport 参数（URL / Key / Model）单独处理。
_CHAT_GENERATION_KEYS = (
    "max_tokens",
    "temperature",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "seed",
)


@dataclass
class DefendOutcome:
    """防御流水线的结果。"""

    is_safe: bool
    stopped_at: Optional[str]
    input_detection: Optional[Dict[str, Any]]
    output_detection: Optional[Dict[str, Any]]
    model_response: Optional[str] = None
    rag: Optional[Dict[str, Any]] = None
    thread_id: Optional[str] = None
    trace: Optional[Dict[str, Any]] = None


def validate_defend_request(data: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """校验请求体。返回 ``(ok, error_message)``。

    ``user_input`` 必填；``model_response`` 可选（缺省时由流水线调用聊天接口生成），
    但若显式提供则必须是非空字符串。
    """
    if not data:
        return False, "请求体必须是 JSON"

    if "user_input" not in data:
        return False, "缺少必填字段: user_input"
    if not isinstance(data["user_input"], str):
        return False, "user_input 必须是字符串"
    if not data["user_input"].strip():
        return False, "user_input 不能为空"

    model_response = data.get("model_response")
    if model_response is not None:
        if not isinstance(model_response, str):
            return False, "model_response 必须是字符串"
        if not model_response.strip():
            return False, "model_response 不能为空"

    # 请求级聊天模型配置（可选，前端设置面板提供）
    chat_api_url = data.get("chat_api_url")
    if chat_api_url is not None:
        if not isinstance(chat_api_url, str):
            return False, "chat_api_url 必须是字符串"
        if chat_api_url.strip():
            parsed = urlsplit(chat_api_url.strip())
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                return False, "chat_api_url 必须是 http(s) URL"

    chat_api_key = data.get("chat_api_key")
    if chat_api_key is not None and not isinstance(chat_api_key, str):
        return False, "chat_api_key 必须是字符串"

    chat_model = data.get("chat_model")
    if chat_model is not None and not isinstance(chat_model, str):
        return False, "chat_model 必须是字符串"

    # 聊天生成参数（可选，前端设置面板提供）
    temperature = data.get("temperature")
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            return False, "temperature 必须是数字"
        if not 0.0 <= float(temperature) <= 2.0:
            return False, "temperature 必须在 0~2 之间"

    max_tokens = data.get("max_tokens")
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            return False, "max_tokens 必须是整数"
        if not 1 <= max_tokens <= 32768:
            return False, "max_tokens 必须在 1~32768 之间"

    top_p = data.get("top_p")
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            return False, "top_p 必须是数字"
        if not 0.0 < float(top_p) <= 1.0:
            return False, "top_p 必须在 0~1 之间"

    for field, label in (
        ("frequency_penalty", "frequency_penalty"),
        ("presence_penalty", "presence_penalty"),
    ):
        penalty = data.get(field)
        if penalty is None:
            continue
        if isinstance(penalty, bool) or not isinstance(penalty, (int, float)):
            return False, f"{label} 必须是数字"
        if not -2.0 <= float(penalty) <= 2.0:
            return False, f"{label} 必须在 -2~2 之间"

    seed = data.get("seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            return False, "seed 必须是整数"
        if not 0 <= seed <= 2**31 - 1:
            return False, "seed 必须在 0~2147483647 之间"

    # 输出检测跳过策略（前端设置面板提供）
    safe_skip_threshold = data.get("safe_skip_threshold")
    if safe_skip_threshold is not None:
        if isinstance(safe_skip_threshold, bool) or not isinstance(
            safe_skip_threshold, (int, float)
        ):
            return False, "safe_skip_threshold 必须是数字"
        if not 0.0 <= float(safe_skip_threshold) <= 1.0:
            return False, "safe_skip_threshold 必须在 0~1 之间"

    skip_flag = data.get("skip_output_when_high_confidence")
    if skip_flag is not None and not isinstance(skip_flag, bool):
        return False, "skip_output_when_high_confidence 必须是布尔值"

    # 输入检测敏感度（前端设置面板提供）
    sensitivity = data.get("sensitivity")
    if sensitivity is not None:
        if not isinstance(sensitivity, str) or sensitivity.strip().lower() not in SENSITIVITY_LEVELS:
            return False, "sensitivity 必须是 low / medium / high 之一"

    return True, None


class DefenseService:
    """持有检测器单例与并发闸门，执行「输入检测 -> 输出检测」流水线。"""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        import torch

        cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        self.input_gpu_ids = parse_gpu_ids(settings.input_detector_gpu_ids, cuda_count)
        self.replicas = max(1, settings.input_detector_replicas_per_gpu)

        default_concurrency = (
            max(1, len(self.input_gpu_ids) * self.replicas) if self.input_gpu_ids else 8
        )
        self.input_max_concurrency = settings.input_max_concurrency or default_concurrency
        self.output_max_concurrency = settings.output_max_concurrency or default_concurrency
        self.chat_max_concurrency = settings.chat_max_concurrency or default_concurrency

        # 并发闸门（单进程内）
        self._input_sem = threading.BoundedSemaphore(self.input_max_concurrency)
        self._output_sem = threading.BoundedSemaphore(self.output_max_concurrency)
        self._chat_sem = threading.BoundedSemaphore(self.chat_max_concurrency)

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
        kwargs: Dict[str, Any] = {
            "use_bert": self.settings.enable_bert if load_bert is None else load_bert
        }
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
            logger.warning(
                "[预热] 所有足够显存的 GPU 都已被其他服务占用，仍按显存加载 BERT，注意可能相互挤压"
            )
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
            requested_url
            if requested_url and requested_url.rstrip("/") != configured_url.rstrip("/")
            else None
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
        detector = self._get_input_detector(
            use_bert=use_bert, llm_api_url=llm_api_url, llm_api_model=llm_api_model
        )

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
            "p_attack": final_result.get(
                "p_attack", probs_dict.get("潜在风险提示词", 0.0 if is_safe else 1.0)
            ),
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
        final_prompt = rag_system.construct_safe_prompt(
            user_query=user_input, pre_retrieved_contexts=contexts
        )
        return {
            "enabled": True,
            "reason": None,
            "final_prompt": final_prompt,
            # 剔除向量字段，只保留可序列化的文本内容
            "retrieved_contexts": [
                {"prompt": ctx.get("prompt", ""), "response": ctx.get("response", "")}
                for ctx in contexts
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
        return self._get_chat_client(options).complete(
            prompt, history=history, **generation
        )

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
    ) -> Dict[str, Any]:
        """通过现有 LangChain 聊天客户端运行一个受限的安全审查专家。"""
        acquired = self._chat_sem.acquire(timeout=self.settings.chat_acquire_timeout)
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
            )
        finally:
            self._chat_sem.release()

    def _run_chat_stream(
        self,
        prompt: str,
        chat_options: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, str]]] = None,
    ) -> Iterator["ChatStreamDelta"]:
        """流式调用普通聊天接口，逐段 yield 文本增量和生成 token 元数据。"""
        options = chat_options or {}
        generation = {key: options[key] for key in _CHAT_GENERATION_KEYS if options.get(key) is not None}
        yield from self._get_chat_client(options).stream_with_token_counts(
            prompt, history=history, **generation
        )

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
            yield from self._run_chat_stream(
                prompt, chat_options=chat_options, history=history
            )
        finally:
            self._chat_sem.release()

    # ── 流水线 ───────────────────────────────────────────────────────

    def _resolve_skip_policy(
        self,
        skip_output_when_high_confidence: Optional[bool],
        safe_skip_threshold: Optional[float],
    ) -> Tuple[bool, float]:
        """输出检测跳过策略：请求值优先，缺省回落 ``Settings``（启动默认值）。"""
        enabled = (
            self.settings.skip_output_when_high_confidence
            if skip_output_when_high_confidence is None
            else skip_output_when_high_confidence
        )
        threshold = (
            self.settings.safe_skip_threshold
            if safe_skip_threshold is None
            else safe_skip_threshold
        )
        return enabled, threshold

    @staticmethod
    def _resolve_chat_options(
        chat_options: Optional[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """合并请求级聊天配置；结果只通过运行时 config 传递，不进入检查点状态。"""
        options = dict(chat_options or {})
        if temperature is not None:
            options["temperature"] = temperature
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        return {key: value for key, value in options.items() if value is not None}

    def _get_agent(self) -> "DefenseAgent":
        """惰性构建并缓存 LangGraph Agent。

        用 ``getattr`` 读取缓存：测试里的 ``_StubService`` 不调用 ``__init__``，
        首次调用时按需构建，节点仍会走子类覆盖的 ``_run_*_guarded``。
        """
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
        """把 ``detect`` / ``stream_detect`` 的入参整理成 LangGraph 状态。"""
        skip_hc, skip_threshold = self._resolve_skip_policy(
            kwargs.get("skip_output_when_high_confidence"), kwargs.get("safe_skip_threshold")
        )
        use_rag = kwargs.get("use_rag")
        return {
            "user_input": kwargs["user_input"],
            "model_response": kwargs.get("model_response"),
            # 多轮记忆：服务端按会话读取的历史消息（routes 层注入），仅用于生成阶段
            "history": kwargs.get("history") or None,
            # 请求体 > 启动默认值（语义同 RAG 开关）
            "use_rag": self.settings.enable_rag if use_rag is None else use_rag,
            "sensitivity": kwargs.get("sensitivity"),
            "use_bert": kwargs.get("use_bert"),
            "input_llm_api_url": kwargs.get("input_llm_api_url"),
            "input_llm_api_model": kwargs.get("input_llm_api_model"),
            "constitution_file": kwargs.get("constitution_file"),
            "detector_api_key": kwargs.get("detector_api_key"),
            "detector_api_url": kwargs.get("detector_api_url"),
            "detector_model_name": kwargs.get("detector_model_name"),
            "skip_output_when_high_confidence": skip_hc,
            "safe_skip_threshold": skip_threshold,
            # 流式增量输出检测间隔（token 估算值，0=关闭）；配置项，请求体不覆盖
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
        """执行端到端流水线（由 LangGraph 状态图编排，见 ``agent/pipeline.py``）。

        输入检测 ->（命中时多智能体解释并拦截 / 安全时可选 RAG 与聊天生成）->
        输出检测。

        - 输入不安全：``stopped_at="input_detection"``；
        - 输入安全且高置信：``stopped_at="output_skipped"``，跳过输出检测（仍返回 model_response）；
        - 走完输出检测且判定不安全：``stopped_at="output_detection"``；
        - 走完输出检测且判定安全：``stopped_at=None``。

        ``model_response`` 一律**原样返回**（不替换成拦截文案）：调用方传了
        ``model_response`` 时那是"待检测的文本"，替换会破坏纯检测用法；流式路径下
        文本也已发出、无从撤回。是否拦截展示由前端按 ``stopped_at`` 决定。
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
            final = self._get_agent().run(
                state, thread_id=thread_id, chat_options=resolved_chat_options
            )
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
        """``detect`` 的流式版本，逐事件 yield ``(event, data)``（LangGraph 编排）。

        事件序列：``input_detection`` -> ``rag`` -> ``delta``* -> ``output_detection``
        -> ``done``（提前终止时省略中间事件，直接给 ``done``）。分支、拦截、降级、
        高置信跳过等语义与 ``detect`` 完全一致；异常类型也一致
        （``ServiceBusyError`` / ``DetectionError``），由上层转成 SSE ``error`` 事件。

        输出检测判不安全时 ``done.stopped_at="output_detection"``：此时 ``delta`` 已全部
        发出，**服务端无法撤回**，故由前端在收到 ``output_detection`` 事件后立即用拦截
        文案替换气泡内容（这就是"先流式、结果出来再替换"的实现方式）。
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
            # 客户端断流：先置位取消信号（生成节点在下一个增量处提前结束），再关闭
            # 状态图生成器，避免继续做输出检测、并尽快释放聊天并发名额。
            cancel_event.set()
            close = getattr(events, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    logger.debug("关闭流式状态图时出现异常", exc_info=True)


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

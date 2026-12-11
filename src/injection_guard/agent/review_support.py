"""团队节点的共享能力：异常公开映射、服务端规则与任务运行空间工厂。

本模块不注册节点、不推进图；节点和后台任务入口都可复用这些能力。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from openai import APIConnectionError, APIStatusError
from pydantic import ValidationError

from .review_errors import ReviewCapabilityError, ReviewLimitError, ReviewResultError
from .review_runtime import ReviewRuntime


def _failure_details(exc: Exception) -> Dict[str, str]:
    """只公开服务端定义的错误原因，不打印原始模型响应、校验输入或请求凭据。"""
    # 客户端未实现工具调用时提示能力不匹配，不把它伪装成正常调查结论。
    if isinstance(exc, (ReviewCapabilityError, NotImplementedError)):
        return {
            "error_code": "tool_calling_not_supported",
            "error_message": "研判模型不支持原生工具调用，请配置兼容模型服务",
            "stop_reason": "unsupported_model",
        }
    # 没有通过校验的结构化提交，即使框架结束也不能当作报告完成。
    if isinstance(exc, ReviewResultError):
        return {
            "error_code": "structured_result_missing",
            "error_message": "框架未收到通过校验的结构化结果",
            "stop_reason": "failed",
        }
    # 远端 HTTP 失败只提取已知错误码，不能直接公开可能含内部信息的响应文本。
    if isinstance(exc, APIStatusError):
        # 非字典响应使用空对象，避免按键读取时发生第二次异常。
        body = exc.body if isinstance(exc.body, dict) else {}
        detail = body.get("detail", body.get("error", body))
        # 客户端支持工具绑定但远端拒绝 tools 时，仍应提示模型能力问题。
        if isinstance(detail, dict) and detail.get("code") == "tool_calling_not_supported":
            return {
                "error_code": "tool_calling_not_supported",
                "error_message": "当前推理服务不支持原生工具调用，请配置兼容的研判模型",
                "stop_reason": "unsupported_model",
            }
        # 401/403 单列为鉴权错误，其余 HTTP 错误统一为请求失败，便于定位配置问题。
        code = "model_auth_failed" if exc.status_code in (401, 403) else "model_request_failed"
        message = "研判模型认证失败" if code == "model_auth_failed" else "研判模型请求失败，请检查接口能力与配置"
        return {"error_code": code, "error_message": message, "stop_reason": "failed"}
    # 无法连接远端说明基础设施不可用，不能据此得出输入安全或无风险。
    if isinstance(exc, APIConnectionError):
        return {
            "error_code": "model_connection_failed",
            "error_message": "研判模型连接失败或超时",
            "stop_reason": "failed",
        }
    # 预算、期限或取消导致停止时，公开说明依据可能不完整。
    if isinstance(exc, ReviewLimitError):
        return {
            "error_code": "review_limit_reached",
            "error_message": "调查预算或任务有效期已用完",
            "stop_reason": "budget_exhausted",
        }
    # 校验异常仅公开固定文案，避免泄露 Pydantic 错误中包含的原始提交内容。
    if isinstance(exc, ValidationError):
        return {"error_code": "invalid_report", "error_message": "调查报告未通过结构校验", "stop_reason": "failed"}
    return {"error_code": "agent_execution_failed", "error_message": "智能体执行未完成", "stop_reason": "failed"}


def load_server_rules() -> List[Dict[str, str]]:
    # 步骤 1：从服务端配置定位规则文件；步骤 2：按 UTF-8 读取并解析 JSON。
    from ..config import get_settings

    data = json.loads(Path(get_settings().critique_requests_path).read_text(encoding="utf-8"))
    # 兼容带 critique_requests 键的对象和直接列表；其他结构返回空列表，不编造规则。
    return data.get("critique_requests", []) if isinstance(data, dict) else data if isinstance(data, list) else []


def make_review_runtime(steps: Any, user_input: str, **kwargs: Any) -> ReviewRuntime:
    # 步骤 1：读取服务设置；简化调用方未提供 settings 时，下面 getattr 使用明确默认值。
    settings = getattr(steps, "settings", None)

    def search(query: str) -> List[Dict[str, str]]:
        # 步骤 2：注入真实检索函数，只取案例列表；未命中或字段为 None 统一为空列表。
        result = steps._run_rag(query)
        return result.get("retrieved_contexts") or []

    # 步骤 3：组装任务独享运行空间；期限、进度回调等额外参数由后台任务入口显式注入。
    return ReviewRuntime(
        user_input=user_input,
        search=search,
        load_rules=load_server_rules,
        max_model_decisions_per_agent=getattr(settings, "review_agent_max_steps", 8),
        max_review_rounds=getattr(settings, "review_max_rounds", 2),
        model_request_timeout_seconds=getattr(settings, "review_model_timeout", 45.0),
        max_model_request_retries=getattr(settings, "review_model_max_retries", 2),
        **kwargs,
    )

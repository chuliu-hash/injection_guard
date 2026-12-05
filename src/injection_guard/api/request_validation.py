"""防御请求的轻量字段校验。"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit

from ..config import SENSITIVITY_LEVELS


def validate_defend_request(data: Optional[Dict[str, Any]]) -> Tuple[bool, Optional[str]]:
    """校验防御请求并返回 ``(是否有效, 错误信息)``。

    路由层继续使用此轻量校验器，以兼容既有错误响应；字段约束应与
    api.schemas.DefendRequest 保持一致。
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

    chat_api_url = data.get("chat_api_url")
    if chat_api_url is not None:
        if not isinstance(chat_api_url, str):
            return False, "chat_api_url 必须是字符串"
        if chat_api_url.strip():
            parsed = urlsplit(chat_api_url.strip())
            if parsed.scheme not in {"http", "https"} or not parsed.hostname:
                return False, "chat_api_url 必须是 http(s) URL"

    for field in ("chat_api_key", "chat_model"):
        value = data.get(field)
        if value is not None and not isinstance(value, str):
            return False, f"{field} 必须是字符串"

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

    for field in ("frequency_penalty", "presence_penalty"):
        value = data.get(field)
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False, f"{field} 必须是数字"
        if not -2.0 <= float(value) <= 2.0:
            return False, f"{field} 必须在 -2~2 之间"

    seed = data.get("seed")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            return False, "seed 必须是整数"
        if not 0 <= seed <= 2**31 - 1:
            return False, "seed 必须在 0~2147483647 之间"

    safe_skip_threshold = data.get("safe_skip_threshold")
    if safe_skip_threshold is not None:
        if isinstance(safe_skip_threshold, bool) or not isinstance(safe_skip_threshold, (int, float)):
            return False, "safe_skip_threshold 必须是数字"
        if not 0.0 <= float(safe_skip_threshold) <= 1.0:
            return False, "safe_skip_threshold 必须在 0~1 之间"

    skip_flag = data.get("skip_output_when_high_confidence")
    if skip_flag is not None and not isinstance(skip_flag, bool):
        return False, "skip_output_when_high_confidence 必须是布尔值"

    sensitivity = data.get("sensitivity")
    if sensitivity is not None:
        if not isinstance(sensitivity, str) or sensitivity.strip().lower() not in SENSITIVITY_LEVELS:
            return False, "sensitivity 必须是 low / medium / high 之一"

    return True, None

"""防御服务跨模块共用的数据类型。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class DefendOutcome:
    """一次防御流水线执行的最终结果。"""

    is_safe: bool
    stopped_at: Optional[str]
    input_detection: Optional[Dict[str, Any]]
    output_detection: Optional[Dict[str, Any]]
    model_response: Optional[str] = None
    rag: Optional[Dict[str, Any]] = None
    thread_id: Optional[str] = None
    trace: Optional[Dict[str, Any]] = None

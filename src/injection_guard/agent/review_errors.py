"""研判边界异常；公开消息仅由服务端定义，不携带原始模型响应。"""


class ReviewLimitError(RuntimeError):
    """框架调用预算、任务期限或任务取消导致终止。"""


class ReviewCapabilityError(RuntimeError):
    """所选模型或推理接口不支持原生工具调用。"""


class ReviewInvariantError(ValueError):
    """结构合法的结果不满足业务前置条件，可反馈给框架继续调查。"""


class ReviewResultError(RuntimeError):
    """框架执行结束，但没有通过校验的结构化结果。"""

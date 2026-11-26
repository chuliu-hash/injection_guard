"""本地流式推理的生成 token 计数与 SSE usage 测试。"""

from __future__ import annotations

import asyncio
import json

import torch

from injection_guard.services import llm_server
from injection_guard.services.llm_server import (
    ChatCompletionRequest,
    ChatMessage,
    StreamToken,
    _chunk_frame,
    _make_token_counting_streamer,
)


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(messages=[ChatMessage(role="user", content="hi")])


def _sse_payloads(frames: list[str]) -> list[dict]:
    payloads = []
    for frame in frames:
        assert frame.startswith("data: ")
        payload = frame.removeprefix("data: ").strip()
        if payload != "[DONE]":
            payloads.append(json.loads(payload))
    return payloads


def test_token_counting_streamer_skips_prompt_and_counts_generated_tokens() -> None:
    class FakeTokenizer:
        def decode(self, _tokens, **_kwargs):
            return ""

    streamer = _make_token_counting_streamer(FakeTokenizer())

    streamer.put(torch.tensor([[101, 102, 103]]))
    streamer.put(torch.tensor([[201, 202]]))

    assert streamer.generated_tokens == 2


def test_chunk_frame_usage_is_optional() -> None:
    without_usage = _chunk_frame("id", "model", 1, {"content": "a"})
    with_usage = _chunk_frame(
        "id",
        "model",
        1,
        {"content": "a"},
        usage={"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
    )

    assert "usage" not in json.loads(without_usage.removeprefix("data: ").strip())
    assert json.loads(with_usage.removeprefix("data: ").strip())["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 4,
        "total_tokens": 7,
    }


def test_stream_chat_completion_carries_cumulative_usage(monkeypatch) -> None:
    def fake_stream(_request):
        yield StreamToken(text="你", completion_tokens=1, prompt_tokens=10)
        yield StreamToken(text="好", completion_tokens=3, prompt_tokens=10)
        yield StreamToken(text="", completion_tokens=3, prompt_tokens=10)

    monkeypatch.setattr(llm_server, "_chat_completion_stream", fake_stream)

    async def collect():
        return [frame async for frame in llm_server._stream_chat_completion(_request())]

    payloads = _sse_payloads(asyncio.run(collect()))

    assert [payload.get("usage", {}).get("completion_tokens") for payload in payloads] == [
        None,
        1,
        3,
        3,
    ]
    assert payloads[-1]["choices"][0]["finish_reason"] == "stop"

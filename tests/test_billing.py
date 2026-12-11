"""Output tokens are recorded as billed, thinking tokens included (D46).

Gemini's OpenAI-compatible endpoint leaves thinking tokens out of ``completion_tokens`` and
counts them in ``total_tokens``; they are billed as output. Session E's ledger held about half
of the Gemini spend the console showed. Mistral's total is exactly prompt + completion.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from docrag.generate.llm import Message, billed_output_tokens
from tests.test_parallel import _sdk_client


@pytest.mark.parametrize(
    ("usage", "billed"),
    [
        ({"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1700}, 700),  # Gemini
        ({"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}, 100),  # Mistral
        ({"prompt_tokens": 1000, "completion_tokens": 100}, 100),  # no total reported
        ({"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 900}, 100),  # odd total
    ],
)
def test_billed_output_tokens(usage: dict[str, int], billed: int) -> None:
    assert billed_output_tokens(SimpleNamespace(**usage)) == billed
    assert billed_output_tokens(None) == 0


def test_thinking_tokens_are_priced_through_the_real_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "gemini-3.8-flash",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1700},
    }

    def handler(request: Any) -> Any:
        return httpx.Response(200, json=body)

    client = _sdk_client(monkeypatch, handler)
    r = client.complete([Message.user("read this chart")])
    assert (r.usage.input_tokens, r.usage.output_tokens) == (1000, 700)
    cfg = client.cfg
    expected = (1000 * cfg.input_price_per_m + 700 * cfg.output_price_per_m) / 1e6
    assert r.usage.cost_usd == pytest.approx(expected)

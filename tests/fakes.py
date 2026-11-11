"""Key-free stand-ins for provider SDK objects used by the LLM client tests."""

from __future__ import annotations

import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from docrag.generate.llm import _stub_fill


def last_user_text(kwargs: dict[str, Any]) -> str:
    for msg in reversed(kwargs["messages"]):
        if msg["role"] != "user":
            continue
        content = msg["content"]
        if isinstance(content, str):
            return content
        for part in content:
            if part.get("type") == "text":
                return str(part["text"])
    return ""


def default_reply(kwargs: dict[str, Any]) -> str:
    """Schema-shaped JSON (same deterministic filler as the stub provider) or an echo."""
    text = last_user_text(kwargs)
    rf = kwargs.get("response_format") or {}
    if rf.get("type") == "json_schema":
        return json.dumps(_stub_fill(rf["json_schema"]["schema"], text))
    return f"FAKE: {text[:80]}"


def completion(text: Any, prompt_tokens: int = 100, completion_tokens: int = 20) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            prompt_tokens_details=None,
        ),
    )


class FakeOpenAI:
    """Minimal ``openai.OpenAI`` look-alike: records every request, replies via ``reply``.

    ``before`` runs ahead of every chat request and may raise (e.g. a 429) to simulate
    provider failures.
    """

    def __init__(
        self,
        reply: Callable[[dict[str, Any]], Any] = default_reply,
        models: list[dict[str, Any]] | None = None,
        before: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.list_calls = 0
        self._reply = reply
        self._models = models or []
        self._before = before
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.models = SimpleNamespace(list=self._list)

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        if self._before is not None:
            self._before(kwargs)
        return completion(self._reply(kwargs))

    def _list(self) -> list[dict[str, Any]]:
        self.list_calls += 1
        return list(self._models)

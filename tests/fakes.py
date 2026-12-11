"""Key-free stand-ins for provider SDK objects used by the LLM client tests."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

from docrag.generate.llm import _messages_fingerprint, _stub_fill
from docrag.utils.cache import content_key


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


class FakeTime:
    """A clock that only moves when something sleeps on it (or a test advances it)."""

    def __init__(self, start: float) -> None:
        self.t = start
        self.sleeps: list[float] = []
        self._lock = threading.Lock()  # worker threads sleep on it concurrently

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.sleeps.append(seconds)
            self.t += max(0.0, seconds)

    def advance(self, seconds: float) -> None:
        with self._lock:
            self.t += seconds


def rate_limit_error(body: dict[str, Any], headers: dict[str, str] | None = None) -> Exception:
    """A real ``openai.RateLimitError`` (HTTP 429) carrying ``body`` and ``headers``."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    response = httpx.Response(429, headers=headers or {}, json=body, request=request)
    return openai.RateLimitError("rate limited", response=response, body=body)


# What Gemini sends when the free-tier requests-per-day quota is used up / per-minute limit is hit.
GEMINI_DAILY_429 = {
    "error": {
        "code": 429,
        "message": "You exceeded your current quota, please check your plan and billing details.",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [
                    {
                        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
                        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                    }
                ],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"},
        ],
    }
}
GEMINI_MINUTE_429 = {
    "error": {
        "code": 429,
        "message": "Resource has been exhausted (e.g. check quota).",
        "status": "RESOURCE_EXHAUSTED",
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
            },
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "7s"},
        ],
    }
}


class QuotaAfter:
    """Stand-in for a provider whose daily quota runs out partway through a stage.

    Install with ``monkeypatch.setattr(LLMClient, "_call", QuotaAfter(n).wrap(LLMClient._call))``:
    the first ``allowed`` provider calls go through, every later one raises the same
    ``QuotaExhausted`` the rate limiter raises. ``calls`` counts provider calls that were made.
    """

    def __init__(self, allowed: int | None) -> None:
        self.allowed = allowed
        self.calls = 0
        self.refused = 0
        self.fingerprints: list[str] = []  # one per provider call that was made
        self.systems: list[str] = []

    def wrap(self, original: Callable[..., Any]) -> Callable[..., Any]:
        from datetime import UTC, datetime

        from docrag.utils.usage import QuotaExhausted

        def _call(client: Any, *args: Any, **kwargs: Any) -> Any:
            if self.allowed is not None and self.calls >= self.allowed:
                self.refused += 1
                raise QuotaExhausted(
                    client.cfg.model, "daily", datetime(2026, 11, 12, 8, 0, tzinfo=UTC)
                )
            self.calls += 1
            messages, system, json_schema = args[0], args[1], args[2]
            self.systems.append(system or "")
            self.fingerprints.append(
                content_key(
                    client.cfg.model, system or "", _messages_fingerprint(messages), json_schema
                )
            )
            return original(client, *args, **kwargs)

        return _call

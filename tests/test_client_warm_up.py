"""The answer model's API client is loaded and connected before the first question (D84), and an
answer's wait for its first words is told apart: the client, the connection, the provider. All of
it through the real SDK and real connections to a fake provider on this machine; no key."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

import docrag.api.main as main
import docrag.generate.llm as llm
from docrag.config import DEFAULT_BASE_CONFIG, LLMModelConfig, get_settings, load_config
from docrag.generate.answerer import AnswerSchema
from docrag.generate.llm import LiveReply, LLMClient, LLMError, Message
from docrag.utils.cost import get_tracker

KEY = "not-a-real-key-123"
ANSWER = {"answer": "42", "citations": [], "refused": False, "reasoning": "r"}
THINKS_S = 0.05  # how long the fake provider takes to begin a reply


class Provider:
    """A chat endpoint on this machine. ``requests`` has each request's method, path and
    connection; ``status`` and ``slow_s`` make the model list fail or hang."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, int]] = []
        self.status = 200
        self.slow_s = 0.0
        self.url = ""


def _chunk(text: str, finish: str | None = None, usage: Any = None) -> bytes:
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": finish}
    d = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m"}
    return b"data: " + json.dumps({**d, "choices": [choice], "usage": usage}).encode() + b"\n\n"


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Provider]:
    fake = Provider()
    n_connections = iter(range(1000))

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # connections are kept

        def setup(self) -> None:
            super().setup()
            self.connection_id = next(n_connections)

        def log_message(self, *args: Any) -> None: ...

        def reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            fake.requests.append(("GET", self.path, self.connection_id))
            time.sleep(fake.slow_s)
            body = {"object": "list", "data": []} if fake.status == 200 else {"message": KEY}
            self.reply(fake.status, "application/json", json.dumps(body).encode())

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["content-length"]))
            fake.requests.append(("POST", self.path, self.connection_id))
            time.sleep(THINKS_S)
            usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
            events = _chunk(json.dumps(ANSWER)) + _chunk("", "stop", usage) + b"data: [DONE]\n\n"
            self.reply(200, "text/event-stream", events)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    fake.url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("MISTRAL_API_KEY", KEY)
    get_settings.cache_clear()
    yield fake
    server.shutdown()
    server.server_close()


def _cfg(url: str) -> LLMModelConfig:
    model = load_config(DEFAULT_BASE_CONFIG).answerer_model
    assert model.provider == "openai_compatible" and model.api_key_env == "MISTRAL_API_KEY"
    return model.model_copy(update={"base_url": url})


def _ask(client: LLMClient) -> LiveReply:
    live = LiveReply(lambda _: None)
    r = client.complete([Message.user("q")], schema=AnswerSchema, live=live, use_cache=False)
    assert r.parsed == AnswerSchema(**ANSWER) and live.attempts == 1
    return live


def _adds_up(live: LiveReply) -> bool:
    assert live.first_token_ms is not None and live.wait_ms is not None
    assert live.client_ms is not None and live.connect_ms is not None
    parts = live.client_ms + live.connect_ms + live.wait_ms
    return live.wait_ms >= THINKS_S * 900 and parts == pytest.approx(live.first_token_ms)


def test_the_first_answer_uses_the_connection_the_warm_up_opened(provider: Provider) -> None:
    client = LLMClient(_cfg(provider.url))
    warm = client.warm_up()
    assert warm is not None and warm.load_s >= 0 and warm.request_s > 0
    # one free request: nothing is generated, nothing is counted as spent
    assert provider.requests == [("GET", "/v1/models", 0)]
    assert get_tracker().total_usd == 0

    live = _ask(client)
    assert provider.requests[1:] == [("POST", "/v1/chat/completions", 0)]  # the same connection
    assert live.connect_ms == 0.0 and _adds_up(live)


def test_a_connection_that_was_idle_too_long_is_opened_again_and_timed(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "KEEP_CONNECTION_S", 0.0)
    client = LLMClient(_cfg(provider.url))
    client.warm_up()
    time.sleep(0.05)
    live = _ask(client)
    assert [r[2] for r in provider.requests] == [0, 1]
    assert live.connect_ms is not None and live.connect_ms > 0 and _adds_up(live)


def test_without_a_warm_up_the_first_answer_loads_and_connects_itself(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = LLMClient(_cfg(provider.url))
    load = client._get_openai_client

    def slow_load(served: bool = False) -> Any:
        time.sleep(0.03)
        return load(served)

    monkeypatch.setattr(client, "_get_openai_client", slow_load)
    live = _ask(client)
    assert [r[0] for r in provider.requests] == ["POST"]
    assert live.client_ms is not None and live.client_ms >= 27
    assert live.connect_ms is not None and live.connect_ms > 0 and _adds_up(live)


def test_loading_the_client_leaves_nothing_of_the_sdk_to_import(provider: Provider) -> None:
    """So the time to load it is told whole, and no request waits for an import. In a process of
    its own, where nothing else has loaded the SDK."""
    script = f"""
import sys
from docrag.generate.llm import LiveReply, LLMClient, Message
from tests.test_client_warm_up import _cfg
assert "openai" not in sys.modules
client = LLMClient(_cfg({provider.url!r}))
client._load_served_client()
before = set(sys.modules)
client.warm_up()
client.complete([Message.user("q")], live=LiveReply(lambda _: None), use_cache=False)
print("late:", sorted(m for m in set(sys.modules) - before if m.startswith("openai")))
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "late: []" in done.stdout, done.stdout


def test_the_evaluations_client_is_made_as_before(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai

    made: list[dict[str, Any]] = []
    connections: list[dict[str, Any]] = []
    real, real_http = openai.OpenAI, openai.DefaultHttpxClient

    def spy(**kwargs: Any) -> Any:
        made.append(kwargs)
        return real(**kwargs)

    def spy_http(**kwargs: Any) -> Any:
        connections.append(kwargs)
        return real_http(**kwargs)

    monkeypatch.setattr(openai, "OpenAI", spy)
    monkeypatch.setattr(openai, "DefaultHttpxClient", spy_http)
    LLMClient(_cfg(provider.url))._get_openai_client()  # what every reply that is not streamed uses
    LLMClient(_cfg(provider.url)).warm_up()
    evaluation, served = made
    assert evaluation == {"api_key": KEY, "base_url": provider.url, "max_retries": 0}
    # the served one differs in its connections only, not in its time limits
    assert set(served) - set(evaluation) == {"http_client"}
    assert served["http_client"].timeout == real(**evaluation).timeout
    [http] = connections
    kept, usual = http["limits"], openai.DEFAULT_CONNECTION_LIMITS
    assert kept.keepalive_expiry == llm.KEEP_CONNECTION_S > 180  # the recorder asks after 130 s
    assert (kept.max_connections, kept.max_keepalive_connections) == (
        usual.max_connections,
        usual.max_keepalive_connections,
    )


def _state(url: str, stub: bool = False) -> main.AppState:
    state = main.AppState()
    cfg = _cfg(url)
    state.answerer = SimpleNamespace(llm=llm.get_llm(cfg, stub=True) if stub else LLMClient(cfg))
    return state


def test_the_server_says_how_long_its_client_took(provider: Provider) -> None:
    said = _state(provider.url).warm_up_client()
    assert said is not None and said["error"] is None
    assert said["load_s"] >= 0 and said["request_s"] >= 0
    # the offline sample has no client to load
    assert _state(provider.url, stub=True).warm_up_client() is None
    assert len(provider.requests) == 1


def test_a_missing_key_is_reported_by_the_answer_as_before(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    from docrag.api.routes import provider_failure

    monkeypatch.setenv("MISTRAL_API_KEY", "")
    get_settings.cache_clear()
    state = _state(provider.url)
    said = state.warm_up_client()
    assert said == {"load_s": None, "request_s": None, "error": "missing API key MISTRAL_API_KEY"}
    with pytest.raises(LLMError) as e:
        state.answerer.llm.complete([Message.user("q")], live=LiveReply(lambda _: None))
    failure = provider_failure(e.value)
    assert failure is not None and failure[0] == 503 and "MISTRAL_API_KEY" in failure[1]
    assert provider.requests == []


@pytest.mark.parametrize(
    ("status", "slow_s", "error"),
    [(401, 0.0, "AuthenticationError"), (500, 0.0, "InternalServerError"), (200, 2.0, "Timeout")],
)
def test_a_failed_request_costs_the_connection_only(
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    status: int,
    slow_s: float,
    error: str,
) -> None:
    monkeypatch.setattr(llm, "WARM_UP_TIMEOUT_S", 0.3)
    provider.status, provider.slow_s = status, slow_s
    state = _state(provider.url)
    t0 = time.perf_counter()
    said = state.warm_up_client()
    assert time.perf_counter() - t0 < 1.5  # a provider that hangs does not hold the server up
    assert said is not None and error in said["error"]
    assert KEY not in caplog.text and KEY not in json.dumps(said)
    assert len(provider.requests) == 1  # not tried again
    _ask(state.answerer.llm)  # the first answer works as it does without a warm-up


def test_the_connections_time_holds_the_name_lookup_and_tls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = iter([10.0, 10.5, 11.0, 11.25])
    monkeypatch.setattr(llm, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    live = LiveReply(lambda _: None)
    live.sent()
    for name in ("connect_tcp.started", "connect_tcp.complete", "start_tls.started"):
        live.connection_event(f"connection.{name}", {})
    assert live.connect_ms == 500.0
    live.connection_event("connection.start_tls.complete", {})
    live.connection_event("http11.send_request_headers.started", {})
    assert live.connect_ms == 750.0
    monkeypatch.undo()
    live.sent()  # asked again: the times are the last request's
    assert (live.connect_ms, live.client_ms, live.wait_ms) == (None, None, None)

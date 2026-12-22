"""The server's warm-up loads the answer model's API client (D84), and an answer's wait for its
first words is told apart: the client, the connection, the provider.

Through the real SDK and real connections to a fake provider on this machine, over plain HTTP. For
TLS and a proxy the real HTTP library runs over a pretended network. No key."""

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
from docrag.config import (
    DEFAULT_BASE_CONFIG,
    REPO_ROOT,
    LLMModelConfig,
    get_settings,
    load_config,
)
from docrag.generate.answerer import AnswerSchema
from docrag.generate.llm import LiveReply, LLMClient, LLMError, Message, get_llm
from docrag.schemas import Answer
from docrag.utils.cost import get_tracker

KEY = "not-a-real-key-123"
ANSWER = {"answer": "42", "citations": [], "refused": False, "reasoning": "r"}
USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
THINKS_S = 0.05  # how long the fake provider takes to begin a reply


class Provider:
    """A chat endpoint on this machine; ``requests`` has each request's method and connection."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, int]] = []
        self.url = ""


def _reply(streamed: bool) -> bytes:
    text = json.dumps(ANSWER)
    d: dict[str, Any] = {"id": "x", "created": 0, "model": "m", "usage": USAGE}
    if not streamed:
        message = {"role": "assistant", "content": text}
        choice = {"index": 0, "message": message, "finish_reason": "stop"}
        return json.dumps({**d, "object": "chat.completion", "choices": [choice]}).encode()
    choice = {"index": 0, "delta": {"content": text}, "finish_reason": "stop"}
    chunk = json.dumps({**d, "object": "chat.completion.chunk", "choices": [choice]})
    return f"data: {chunk}\n\ndata: [DONE]\n\n".encode()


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

        def do_GET(self) -> None:
            fake.requests.append(("GET", self.connection_id))
            self.send_error(404)

        def do_POST(self) -> None:
            asked = json.loads(self.rfile.read(int(self.headers["content-length"])))
            fake.requests.append(("POST", self.connection_id))
            time.sleep(THINKS_S)
            streamed = bool(asked.get("stream"))
            body = _reply(streamed)
            self.send_response(200)
            kind = "text/event-stream" if streamed else "application/json"
            self.send_header("content-type", kind)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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


def _client(url: str, server: bool = True) -> LLMClient:
    client = LLMClient(_cfg(url))
    assert client.time_connections is False
    client.time_connections = server
    return client


def _ask(client: LLMClient, streamed: bool = True) -> LiveReply:
    live = LiveReply(lambda _: None)
    r = client.complete(
        [Message.user("q")], schema=AnswerSchema, live=live if streamed else None, use_cache=False
    )
    assert r.parsed == AnswerSchema(**ANSWER)
    return live


def test_the_warm_up_creates_the_client_the_answers_use_and_sends_nothing(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai

    made: list[Any] = []
    real = openai.OpenAI

    def spy(**kwargs: Any) -> Any:
        made.append(real(**kwargs))
        return made[-1]

    monkeypatch.setattr(openai, "OpenAI", spy)
    client = _client(provider.url)
    took = client.warm_up()
    assert took is not None and took >= 0 and len(made) == 1
    assert provider.requests == [] and get_tracker().total_usd == 0
    _ask(client)
    _ask(client, streamed=False)
    assert len(made) == 1 and [method for method, _ in provider.requests] == ["POST", "POST"]


def test_after_the_warm_up_the_first_answer_imports_no_package(provider: Provider) -> None:
    """In a process of its own, where nothing else has loaded the SDK. The standard library may
    still load the little it needs to look up a host name."""
    script = f"""
import sys
from docrag.generate.llm import LiveReply, LLMClient, Message
from tests.test_client_load import _cfg
assert "openai" not in sys.modules
client = LLMClient(_cfg({provider.url!r}))
client.warm_up()
assert "openai" in sys.modules
before = set(sys.modules)
client.complete([Message.user("q")], live=LiveReply(lambda _: None), use_cache=False)
late = set(sys.modules) - before
print("late:", sorted(m for m in late if m.split(".")[0] not in sys.stdlib_module_names))
"""
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120, cwd=REPO_ROOT
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert "late: []" in done.stdout, done.stdout


def test_the_wait_for_the_first_words_is_told_apart(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = _client(provider.url)
    load = client._get_openai_client

    def slow_load() -> Any:
        time.sleep(0.03)
        return load()

    monkeypatch.setattr(client, "_get_openai_client", slow_load)
    live = _ask(client)
    assert live.first_token_ms is not None and live.provider_ms is not None
    assert live.client_ms is not None and live.connect_ms is not None
    assert live.client_ms >= 27 and live.connect_ms > 0  # sleeps may end a little early
    assert live.provider_ms >= THINKS_S * 900
    parts = live.client_ms + live.connect_ms + live.provider_ms
    assert parts == pytest.approx(live.first_token_ms)

    live.sent()  # asked again: the times are the last request's
    assert (live.first_token_ms, live.client_ms, live.connect_ms) == (None, None, None)
    assert live.provider_ms is None and live.attempts == 2


def test_the_server_reports_each_time_under_its_own_name() -> None:
    """Mixed up, they would still add up, and blame the wrong part."""
    from docrag.api.routes import _parts
    from docrag.api.search import Found
    from docrag.retrieve.router import RetrievalOutput

    live = LiveReply(lambda _: None)
    live.first_token_ms, live.client_ms, live.connect_ms = 100.0, 30.0, 20.0
    found = Found(output=RetrievalOutput(items=[]), how="fresh", search_ms=0.0)
    told = _parts(found, 0.0, 0.1, Answer(answer="42"), live).model.model_dump()
    times = {name: ms for name, ms in told.items() if name.endswith("_ms")}
    assert times == {
        "first_token_ms": 100.0,
        "client_ms": 30.0,
        "connect_ms": 20.0,
        "provider_ms": 50.0,
    }


def test_an_open_connection_is_used_again_and_a_plain_answer_may_come_first(
    provider: Provider,
) -> None:
    client = _client(provider.url)
    _ask(client, streamed=False)  # what POST /query does without stream=true
    live = _ask(client)
    assert [connection for _, connection in provider.requests] == [0, 0]
    assert live.connect_ms == 0.0 and live.provider_ms is not None


def test_only_the_servers_client_is_different_and_only_by_its_hook(
    provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> None:
    import openai

    made: list[dict[str, Any]] = []
    http: list[dict[str, Any]] = []
    real, real_http = openai.OpenAI, openai.DefaultHttpxClient

    def spy(**kwargs: Any) -> Any:
        made.append(kwargs)
        return real(**kwargs)

    def spy_http(**kwargs: Any) -> Any:
        http.append(kwargs)
        return real_http(**kwargs)

    monkeypatch.setattr(openai, "OpenAI", spy)
    monkeypatch.setattr(openai, "DefaultHttpxClient", spy_http)
    live = _ask(_client(provider.url, server=False))  # as the evaluation has it
    assert live.connect_ms is None and live.provider_ms is None  # not known, so not told
    _client(provider.url).warm_up()
    evaluation, server = made
    usual = {"api_key": KEY, "base_url": provider.url, "max_retries": 0}
    assert evaluation == {**usual, "http_client": None}  # None: the SDK creates its own
    assert server == {**usual, "http_client": server["http_client"]}
    assert [set(given) for given in http] == [{"event_hooks"}]  # the rest is the SDK's default
    assert server["http_client"].timeout == real(**evaluation).timeout


@pytest.mark.parametrize("proxy", [False, True])
def test_the_connections_time_holds_tls_also_through_a_proxy(proxy: bool) -> None:
    """The HTTP library's own events for ``https://``: 30 ms for TCP, 30 ms for TLS."""
    import httpcore2

    class Stream(httpcore2.MockStream):
        def start_tls(self, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.03)
            return self

    class Network(httpcore2.MockBackend):
        def connect_tcp(self, *args: Any, **kwargs: Any) -> Any:
            time.sleep(0.03)
            tunnel = [b"HTTP/1.1 200 OK\r\n\r\n"] if proxy else []
            return Stream([*tunnel, b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n"])

    live = LiveReply(lambda _: None)
    live.sent()
    network = Network([])
    pool = (
        httpcore2.HTTPProxy(proxy_url="http://proxy.test:3128", network_backend=network)
        if proxy
        else httpcore2.ConnectionPool(network_backend=network)
    )
    with pool:
        pool.request("GET", "https://provider.test", extensions={"trace": live.connection_event})
    assert live.connect_ms is not None and live.connect_ms >= 54


def _state(client: LLMClient) -> main.AppState:
    state = main.AppState()
    state.answerer = SimpleNamespace(llm=client)
    return state


def test_the_server_loads_the_client_unless_there_is_none(provider: Provider) -> None:
    took = _state(_client(provider.url)).load_client()
    assert took is not None and took >= 0
    assert _state(get_llm(_cfg(provider.url), stub=True)).load_client() is None


def test_a_missing_key_is_reported_by_the_answer_as_before(
    provider: Provider, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from docrag.api.routes import provider_failure

    monkeypatch.setenv("MISTRAL_API_KEY", "")
    get_settings.cache_clear()
    client = _client(provider.url)
    assert _state(client).load_client() is None
    assert "missing API key MISTRAL_API_KEY" in caplog.text
    with pytest.raises(LLMError) as e:
        _ask(client)
    failure = provider_failure(e.value)
    assert failure is not None and failure[0] == 503 and "MISTRAL_API_KEY" in failure[1]
    assert provider.requests == []


def test_a_failed_load_is_tried_again_by_the_first_answer(
    provider: Provider, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import openai

    def broken(**kwargs: Any) -> Any:
        raise RuntimeError(f"cannot use {kwargs['api_key']}")

    client = _client(provider.url)
    with monkeypatch.context() as m:
        m.setattr(openai, "OpenAI", broken)
        assert _state(client).load_client() is None
    assert "RuntimeError" in caplog.text and KEY not in caplog.text
    _ask(client)

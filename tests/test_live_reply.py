"""A streamed model reply (PROGRESS.md D80), through the real OpenAI SDK over a fake transport:
the answer's text arrives while the model writes it, and everything else (the request, the
parsed reply, the cache, the spend, retries and stops) is as for a reply that is not streamed."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.generate.answerer import AnswerSchema, AnswerText
from docrag.generate.llm import (
    LiveReply,
    LLMClient,
    LLMError,
    Message,
    ProviderHTTPError,
    UnusableReply,
)
from docrag.utils.cost import get_tracker
from docrag.utils.usage import BillingStop

ANSWER = {
    "answer": 'Revenue was "$50,567 million" + up 5%\n€ 😀',
    "citations": ["MSFT_2025:p78:table1"],
    "refused": False,
    "reasoning": "It is in the table.",
}
USAGE = {"prompt_tokens": 1000, "completion_tokens": 40, "total_tokens": 1040}


def _chunk(text: Any = None, finish: str | None = None, usage: Any = None) -> bytes:
    d = {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "mistral-small-2603",
        "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": finish}],
        "usage": usage,
    }
    return b"data: " + json.dumps(d).encode() + b"\n\n"


class Script(httpx.SyncByteStream):
    """The body of a streamed reply, one piece per read; an exception in it breaks the reply off."""

    def __init__(self, items: list[Any], log: list[str]) -> None:
        self.items, self.log = items, log

    def __iter__(self) -> Iterator[bytes]:
        for item in self.items:
            if isinstance(item, Exception):
                raise item
            self.log.append("sent")
            yield item


def _pieces(text: str, size: int = 7) -> list[bytes]:
    return [_chunk(text[i : i + size]) for i in range(0, len(text), size)]


def _full(text: str, usage: Any = USAGE, finish: str = "stop") -> list[Any]:
    return [_chunk(""), *_pieces(text), _chunk("", finish, usage), b"data: [DONE]\n\n"]


class Endpoint:
    """Answers each request with the next of ``replies``: a body to stream, or a response."""

    def __init__(self, *replies: list[Any] | httpx.Response) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []
        self.log: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        headers = {"content-type": "text/event-stream", "x-ratelimit-limit-req-minute": "100"}
        return httpx.Response(200, stream=Script(reply, self.log), headers=headers)


def _client(endpoint: Endpoint) -> LLMClient:
    import openai

    cfg = load_config(DEFAULT_BASE_CONFIG).answerer_model
    client = LLMClient(cfg)
    client._client = openai.OpenAI(
        api_key="test",
        base_url="https://provider.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(endpoint)),
    )
    return client


def _ask(client: LLMClient, live: LiveReply | None) -> Any:
    return client.complete(
        [Message.user("What was revenue?")], system="s", schema=AnswerSchema, live=live
    )


def _plain(text: str, usage: Any = USAGE) -> httpx.Response:
    choice = {
        "index": 0,
        "message": {"role": "assistant", "content": text},
        "finish_reason": "stop",
    }
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m"}
    return httpx.Response(200, json={**body, "choices": [choice], "usage": usage})


def test_the_text_arrives_while_it_is_written_and_the_result_is_the_same() -> None:
    raw = json.dumps(ANSWER)
    endpoint = Endpoint(_full(raw))
    heard: list[str] = []

    def hear(piece: str) -> None:
        heard.append(piece)
        endpoint.log.append("heard")

    live = LiveReply(hear)
    client = _client(endpoint)
    resp = _ask(client, live)
    assert "".join(heard) == raw == resp.text and len(heard) > 5
    # each piece is heard before the next one is read: nothing waits for the end
    first = endpoint.log.index("heard")
    assert endpoint.log[first : first + 6] == ["heard", "sent"] * 3
    assert resp.parsed == AnswerSchema(**ANSWER) and resp.stop_reason == "stop"
    assert live.attempts == 1 and live.first_token_ms is not None
    assert client.rate_limit_headers == {"x-ratelimit-limit-req-minute": "100"}
    spent = get_tracker().total_usd
    assert (resp.usage.input_tokens, resp.usage.output_tokens) == (1000, 40)
    assert spent == pytest.approx((1000 * 0.15 + 40 * 0.60) / 1e6)

    # the same request without streaming: the same body but for "stream", the same cache entry
    plain_endpoint = Endpoint(_plain(raw))
    plain = _client(plain_endpoint)
    plain.complete(
        [Message.user("What was revenue?")], system="s", schema=AnswerSchema, use_cache=False
    )
    assert endpoint.requests == [{**plain_endpoint.requests[0], "stream": True}]
    again = _ask(plain, None)
    assert again.cached and again.parsed == resp.parsed and len(plain_endpoint.requests) == 1


def test_a_cached_reply_brings_no_pieces_and_costs_nothing() -> None:
    client = _client(Endpoint(_full(json.dumps(ANSWER))))
    _ask(client, LiveReply(lambda _: None))
    spent = get_tracker().total_usd
    heard: list[str] = []
    live = LiveReply(heard.append)
    assert _ask(client, live).cached
    assert heard == [] and live.attempts == 0 and get_tracker().total_usd == spent


@pytest.mark.parametrize(
    "broken",
    [
        [*_pieces('{"answer": "Reven'), httpx.ReadError("connection reset")],
        [*_pieces('{"answer": "Reven')],  # ends without a finish_reason
        [*_pieces('{"answer": "Reven'), _chunk("", "error")],
        [*_pieces('{"answer": "Reven'), b'data: {"error": {"message": "overloaded"}}\n\n'],
        [*_pieces('{"answer": "Reven'), b"data: upstream connect error\n\n"],
        [*_pieces('{"answer": "Reven'), b"data: \xe2\x82"],
    ],
    ids=["reset", "cut short", "finish error", "error event", "not JSON", "not UTF-8"],
)
def test_a_reply_that_breaks_off_is_asked_again_and_never_an_answer(broken: list[Any]) -> None:
    raw = json.dumps(ANSWER)
    endpoint = Endpoint(broken, _full(raw))
    heard: list[str] = []
    live = LiveReply(heard.append, lambda: heard.append("<restart>"))
    resp = _ask(_client(endpoint), live)
    text = "".join(heard)
    assert text == '{"answer": "Reven<restart>' + raw and resp.parsed == AnswerSchema(**ANSWER)
    assert live.attempts == 2 and len(endpoint.requests) == 2
    assert get_tracker().total_usd == pytest.approx((1000 * 0.15 + 40 * 0.60) / 1e6)


def test_429_and_402_work_as_without_streaming() -> None:
    raw = json.dumps(ANSWER)
    slow_down = httpx.Response(429, json={"message": "slow"}, headers={"retry-after": "3"})
    endpoint = Endpoint(slow_down, _full(raw), httpx.Response(402, json={"message": "no credit"}))
    client = _client(endpoint)
    live = LiveReply(lambda _: None)
    assert _ask(client, live).text == raw and live.attempts == 2
    spent = get_tracker().total_usd
    with pytest.raises(BillingStop):
        client.complete([Message.user("more")], schema=AnswerSchema, live=LiveReply(lambda _: None))
    assert len(endpoint.requests) == 3 and get_tracker().total_usd == spent  # never retried


def test_an_endpoint_that_refuses_streaming_gets_the_plain_request() -> None:
    raw = json.dumps(ANSWER)
    refused = httpx.Response(422, json={"message": "stream: not with this response_format"})
    endpoint = Endpoint(refused, _plain(raw), _plain(raw))
    client = _client(endpoint)
    heard: list[str] = []
    assert _ask(client, LiveReply(heard.append)).parsed == AnswerSchema(**ANSWER)
    client.complete([Message.user("next")], schema=AnswerSchema, live=LiveReply(heard.append))
    assert [r.get("stream") for r in endpoint.requests] == [True, None, None] and heard == []


def test_a_question_refused_for_its_content_does_not_stop_the_streaming() -> None:
    bad = httpx.Response(400, json={"message": "bad request"})
    raw = json.dumps(ANSWER)
    endpoint = Endpoint(bad, httpx.Response(400, json={"message": "bad request"}), _full(raw))
    client = _client(endpoint)
    with pytest.raises(ProviderHTTPError):  # refused either way: the error, as always
        client.complete([Message.user("bad")], schema=AnswerSchema, live=LiveReply(print))
    heard: list[str] = []
    assert _ask(client, LiveReply(heard.append)).text == raw == "".join(heard)
    assert [r.get("stream") for r in endpoint.requests] == [True, None, True]


def test_a_reply_that_ends_in_an_error_but_was_billed_is_counted_once() -> None:
    endpoint = Endpoint(_full('{"answer": "Revenue wa', finish="error"))
    with pytest.raises(UnusableReply):  # as without streaming: not asked again, not cached
        _ask(_client(endpoint), LiveReply(lambda _: None))
    assert len(endpoint.requests) == 1
    assert get_tracker().total_usd == pytest.approx((1000 * 0.15 + 40 * 0.60) / 1e6)


def test_a_reply_cut_off_by_the_token_cap_is_unusable_and_counted() -> None:
    endpoint = Endpoint(_full('{"answer": "Revenue wa', finish="length"))
    client = _client(endpoint)
    with pytest.raises(UnusableReply):
        _ask(client, LiveReply(lambda _: None))
    assert get_tracker().total_usd == pytest.approx((1000 * 0.15 + 40 * 0.60) / 1e6)
    assert len(endpoint.requests) == 1


def test_a_reply_without_usage_is_counted_at_its_worst_case() -> None:
    client = _client(Endpoint(_full(json.dumps(ANSWER), usage=None)))
    worst = client._worst_case_usd(
        [Message.user("What was revenue?")], "s", AnswerSchema.model_json_schema(), 1024
    )
    _ask(client, LiveReply(lambda _: None))
    assert 0.5 * worst < get_tracker().total_usd <= 1.2 * worst


def test_a_listener_that_went_away_does_not_lose_the_reply() -> None:
    def gone(_: str) -> None:
        raise RuntimeError("the event loop is closed")

    resp = _ask(_client(Endpoint(_full(json.dumps(ANSWER)))), LiveReply(gone))
    assert resp.parsed == AnswerSchema(**ANSWER) and get_tracker().total_usd > 0


def test_the_answers_text_is_decoded_piece_by_piece() -> None:
    for ascii_only in (True, False):
        raw = json.dumps(ANSWER, ensure_ascii=ascii_only)
        for size in (1, 2, 3, 5, 11, len(raw)):
            t = AnswerText()
            got = [t.feed(raw[i : i + size]) for i in range(0, len(raw), size)]
            assert "".join(got) == ANSWER["answer"], (ascii_only, size)
    fenced = AnswerText()
    assert fenced.feed('```json\n{ "answer" : "a\\\\b\\"c", "x": "y"}') == 'a\\b"c'


@pytest.mark.parametrize(
    "raw",
    ['{"reasoning": "the \\"answer\\": \\"x\\"", "answer": "y"}', "no JSON at all", '["answer"]'],
)
def test_a_reply_in_another_shape_shows_nothing_early(raw: str) -> None:
    t = AnswerText()
    assert "".join(t.feed(c) for c in raw) == ""


def test_the_failure_after_all_retries_is_an_error() -> None:
    client = _client(Endpoint(*[[_chunk("{")] for _ in range(20)]))
    with pytest.raises(LLMError, match="gave up after"):
        _ask(client, LiveReply(lambda _: None))
    assert get_tracker().total_usd == 0

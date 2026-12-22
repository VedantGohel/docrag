"""The search preview's latency check (``docrag preview-latency``, D76) against a fake server."""

from __future__ import annotations

import urllib.parse
from typing import Any

import pytest

from docrag.api.search import KEEP
from docrag.preview_latency import SAMPLE_QUESTIONS, markdown, measure, typing_queries


def test_typing_queries_are_the_prefixes_the_page_would_ask() -> None:
    assert typing_queries(["Who is Bolt's auditor?", "a b c d"]) == [
        "Who is Bolt's",
        "Who is Bolt's auditor?",
        "a b c",
        "a b c d",
    ]
    # the page previews from three words on, so a shorter question is never timed
    assert typing_queries(["Two words", "One"]) == []


class FakeServer:
    def __init__(self, ms_per_request: float = 12.0, count: bool = True) -> None:
        self.now = 0.0
        self.ms = ms_per_request
        self.count = count
        self.previews = 0
        self.asked: list[str] = []

    def clock(self) -> float:
        return self.now

    def get(self, url: str) -> dict[str, Any]:
        if url.endswith("/metrics"):
            return {"previews": self.previews, "preview_p50_ms": 11.0, "preview_p95_ms": 14.0}
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["q"][0]
        self.asked.append(q)
        self.now += self.ms / 1000
        if self.count:
            self.previews += 1
        return {"q": q, "pages": [], "search_only": True}


def test_measure_times_every_request_and_checks_the_server_count() -> None:
    srv = FakeServer()
    res = measure("http://x", ["a b c d e"], n=10, warmup=2, get=srv.get, clock=srv.clock)
    assert srv.asked[:2] == ["a b c", "a b c d"]  # warm-up, untimed
    assert len(srv.asked) == 12
    assert res["requests"] == 10 and res["distinct_queries"] == 3 and res["questions"] == 1
    assert res["client_p50_ms"] == pytest.approx(12.0) and res["client_max_ms"] == 12.0
    assert res["server_previews"] == 12 and res["server_p95_ms"] == 14.0
    text = markdown(res, "stub models, offline sample", "abc123")
    assert "| client (HTTP, one at a time) | 10 | 12.0 | 12.0 | 12.0 |" in text
    assert "Run `abc123`; 3 distinct queries from 1 questions" in text


def test_measure_refuses_an_answer_or_a_count_that_is_not_a_preview() -> None:
    srv = FakeServer(count=False)
    with pytest.raises(RuntimeError, match="counted 0 previews"):
        measure("http://x", ["a b c"], n=3, warmup=0, get=srv.get, clock=srv.clock)

    def answer(url: str) -> dict[str, Any]:
        return {"previews": 0} if url.endswith("/metrics") else {"answer": "42"}

    with pytest.raises(RuntimeError, match="unexpected /retrieve answer"):
        measure("http://x", ["a b c"], n=1, warmup=0, get=answer)
    with pytest.raises(ValueError, match="nothing to time"):
        measure("http://x", ["too short"], n=1, get=answer)


def test_the_untimed_previews_go_through_their_own_fetch() -> None:
    """D78: on a cold server the first preview loads the embedder; the untimed ones get the
    caller's long timeout, the timed ones keep the default."""
    srv = FakeServer()
    warmed: list[str] = []

    def warm_get(url: str) -> dict[str, Any]:
        warmed.append(url)
        return srv.get(url)

    measure(
        "http://x", ["a b c d e"], n=4, warmup=2, get=srv.get, clock=srv.clock, warm_get=warm_get
    )
    assert [urllib.parse.parse_qs(urllib.parse.urlparse(u).query)["q"][0] for u in warmed] == [
        "a b c",
        "a b c d",
    ]
    assert len(srv.asked) == 6


def test_no_timed_preview_is_one_the_server_remembers() -> None:
    """D80: the server keeps the last searches, so the timed queries must be more than it keeps,
    and must not start with the untimed ones."""
    assert len(set(typing_queries(SAMPLE_QUESTIONS))) > KEEP
    asked: list[str] = []

    def get(url: str) -> dict[str, Any]:
        if url.endswith("/metrics"):
            return {"previews": len(asked), "preview_p50_ms": 1.0, "preview_p95_ms": 1.0}
        asked.append(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["q"][0])
        return {"search_only": True, "pages": []}

    alike = "What share of Core Health's revenue is generated in Europe?"  # starts like another
    got = measure("http://x", [*SAMPLE_QUESTIONS, alike], n=100, get=get)
    assert got["distinct_queries"] == len(set(asked))
    for i, q in enumerate(asked):
        assert q not in asked[max(0, i - KEEP) : i]

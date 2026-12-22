"""API tests over the synthetic corpus with the stub pipeline (no keys, no model downloads)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docrag.eval.runner import ensure_indexes
from docrag.ingest.pipeline import ingest_corpus
from tests.test_integration import _cfg, corpus  # noqa: F401  (fixture re-export)

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
PAGE_JS = FRONTEND / "assets" / "app.js"

pytestmark = pytest.mark.integration


@pytest.fixture
def client(corpus: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]  # noqa: F811
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    ensure_indexes(cfg, stub=True)
    import docrag.api.main as main

    monkeypatch.setenv("DOCRAG_STUB", "1")
    monkeypatch.setenv("DOCRAG_EAGER_LOAD", "false")
    state = main.AppState()
    state.cfg = cfg
    from docrag.generate.answerer import Answerer
    from docrag.retrieve.router import build_retriever

    state.retriever = build_retriever(cfg, stub=True)
    state.answerer = Answerer(cfg, state.retriever, stub=True)
    state.stub = True
    state.ready = True
    monkeypatch.setattr(main, "state", state)
    import docrag.api.routes as routes

    monkeypatch.setattr(routes, "state", state)
    with TestClient(main.app) as c:
        yield c


def test_health_and_config(client: TestClient) -> None:
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["ready"] is True and h["qdrant"] is True
    assert h["warm_up_s"] is None and h["client_load_s"] is None  # DOCRAG_WARM_UP (D78, D84)
    c = client.get("/config").json()
    assert c["run_hash"] == h["run_hash"] and c["config"]["pipeline"] == "A"
    assert "x-request-id" in client.get("/health").headers


def test_ready_is_503_until_the_pipeline_is_loaded(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D70: Docker's healthcheck reads /ready; /health is liveness and always answers 200."""
    import docrag.api.routes as routes

    r = client.get("/ready")
    assert r.status_code == 200 and r.json()["ready"] is True
    monkeypatch.setattr(routes.state, "ready", False)
    monkeypatch.setattr(routes.state, "error", "a file the pipeline needs is missing: x")
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json() == {"ready": False, "status": "error", "error": routes.state.error}
    assert client.get("/health").status_code == 200


def test_query_json(client: TestClient) -> None:
    r = client.post("/query", json={"question": "How many manufacturing plants does Bolt operate?"})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["answer"] and d["context"] and d["run_hash"]
    assert set(d["citations"]) <= {e["element_id"] for e in d["cited_elements"]} | set(
        d["ungrounded_citations"]
    )
    assert d["ungrounded_citations"] == []
    for e in d["cited_elements"]:
        assert 0.0 <= e["bbox"]["l"] <= e["bbox"]["r"] <= 1.0
    r2 = client.post("/query", json={"question": "hi"})
    assert r2.status_code == 422


def test_query_stream_sse(client: TestClient) -> None:
    with client.stream(
        "POST", "/query", json={"question": "Who is Bolt's auditor?", "stream": True}
    ) as r:
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("text/event-stream")
        body = "".join(r.iter_text())
    events = [
        line.split(":", 1)[1].strip() for line in body.splitlines() if line.startswith("event:")
    ]
    assert (
        events[0] == "status"
        and "retrieved" in events
        and "answer" in events
        and events[-1] == "done"
    )
    assert "answer_delta" in events
    payloads = [
        json.loads(line.split(":", 1)[1])
        for line in body.splitlines()
        if line.startswith("data:") and line.split(":", 1)[1].strip()
    ]
    final = next(p for p in payloads if "cited_elements" in p)
    assert final["answer"]


def _parse_like_the_frontend(body: str) -> list[tuple[str, dict[str, object]]]:
    """frontend/index.html's readSSE, without its CRLF repair: an event ends at a blank line
    ("\\n\\n") and is made of "event:" and "data:" lines."""
    out: list[tuple[str, dict[str, object]]] = []
    buf = body
    while (idx := buf.find("\n\n")) >= 0:
        raw, buf = buf[:idx], buf[idx + 2 :]
        ev, data = "message", ""
        for line in raw.split("\n"):
            if line.startswith("event:"):
                ev = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if data:
            out.append((ev, json.loads(data)))
    return out


def test_the_demo_page_parses_every_streamed_event(client: TestClient) -> None:
    """Session D's demo waited 300 s for an answer that had arrived (D68): the stream used
    "\\r\\n" line endings and the page's reader splits events at "\\n\\n". splitlines() above
    accepts both, so only a parse done the page's way catches it."""
    with client.stream(
        "POST", "/query", json={"question": "Who is Bolt's auditor?", "stream": True}
    ) as r:
        raw = b"".join(r.iter_bytes()).decode("utf-8")
    assert "\r" not in raw
    events = _parse_like_the_frontend(raw)
    names = [ev for ev, _ in events]
    assert names[0] == "status" and names[-1] == "done" and "retrieved" in names
    answer = next(d for ev, d in events if ev == "answer")
    assert answer["answer"] and "latency_ms" in answer and "cited_elements" in answer
    # the page also repairs CRLF itself, and says so when a stream ends without an answer
    script = PAGE_JS.read_text(encoding="utf-8")
    assert ".replace(/\\r\\n/g, '\\n')" in script
    assert "the answer stream ended without an answer" in script


def test_the_reported_time_includes_the_retrieval(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session R's second recording took 7.78 s from Enter to the answer while the page said
    4.69 s (D79): the streamed answer's clock started after the retrieval. Both ways of asking
    now report the whole time and its two parts, and /metrics counts the whole time."""
    import docrag.api.routes as routes

    real_retrieve, real_answer = routes.state.retriever.retrieve, routes.state.answerer.answer

    def retrieve(question: str) -> object:
        time.sleep(0.3)
        return real_retrieve(question)

    def answer(question: str, items, **live):  # type: ignore[no-untyped-def]
        time.sleep(0.1)
        return real_answer(question, items, **live)

    monkeypatch.setattr(routes.state.retriever, "retrieve", retrieve)
    monkeypatch.setattr(routes.state.answerer, "answer", answer)
    routes.state.latencies.clear()
    question = "Who is Bolt's auditor?"
    streamed = next(d for ev, d in _stream(client, question) if ev == "answer")
    plain = client.post("/query", json={"question": question}).json()
    for d in (streamed, plain):
        search, model, whole = (
            float(str(d[k])) for k in ("retrieve_ms", "generate_ms", "latency_ms")
        )
        assert search >= 290 and 90 <= model < search
        assert whole >= search + model - 0.2
    assert len(routes.state.latencies) == 2 and min(routes.state.latencies) >= 390


def test_a_copied_context_tag_is_cited_and_drawn(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session D's demo answer cited "element_id=AAPL_2024:p38:table0", the whole context tag;
    the page struck it out as ungrounded and drew no region (D69). The answerer here cites
    exactly that way; the page must get the plain id, grounded, with its region."""
    import docrag.api.routes as routes
    from docrag.schemas import Answer

    real = routes.state.answerer.answer

    def tagged(question: str, items, **live):  # type: ignore[no-untyped-def]
        ans, used = real(question, items, **live)
        first = next(e for it in used for e in it.element_ids)
        return Answer(
            answer=ans.answer,
            citations=[f"element_id={first}"],
            is_refusal=False,
            raw=ans.raw,
            usage=ans.usage,
        ), used

    monkeypatch.setattr(routes.state.answerer, "answer", tagged)
    with client.stream(
        "POST", "/query", json={"question": "Who is Bolt's auditor?", "stream": True}
    ) as r:
        raw = b"".join(r.iter_bytes()).decode("utf-8")
    answer = next(d for ev, d in _parse_like_the_frontend(raw) if ev == "answer")
    assert answer["ungrounded_citations"] == []
    cited = answer["cited_elements"]
    assert isinstance(cited, list) and len(cited) == 1
    assert answer["citations"] == [cited[0]["element_id"]]
    assert not str(cited[0]["element_id"]).startswith("element_id=")
    assert 0.0 <= cited[0]["bbox"]["l"] <= cited[0]["bbox"]["r"] <= 1.0
    d = client.post("/query", json={"question": "Who is Bolt's auditor?"}).json()
    assert d["ungrounded_citations"] == [] and len(d["cited_elements"]) == 1


def _stream(client: TestClient, question: str) -> list[tuple[str, dict[str, object]]]:
    with client.stream("POST", "/query", json={"question": question, "stream": True}) as r:
        assert r.status_code == 200
        return _parse_like_the_frontend(b"".join(r.iter_bytes()).decode("utf-8"))


def test_a_missing_key_is_a_clear_error_not_a_hang(client: TestClient) -> None:
    """D70: the real answer model with no key (the tests blank every provider key) answers
    503 naming the key, and the stream ends with an error event the page shows."""
    import docrag.api.routes as routes
    from docrag.generate.answerer import Answerer

    cfg = routes.state.cfg
    routes.state.answerer = Answerer(cfg, routes.state.retriever, stub=False)
    key = cfg.models.llm(cfg.generation.model).api_key_env
    assert key == "MISTRAL_API_KEY"
    r = client.post("/query", json={"question": "Who is Bolt's auditor?"})
    assert r.status_code == 503
    assert "not configured" in r.json()["detail"] and key in r.json()["detail"]
    events = _stream(client, "Who is Bolt's auditor?")
    names = [ev for ev, _ in events]
    assert names[-2:] == ["error", "done"] and "answer" not in names
    err = events[-2][1]
    assert err["status"] == 503 and key in str(err["error"])
    script = PAGE_JS.read_text(encoding="utf-8")
    assert "ev === 'error'" in script and "JSON.parse(t).detail" in script


@pytest.mark.parametrize(
    ("exc", "status", "words"),
    [
        ("unavailable", 502, "the model call failed"),
        ("billing", 503, "provider stopped"),
        ("ceiling", 503, "spend ceiling"),
    ],
)
def test_a_failed_model_call_is_a_clear_error(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, exc: str, status: int, words: str
) -> None:
    import docrag.api.routes as routes
    from docrag.generate.llm import ProviderUnavailable
    from docrag.utils.cost import SpendCeilingExceeded
    from docrag.utils.usage import BillingStop

    errors: dict[str, Exception] = {
        "unavailable": ProviderUnavailable("mistral-small-2603: HTTP 503 from the provider"),
        "billing": BillingStop("mistral-small-2603", 402, "no credits"),
        "ceiling": SpendCeilingExceeded("mistral ceiling $8.00 reached"),
    }

    def fail(question: str, items, **live):  # type: ignore[no-untyped-def]
        raise errors[exc]

    monkeypatch.setattr(routes.state.answerer, "answer", fail)
    r = client.post("/query", json={"question": "Who is Bolt's auditor?"})
    assert r.status_code == status and words in r.json()["detail"]
    err = [d for ev, d in _stream(client, "Who is Bolt's auditor?") if ev == "error"]
    assert err and err[0]["status"] == status and words in str(err[0]["error"])


def test_a_model_that_does_not_answer_times_out(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    import docrag.api.routes as routes

    monkeypatch.setenv("DOCRAG_ANSWER_TIMEOUT_S", "0.3")

    def slow(question: str, items, **live):  # type: ignore[no-untyped-def]
        time.sleep(1.5)
        raise AssertionError("never reached in time")

    monkeypatch.setattr(routes.state.answerer, "answer", slow)
    t0 = time.perf_counter()
    r = client.post("/query", json={"question": "Who is Bolt's auditor?"})
    assert r.status_code == 504 and "did not answer within" in r.json()["detail"]
    err = [d for ev, d in _stream(client, "Who is Bolt's auditor?") if ev == "error"]
    assert err and err[0]["status"] == 504
    assert time.perf_counter() - t0 < 1.4 * 2  # each request returned before the model did


def test_a_bug_in_the_stream_is_reported_not_silent(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docrag.api.routes as routes

    def broken(question: str, items, **live):  # type: ignore[no-untyped-def]
        raise ValueError("a bug")

    monkeypatch.setattr(routes.state.answerer, "answer", broken)
    err = [d for ev, d in _stream(client, "Who is Bolt's auditor?") if ev == "error"]
    assert err and err[0]["status"] == 500 and "internal error" in str(err[0]["error"])
    assert "a bug" not in str(err[0]["error"])  # no internals to the page


def test_the_answers_text_streams_while_it_is_written(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D80: the deltas are the answer's text as the model writes it, not the finished answer cut
    into words; the citations are checked on the complete reply, in ``answer``."""
    import docrag.api.routes as routes

    question = "How many manufacturing plants does Bolt operate?"
    events = _stream(client, question)
    names = [ev for ev, _ in events]
    deltas = [d for ev, d in events if ev == "answer_delta"]
    answer = next(d for ev, d in events if ev == "answer")
    assert "".join(str(d["text"]) for d in deltas) == answer["answer"] and len(deltas) > 1
    assert not any("reset" in d or "citations" in d for d in deltas)
    assert names.index("answer") > max(i for i, ev in enumerate(names) if ev == "answer_delta")
    model = answer["model"]
    assert isinstance(model, dict)
    assert model["requests"] == 1 and model["cached"] is False
    assert 0 <= float(str(model["first_token_ms"])) <= float(str(answer["generate_ms"])) + 1
    # D84: the offline model has no client to load and nothing to connect to
    assert model["client_ms"] is model["connect_ms"] is model["provider_ms"] is None

    # the same question again: a cached reply arrives whole, in one delta
    again = _stream(client, question)
    assert [d["text"] for ev, d in again if ev == "answer_delta"] == [answer["answer"]]
    cached = next(d for ev, d in again if ev == "answer")
    assert cached["model"] == {**model, "cached": True, "requests": 0, "first_token_ms": None}
    assert (cached["answer"], cached["citations"]) == (answer["answer"], answer["citations"])

    # a reply that breaks off and is asked again: the page is told to start over
    real = routes.state.answerer.answer

    def breaks_off(q: str, items, live):  # type: ignore[no-untyped-def]
        live.sent()
        live.got('{"answer": "Bolt op')
        return real("Who is Bolt's auditor?", items, live=live)

    monkeypatch.setattr(routes.state.answerer, "answer", breaks_off)
    events = _stream(client, "Who audits Bolt?")
    deltas = [d for ev, d in events if ev == "answer_delta"]
    at = next(i for i, d in enumerate(deltas) if d.get("reset"))
    assert "".join(str(d["text"]) for d in deltas[:at]) == "Bolt op"
    answer = next(d for ev, d in events if ev == "answer")
    assert "".join(str(d["text"]) for d in deltas[at:]) == answer["answer"]


def test_an_answer_whose_visitor_left_keeps_its_thread_until_it_ends(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its thread cannot be stopped. Freed early, its place would go to the next request, and
    visitors who leave could pile up threads and paid calls without a limit."""
    import asyncio
    import threading

    from anyio.to_thread import current_default_thread_limiter

    import docrag.api.routes as routes

    writing, go_on, ended = threading.Event(), threading.Event(), threading.Event()

    def slow(question: str, items, **live):  # type: ignore[no-untyped-def]
        writing.set()
        assert go_on.wait(5)
        ended.set()
        raise RuntimeError("nobody reads this")

    monkeypatch.setattr(routes.state.answerer, "answer", slow)

    async def leave_early() -> tuple[int, int]:
        events = routes.answer_events("Who is Bolt's auditor?")
        async for ev in events:
            if ev["event"] == "status" and "generating" in ev["data"]:
                break
        reading = asyncio.ensure_future(anext(events))
        while not writing.is_set():
            await asyncio.sleep(0.005)
        reading.cancel()  # the visitor closes the page
        await asyncio.gather(reading, return_exceptions=True)
        await events.aclose()
        held = current_default_thread_limiter().borrowed_tokens
        go_on.set()
        while routes._left_running:
            await asyncio.sleep(0.005)
        return held, current_default_thread_limiter().borrowed_tokens

    assert asyncio.run(leave_early()) == (1, 0)
    assert ended.is_set() and routes.state.search._answers == 0


def test_a_question_prepared_while_it_was_typed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """D80: POST /prepare runs the served search and nothing else; the answer to the same text
    uses it, and its context is the one an unprepared search gives."""
    import docrag.api.routes as routes

    question = "Who is Bolt's auditor?"
    unprepared = client.post("/query", json={"question": question}).json()
    assert unprepared["search"] == "fresh"
    routes.state._search = None  # forget it, as a restart would
    real_retrieve, real_answer = routes.state.retriever.retrieve, routes.state.answerer.answer
    searched: list[str] = []
    answered: list[str] = []

    def retrieve(q: str) -> object:
        searched.append(q)
        time.sleep(0.2)
        return real_retrieve(q)

    def answer(q: str, items, **live):  # type: ignore[no-untyped-def]
        answered.append(q)
        return real_answer(q, items, **live)

    monkeypatch.setattr(routes.state.retriever, "retrieve", retrieve)
    monkeypatch.setattr(routes.state.answerer, "answer", answer)
    before = client.get("/metrics").json()
    t0 = time.perf_counter()
    r = client.post("/prepare", json={"question": question})
    assert r.status_code == 202 and r.json() == {"preparing": True}
    assert time.perf_counter() - t0 < 0.15  # it does not wait for the search
    while question not in routes.state.search._kept:
        time.sleep(0.01)
    after = client.get("/metrics").json()
    assert answered == [] and after["requests"] == before["requests"]
    assert after["spend_usd_total"] == before["spend_usd_total"]

    prepared = client.post("/query", json={"question": question}).json()
    assert searched == [question] and answered == [question]
    assert prepared["search"] == "ready"
    assert prepared["search_ms"] >= 190 and prepared["retrieve_ms"] < 100
    assert prepared["context"] == unprepared["context"] and prepared["context"]
    for key in ("answer", "citations", "cited_elements", "queries", "run_hash"):
        assert prepared[key] == unprepared[key]
    events = _stream(client, question)
    assert next(d for ev, d in events if ev == "retrieved")["search"] == "ready"
    assert searched == [question]

    assert client.post("/prepare", json={"question": "hi"}).status_code == 422
    monkeypatch.setattr(routes.state.search, "can_prepare", False)
    r = client.post("/prepare", json={"question": "What was revenue in 2024?"})
    assert r.status_code == 409 and "calls a model" in r.json()["detail"]


def test_page_png_and_elements(client: TestClient) -> None:
    r = client.get("/docs/ACME_2024/page/1.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png"
    assert client.get("/docs/NOPE_2024/page/1.png").status_code == 404
    e = client.get("/elements/ACME_2024:p1:text0").json()
    assert e["page"] == 1 and e["type"] == "text"
    assert client.get("/elements/nope").status_code == 404


def test_metrics_and_index_page(client: TestClient) -> None:
    client.post("/query", json={"question": "What was the effective tax rate in 2024?"})
    m = client.get("/metrics").json()
    assert m["requests"] >= 1 and m["latency_p50_ms"] is not None
    assert "spend_ceiling_usd" in m and m["cache"]["hits"] >= 0
    html = client.get("/").text
    assert "<title>DocRAG Demo</title>" in html and 'src="/assets/app.js"' in html
    docs = client.get("/documents").json()
    assert {d["doc_id"] for d in docs} == {"ACME_2024", "BOLT_2024", "CORE_2024"}
    assert os.environ.get("DOCRAG_STUB") == "1"


# -- the search preview behind the demo's type-ahead (GET /retrieve, D76) -----------------------
PREVIEW_Q = "How many manufacturing plants does Bolt operate"


def test_retrieve_previews_pages_without_any_model_call(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The preview is the served first retrieval stage only: no query transform, no reranker,
    no answer model, so it never spends anything."""
    import docrag.api.routes as routes

    def no_model(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("the search preview must not call a model")

    monkeypatch.setattr(routes.state.answerer, "answer", no_model)
    monkeypatch.setattr(routes.state.retriever.transformer, "transform", no_model)
    if routes.state.retriever.reranker is not None:
        monkeypatch.setattr(routes.state.retriever.reranker, "score", no_model)
    r = client.get("/retrieve", params={"q": PREVIEW_Q})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["search_only"] is True and d["q"] == PREVIEW_Q and d["latency_ms"] >= 0
    pages = d["pages"]
    assert 1 <= len(pages) <= 5
    assert [p["rank"] for p in pages] == list(range(1, len(pages) + 1))
    assert len({(p["doc_id"], p["page"]) for p in pages}) == len(pages)  # distinct pages
    assert ("BOLT_2024", 1) in {(p["doc_id"], p["page"]) for p in pages}
    for p in pages:
        el = p["element"]
        assert el is not None and el["element_id"].startswith(f"{p['doc_id']}:p{p['page']}:")
        assert el["bbox"] == client.get(f"/elements/{el['element_id']}").json()["bbox"]
        b = el["bbox"]
        assert 0.0 <= b["l"] < b["r"] <= 1.0 and 0.0 <= b["t"] < b["b"] <= 1.0


def test_retrieve_follows_the_served_first_stage(client: TestClient) -> None:
    """Its pages are those of the fused candidate list, in order (the answer reranks it)."""
    import docrag.api.routes as routes

    cands = routes.state.retriever._text_candidates([PREVIEW_Q])
    seen: list[tuple[str, int]] = []
    elements: list[str] = []
    for it in cands:
        for pg in it.pages:
            if (it.doc_id, pg) not in seen:
                seen.append((it.doc_id, pg))
                elements.append(next(e for e in it.element_ids if f":p{pg}:" in e))
    got = client.get("/retrieve", params={"q": PREVIEW_Q, "n": 3}).json()["pages"]
    assert [(p["doc_id"], p["page"]) for p in got] == seen[:3]
    # the element to outline is that candidate's first one on the page
    assert [p["element"]["element_id"] for p in got] == elements[:3]


def test_retrieve_validates_its_input(client: TestClient) -> None:
    assert client.get("/retrieve", params={"q": "ab"}).status_code == 422
    assert client.get("/retrieve", params={"q": PREVIEW_Q, "n": 0}).status_code == 422
    assert client.get("/retrieve", params={"q": PREVIEW_Q, "n": 13}).status_code == 422
    assert client.get("/retrieve").status_code == 422


def test_retrieve_without_a_text_index_says_so(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docrag.api.routes as routes

    monkeypatch.setattr(routes.state.retriever, "index", None)
    r = client.get("/retrieve", params={"q": PREVIEW_Q})
    assert r.status_code == 409 and "text index" in r.json()["detail"]


def test_retrieve_is_counted_apart_from_answers(client: TestClient) -> None:
    before = client.get("/metrics").json()
    for _ in range(3):
        assert client.get("/retrieve", params={"q": PREVIEW_Q}).status_code == 200
    m = client.get("/metrics").json()
    assert m["previews"] == before["previews"] + 3 and m["requests"] == before["requests"]
    assert m["preview_p50_ms"] is not None and m["preview_p95_ms"] >= m["preview_p50_ms"]


def test_page_thumbnails(client: TestClient) -> None:
    import io

    from PIL import Image

    from docrag.ingest.thumbs import THUMB_WIDTH, thumb_path

    r = client.get("/docs/BOLT_2024/thumb/1.webp")
    assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
    assert r.content[:4] == b"RIFF" and r.content[8:12] == b"WEBP"
    assert "max-age" in r.headers["cache-control"]
    with Image.open(io.BytesIO(r.content)) as im:
        assert im.width == THUMB_WIDTH and im.height > im.width  # a portrait page
    assert thumb_path("BOLT_2024", 1).exists()  # made once, then served from the file
    assert client.get("/docs/BOLT_2024/thumb/1.webp").content == r.content
    assert client.get("/docs/NOPE_2024/thumb/1.webp").status_code == 404
    assert client.get("/docs/BOLT_2024/thumb/0.webp").status_code == 404
    assert client.get("/docs/BOLT_2024/thumb/99.webp").status_code == 404


def test_opening_the_page_starts_the_load_if_nothing_has(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The page only watches /health until the service is ready. With DOCRAG_EAGER_LOAD=false, or
    after a failed start, no other request comes that would begin a load (D81)."""
    import docrag.api.main as main

    state = main.state
    loads = threading.Event()
    monkeypatch.setattr(state, "load", loads.set)
    client.get("/")
    assert not loads.wait(0.2)  # it is loaded
    state.ready = False
    client.get("/health")
    assert not loads.wait(0.2)  # a health check does not ask for it
    with state._lock:
        client.get("/")
        assert not loads.wait(0.2)  # it is under way
    client.get("/")
    assert loads.wait(5)


def test_the_page_brings_its_own_fonts_and_calls_no_one_else(client: TestClient) -> None:
    """No CDN: the page, its style and its script name no other host, and the two fonts are
    served from here together with their licences (D81)."""
    page = client.get("/").text
    css, js = client.get("/assets/app.css"), client.get("/assets/app.js")
    assert css.headers["content-type"].startswith("text/css")
    assert css.headers["cache-control"] == js.headers["cache-control"] == "no-cache"
    for text in (page, css.text, js.text):
        assert "https://" not in text
        assert set(re.findall(r"http://[^/'\"]+", text)) <= {
            "http://www.w3.org"
        }  # the SVG namespace
    fonts = re.findall(r'url\("(/assets/fonts/[^"]+)"\)', css.text)
    assert len(fonts) == 2 and all(f'href="{f}"' in page for f in fonts)
    for f in fonts:
        r = client.get(f)
        assert r.status_code == 200 and r.content[:4] == b"wOF2", f
        assert "max-age=31536000" in r.headers["cache-control"]
    for name in ("Newsreader-OFL.txt", "PublicSans-OFL.txt"):
        licence = client.get(f"/assets/fonts/{name}").text
        assert "licensed under the SIL Open Font License, Version 1.1" in licence, name


def test_the_demo_page_previews_and_never_answers_on_a_pause(client: TestClient) -> None:
    """The page calls /retrieve while typing (at least 3 words, about one request per 250 ms;
    tests/test_demo_page.py runs that in a browser) and /query only on submit; it labels the
    dashed preview box and the solid cited box."""
    script = client.get("/assets/app.js").text
    assert "/retrieve?q=" in script and "/thumb/" in script
    assert "best match so far (search only)" in script and "cited by the answer" in script
    assert "prefers-reduced-motion" in script and "AbortController" not in script
    assert "MIN_WORDS = 3, EVERY_MS = 250" in script and "MOVE_MS = 200" in script
    # /query is posted from ask() only, which runs on submit, "Ask again" or an example click
    assert script.count("fetch('/query'") == 1
    typing = script.split("$('q').addEventListener('input'", 1)[1]
    typing = typing.split("function showPreview", 1)[0]
    assert "pump()" in typing and "ask(" not in typing

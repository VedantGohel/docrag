"""API tests over the synthetic corpus with the stub pipeline (no keys, no model downloads)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from docrag.eval.runner import ensure_indexes
from docrag.ingest.pipeline import ingest_corpus
from tests.test_integration import _cfg, corpus  # noqa: F401  (fixture re-export)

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
    html = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(
        encoding="utf-8"
    )
    assert ".replace(/\\r\\n/g, '\\n')" in html
    assert "the answer stream ended without an answer" in html


def test_a_copied_context_tag_is_cited_and_drawn(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session D's demo answer cited "element_id=AAPL_2024:p38:table0", the whole context tag;
    the page struck it out as ungrounded and drew no region (D69). The answerer here cites
    exactly that way; the page must get the plain id, grounded, with its region."""
    import docrag.api.routes as routes
    from docrag.schemas import Answer

    real = routes.state.answerer.answer

    def tagged(question: str, items):  # type: ignore[no-untyped-def]
        ans, used = real(question, items)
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
    html = (Path(__file__).resolve().parents[1] / "frontend" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "ev === 'error'" in html and "JSON.parse(t).detail" in html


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

    def fail(question: str, items):  # type: ignore[no-untyped-def]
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

    def slow(question: str, items):  # type: ignore[no-untyped-def]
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

    def broken(question: str, items):  # type: ignore[no-untyped-def]
        raise ValueError("a bug")

    monkeypatch.setattr(routes.state.answerer, "answer", broken)
    err = [d for ev, d in _stream(client, "Who is Bolt's auditor?") if ev == "error"]
    assert err and err[0]["status"] == 500 and "internal error" in str(err[0]["error"])
    assert "a bug" not in str(err[0]["error"])  # no internals to the page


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
    assert "<title>DocRAG Demo</title>" in html and "/query" in html
    docs = client.get("/documents").json()
    assert {d["doc_id"] for d in docs} == {"ACME_2024", "BOLT_2024", "CORE_2024"}
    assert os.environ.get("DOCRAG_STUB") == "1"

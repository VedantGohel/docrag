"""API routes."""

from __future__ import annotations

import asyncio
import functools
import json
import os
import time
from collections.abc import AsyncIterator
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from docrag.api.main import FRONTEND, serving_overrides, state
from docrag.api.preview import DEFAULT_PAGES, MAX_PAGES, PreviewUnavailable, preview_pages
from docrag.api.search import Found
from docrag.config import REPO_ROOT
from docrag.eval.metrics import percentile
from docrag.generate.answerer import AnswerText
from docrag.generate.citations import verify_citations
from docrag.generate.llm import LiveReply, LLMError, ProviderRateLimited
from docrag.ingest.acquire import load_documents
from docrag.ingest.render import page_image_path, render_document
from docrag.ingest.thumbs import ensure_thumbnail, thumb_path
from docrag.schemas import Answer, Document, RetrievedItem
from docrag.utils.cost import SpendCeilingExceeded
from docrag.utils.logging import get_logger, request_id_var
from docrag.utils.usage import QuotaStop

router = APIRouter()
log = get_logger("docrag.api")


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    stream: bool = False


class PrepareRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class ElementOut(BaseModel):
    element_id: str
    doc_id: str
    page: int
    type: str
    bbox: dict[str, float]
    text_preview: str = ""


class ContextOut(BaseModel):
    chunk_id: str
    doc_id: str
    pages: list[int]
    kind: str
    score: float
    rank: int
    element_ids: list[str]
    text_preview: str


class ModelStats(BaseModel):
    input_tokens: int
    output_tokens: int
    cached: bool
    requests: int | None  # sent for this reply, retries included; known for a streamed answer
    # Of the last request sent, known for a streamed answer: how long the first text took, and what
    # of it was loading the API client, opening a connection and waiting for the provider (D84)
    first_token_ms: float | None
    client_ms: float | None
    connect_ms: float | None
    wait_ms: float | None


class AnswerParts(BaseModel):
    """Where an answer's ``latency_ms`` went (D79, D80)."""

    retrieve_ms: float  # what this answer waited for the search, reranking included
    search: str  # "fresh": it ran now; "ready": prepared before; "joined": it was running
    search_ms: float  # how long that search took, whenever it ran
    generate_ms: float  # the answer model
    model: ModelStats


class QueryResponse(AnswerParts):
    request_id: str
    question: str
    answer: str
    is_refusal: bool
    citations: list[str]
    ungrounded_citations: list[str]
    cited_elements: list[ElementOut]
    context: list[ContextOut]
    latency_ms: float  # from the request to the answer: retrieve_ms + generate_ms and the rest
    cost_usd: float
    run_hash: str
    queries: list[str]


def _require_ready() -> None:
    if not state.ready:
        state.load()
    if not state.ready:
        raise HTTPException(status_code=503, detail=state.error or "pipeline is loading")


def _element_out(eid: str) -> ElementOut | None:
    idx = state.retriever.index if state.retriever is not None else None
    if idx is None:
        return None
    el = idx.elements.get(eid)
    if el is None:
        return None
    preview = (el.table_markdown or el.text or "")[:200]
    return ElementOut(
        element_id=el.element_id,
        doc_id=el.doc_id,
        page=el.page,
        type=el.type.value,
        bbox=el.bbox.model_dump(),
        text_preview=preview,
    )


def _context_out(items: list[RetrievedItem]) -> list[ContextOut]:
    out = []
    for it in items:
        text = state.retriever.text_of(it)
        out.append(
            ContextOut(
                chunk_id=it.chunk_id,
                doc_id=it.doc_id,
                pages=it.pages,
                kind=it.kind,
                score=it.score,
                rank=it.rank,
                element_ids=it.element_ids,
                text_preview=text[:400],
            )
        )
    return out


def answer_timeout_s() -> float:
    """How long a request waits for retrieval or the answer model (D70). The model client may
    retry for longer; the request answers 504 instead of hanging."""
    return float(os.environ.get("DOCRAG_ANSWER_TIMEOUT_S", "120"))


def provider_failure(e: BaseException) -> tuple[int, str] | None:
    """HTTP status and a plain message for a request the model side could not serve (D70):
    a missing key, a refused or failed call, a quota or spend stop, a timeout. ``None`` for
    anything else, which is a bug and stays a 500."""
    if isinstance(e, TimeoutError):
        return 504, f"the model did not answer within {answer_timeout_s():.0f} s; try again"
    if isinstance(e, SpendCeilingExceeded):
        return 503, f"the spend ceiling is reached: {e}"
    if isinstance(e, QuotaStop):
        return 503, f"the model provider stopped this request: {e}"
    if isinstance(e, LLMError):
        msg = str(e)
        if msg.startswith("missing API key"):
            return 503, f"the answer model is not configured: {msg} (set it in the environment)"
        if isinstance(e, ProviderRateLimited):
            return 503, f"the model provider is rate-limiting requests: {msg}"
        return 502, f"the model call failed: {msg}"
    return None


_left_running: set[asyncio.Future[Any]] = set()


def _let_finish(job: asyncio.Future[Any]) -> None:
    """For a job nobody waits for any more. Its thread cannot be stopped, and cancelling the job
    would free its place among the server's threads while it still runs; so it runs to its end,
    and its error, if any, has been read."""
    if job.done():
        return
    _left_running.add(job)

    def ended(j: asyncio.Future[Any]) -> None:
        _left_running.discard(j)
        if not j.cancelled() and j.exception() is not None:
            log.info("an answer whose visitor had left failed: %s", j.exception())

    job.add_done_callback(ended)


async def _in_thread(fn: Any, *args: Any) -> Any:
    return await asyncio.wait_for(run_in_threadpool(fn, *args), timeout=answer_timeout_s())


def _run_query(question: str) -> QueryResponse:
    assert state.cfg is not None
    t0 = time.perf_counter()
    with state.search.answering():
        found = state.search.find(question)
        ro = found.output
        t1 = time.perf_counter()
        answer, used = state.answerer.answer(question, ro.items)
        t2 = time.perf_counter()
    rep = verify_citations(answer, used)
    latency = (time.perf_counter() - t0) * 1000
    cited = [e for e in (_element_out(c) for c in rep.grounded) if e is not None]
    state.record(latency)
    return QueryResponse(
        request_id=request_id_var.get() or "-",
        question=question,
        answer=answer.answer,
        is_refusal=answer.is_refusal,
        citations=rep.cited,
        ungrounded_citations=rep.ungrounded,
        cited_elements=cited,
        context=_context_out(used),
        latency_ms=round(latency, 1),
        **_parts(found, t1 - t0, t2 - t1, answer).model_dump(),
        cost_usd=round(ro.cost_usd + answer.usage.cost_usd, 6),
        run_hash=state.cfg.run_hash(),
        queries=ro.queries,
    )


@router.post("/query")
async def query(req: QueryRequest) -> Any:
    _require_ready()
    if not req.stream:
        try:
            return await _in_thread(_run_query, req.question)
        except Exception as e:
            failure = provider_failure(e)
            if failure is None:
                raise
            state.record(0.0, error=True)
            log.warning("query failed: %s", failure[1])
            raise HTTPException(status_code=failure[0], detail=failure[1]) from e

    async def events() -> AsyncIterator[dict[str, Any]]:
        try:
            async for ev in answer_events(req.question):
                yield ev
        except Exception as e:
            # The page shows this message instead of waiting (D70); a bug is still logged.
            failure = provider_failure(e)
            if failure is None:
                log.exception("query stream failed")
                failure = (500, f"internal error (request {request_id_var.get() or '-'})")
            else:
                log.warning("query stream failed: %s", failure[1])
            state.record(0.0, error=True)
            yield {
                "event": "error",
                "data": json.dumps({"status": failure[0], "error": failure[1]}),
            }
            yield {"event": "done", "data": "{}"}

    # "\n" line endings (D68): sse-starlette defaults to "\r\n", and the demo page's reader
    # ends an event at a blank line "\n\n"; with "\r\n" it never parsed one.
    return EventSourceResponse(events(), sep="\n")


@router.get("/retrieve")
async def retrieve(
    q: str = Query(min_length=3, max_length=2000, description="the question as typed so far"),
    n: int = Query(DEFAULT_PAGES, ge=1, le=MAX_PAGES, description="how many pages"),
) -> dict[str, Any]:
    """Search preview for the demo's type-ahead (D76): the served configuration's fused dense
    and sparse candidates for ``q``, as pages, best first. No query transform, no reranker and
    no model call, so it costs nothing. The answer (``POST /query``) reranks before it cites,
    so its page can differ from this preview's best match."""
    _require_ready()
    t0 = time.perf_counter()
    try:
        with state.search.previewing(q):
            pages = await _in_thread(preview_pages, state.retriever, q, n)
    except PreviewUnavailable as e:
        raise HTTPException(status_code=409, detail=str(e)) from e
    latency = (time.perf_counter() - t0) * 1000
    state.record_preview(latency)
    return {
        "q": q,
        "pages": pages,
        "search_only": True,
        "latency_ms": round(latency, 1),
        "run_hash": state.cfg.run_hash() if state.cfg else "",
    }


@router.post("/prepare", status_code=202)
async def prepare(req: PrepareRequest) -> dict[str, bool]:
    """Run the served retrieval, reranker included, for a question that may be asked next (D80).
    It answers at once; the search runs in the background when no preview or answer does, one at
    a time, the newest text first. ``/query`` with the same text then uses it. No model call.
    409 when the served configuration has a query transform, which would be one."""
    _require_ready()
    if not state.search.prepare(req.question):
        raise HTTPException(
            status_code=409, detail="this configuration's query transform calls a model"
        )
    return {"preparing": True}


async def answer_events(question: str) -> AsyncIterator[dict[str, Any]]:
    """The events of one streamed answer: status, retrieved, answer_delta..., answer, done.
    A failure raises out of it; ``query`` turns that into an ``error`` event (D70).

    ``answer_delta`` carries the answer's text as the model writes it. ``reset`` in one means that
    the reply broke off and starts again. The citations are checked on the complete reply, in
    ``answer``, whose text is the one that counts. Its times run from the request (D79)."""
    with state.search.answering():
        t0 = time.perf_counter()
        yield {"event": "status", "data": json.dumps({"stage": "retrieving"})}
        found = await _in_thread(state.search.find, question)
        t1 = time.perf_counter()
        ro = found.output
        yield {
            "event": "retrieved",
            "data": json.dumps(
                {
                    "queries": ro.queries,
                    "context": [c.model_dump() for c in _context_out(ro.items)],
                    "search": found.how,
                }
            ),
        }
        yield {"event": "status", "data": json.dumps({"stage": "generating"})}
        loop = asyncio.get_running_loop()
        pieces: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        text = AnswerText()

        def on_text(piece: str) -> None:  # called in the model call's thread
            if new := text.feed(piece):
                loop.call_soon_threadsafe(pieces.put_nowait, {"text": new})

        def on_restart() -> None:
            nonlocal text
            text = AnswerText()
            loop.call_soon_threadsafe(pieces.put_nowait, {"text": "", "reset": True})

        live = LiveReply(on_text, on_restart)
        reply = functools.partial(state.answerer.answer, question, ro.items, live=live)
        job = asyncio.ensure_future(_in_thread(reply))
        job.add_done_callback(lambda _: pieces.put_nowait(None))
        shown = False
        try:
            while (piece := await pieces.get()) is not None:
                shown = True
                yield {"event": "answer_delta", "data": json.dumps(piece)}
            answer, used = await job
        finally:
            _let_finish(job)  # the visitor left; a call already sent is still read and counted
        t2 = time.perf_counter()
        if not shown:  # a cached reply, or one the provider does not stream
            yield {"event": "answer_delta", "data": json.dumps({"text": answer.answer})}
        rep = verify_citations(answer, used)
        latency = (time.perf_counter() - t0) * 1000
        state.record(latency)
        cited = [e.model_dump() for e in (_element_out(c) for c in rep.grounded) if e is not None]
        yield {
            "event": "answer",
            "data": json.dumps(
                {
                    "answer": answer.answer,
                    "is_refusal": answer.is_refusal,
                    "citations": rep.cited,
                    "ungrounded_citations": rep.ungrounded,
                    "cited_elements": cited,
                    "latency_ms": round(latency, 1),
                    **_parts(found, t1 - t0, t2 - t1, answer, live).model_dump(),
                    "cost_usd": round(ro.cost_usd + answer.usage.cost_usd, 6),
                    "run_hash": state.cfg.run_hash() if state.cfg else "",
                }
            ),
        }
        yield {"event": "done", "data": "{}"}


def _parts(
    found: Found, waited_s: float, model_s: float, answer: Answer, live: LiveReply | None = None
) -> AnswerParts:
    u = answer.usage

    def ms(value: float | None) -> float | None:
        return None if value is None else round(value, 1)

    return AnswerParts(
        retrieve_ms=round(waited_s * 1000, 1),
        search=found.how,
        search_ms=round(found.search_ms, 1),
        generate_ms=round(model_s * 1000, 1),
        model=ModelStats(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cached=u.cached,
            requests=live.attempts if live is not None else None,
            first_token_ms=ms(live.first_token_ms) if live is not None else None,
            client_ms=ms(live.client_ms) if live is not None else None,
            connect_ms=ms(live.connect_ms) if live is not None else None,
            wait_ms=ms(live.wait_ms) if live is not None else None,
        ),
    )


@router.get("/ready")
async def ready() -> Any:
    """Readiness (D70): 200 once the pipeline is loaded; 503 with the reason while it loads or
    when it failed. Docker's healthcheck uses it. ``/health`` is liveness: it always answers."""
    if state.ready:
        return {"ready": True, "run_hash": state.cfg.run_hash() if state.cfg else None}
    return JSONResponse(
        {
            "ready": False,
            "status": "error" if state.error else "loading",
            "error": state.error,
        },
        status_code=503,
    )


@router.get("/health")
async def health() -> dict[str, Any]:
    qdrant_ok: bool | None = None
    if state.ready and state.retriever is not None and state.retriever.index is not None:
        try:
            qdrant_ok = bool(state.retriever.index.vectors.exists())
        except Exception:
            qdrant_ok = False
    status = "ok" if state.ready else ("error" if state.error else "loading")
    return {
        "status": status,
        "ready": state.ready,
        "error": state.error,
        "qdrant": qdrant_ok,
        "run_hash": state.cfg.run_hash() if state.cfg else None,
        "uptime_s": round(time.time() - state.started_at, 1),
        "stub": state.stub,
        "warm_up_s": state.warm_up_s,
        "client_warm_up": state.client_warm_up,
    }


@router.get("/config")
async def config() -> dict[str, Any]:
    _require_ready()
    assert state.cfg is not None
    return {
        "served": serving_overrides()[0],  # serve (the default), an arm, or an overlay (D70)
        "run_hash": state.cfg.run_hash(),
        "index_signature": state.cfg.index_signature(),
        "config": state.cfg.model_dump(mode="json"),
    }


@router.get("/metrics")
async def metrics() -> dict[str, Any]:
    from docrag.utils.cache import get_cache
    from docrag.utils.cost import get_tracker

    lat = list(state.latencies)
    prev = list(state.preview_latencies)
    tr = get_tracker()
    out: dict[str, Any] = {
        "requests": state.n_requests,
        "errors": state.n_errors,
        "latency_p50_ms": round(percentile(lat, 0.5), 1) if lat else None,
        "latency_p95_ms": round(percentile(lat, 0.95), 1) if lat else None,
        "previews": state.n_previews,
        "preview_p50_ms": round(percentile(prev, 0.5), 1) if prev else None,
        "preview_p95_ms": round(percentile(prev, 0.95), 1) if prev else None,
        "spend_usd_total": round(tr.total_usd, 4),
        "spend_ceiling_usd": tr.ceiling_usd,
        "cache": get_cache().stats.as_dict(),
        "index": state.retriever.index.meta if state.ready and state.retriever.index else None,
    }
    try:
        from docrag.eval.results_db import fetch_runs

        runs = fetch_runs()
        if runs and state.cfg is not None:
            mine = next((r for r in runs if r["run_hash"] == state.cfg.run_hash()), None)
            out["last_eval"] = (
                {
                    "run_hash": mine["run_hash"],
                    "metrics": mine["metrics"],
                    "per_category": mine["per_category"],
                }
                if mine
                else None
            )
    except Exception:
        out["last_eval"] = None
    return out


@router.get("/elements/{element_id}")
async def element(element_id: str) -> ElementOut:
    _require_ready()
    e = _element_out(element_id)
    if e is None:
        raise HTTPException(status_code=404, detail="unknown element")
    return e


@router.get("/docs/{doc_id}/page/{page}.png")
async def page_png(doc_id: str, page: int) -> FileResponse:
    _require_ready()
    assert state.cfg is not None
    dpi = state.cfg.ingest.dpi
    path = page_image_path(doc_id, page, dpi)
    if not path.exists():
        docs = _served_documents(state.cfg.corpus.manifest)
        if doc_id not in docs or page < 1 or page > docs[doc_id].n_pages:
            raise HTTPException(status_code=404, detail="unknown document/page")
        await run_in_threadpool(render_document, docs[doc_id], dpi, page)
    if not path.exists():
        raise HTTPException(status_code=404, detail="page not available")
    return FileResponse(
        str(path), media_type="image/png", headers={"cache-control": "public, max-age=86400"}
    )


@lru_cache(maxsize=4)
def _served_documents(manifest: str) -> dict[str, Document]:
    path = Path(manifest)
    path = path if path.is_absolute() else REPO_ROOT / path
    return {d.doc_id: d for d in load_documents(path)}


@router.get("/docs/{doc_id}/thumb/{page}.webp")
async def page_thumb(doc_id: str, page: int) -> FileResponse:
    """A small WebP of the page for the search preview's cards (D76). ``docrag thumbs`` makes
    them all ahead of time; a missing one is made on first request."""
    _require_ready()
    assert state.cfg is not None
    docs = _served_documents(state.cfg.corpus.manifest)
    if doc_id not in docs or page < 1 or page > docs[doc_id].n_pages:
        raise HTTPException(status_code=404, detail="unknown document/page")
    path = thumb_path(doc_id, page)
    if not path.exists():
        await run_in_threadpool(ensure_thumbnail, docs[doc_id], page, state.cfg.ingest.dpi)
    return FileResponse(
        str(path),
        media_type="image/webp",
        headers={"cache-control": "public, max-age=604800, immutable"},
    )


@router.get("/documents")
async def documents() -> list[dict[str, Any]]:
    """The filings the served index covers, from the served configuration's manifest."""
    _require_ready()
    assert state.cfg is not None
    return [d.model_dump() for d in _served_documents(state.cfg.corpus.manifest).values()]


@router.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    state.start_loading()
    p = Path(FRONTEND)
    if not p.exists():
        p = REPO_ROOT / "frontend" / "index.html"
    return HTMLResponse(p.read_text(encoding="utf-8"))

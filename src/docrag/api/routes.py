"""API routes."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from docrag.api.main import FRONTEND, state
from docrag.config import REPO_ROOT, get_settings
from docrag.eval.metrics import percentile
from docrag.generate.citations import verify_citations
from docrag.ingest.acquire import load_documents
from docrag.ingest.render import page_image_path, render_document
from docrag.schemas import RetrievedItem
from docrag.utils.logging import request_id_var

router = APIRouter()


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    stream: bool = False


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


class QueryResponse(BaseModel):
    request_id: str
    question: str
    answer: str
    is_refusal: bool
    citations: list[str]
    ungrounded_citations: list[str]
    cited_elements: list[ElementOut]
    context: list[ContextOut]
    latency_ms: float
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


def _run_query(question: str) -> QueryResponse:
    assert state.cfg is not None
    t0 = time.perf_counter()
    ro = state.retriever.retrieve(question)
    answer, used = state.answerer.answer(question, ro.items)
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
        cost_usd=round(ro.cost_usd + answer.usage.cost_usd, 6),
        run_hash=state.cfg.run_hash(),
        queries=ro.queries,
    )


@router.post("/query")
async def query(req: QueryRequest) -> Any:
    _require_ready()
    if not req.stream:
        return await run_in_threadpool(_run_query, req.question)

    async def events() -> AsyncIterator[dict[str, Any]]:
        yield {"event": "status", "data": json.dumps({"stage": "retrieving"})}
        ro = await run_in_threadpool(state.retriever.retrieve, req.question)
        yield {
            "event": "retrieved",
            "data": json.dumps(
                {"queries": ro.queries, "context": [c.model_dump() for c in _context_out(ro.items)]}
            ),
        }
        yield {"event": "status", "data": json.dumps({"stage": "generating"})}
        t0 = time.perf_counter()
        answer, used = await run_in_threadpool(state.answerer.answer, req.question, ro.items)
        rep = verify_citations(answer, used)
        # Deliver the answer progressively so the UI can render as it arrives.
        words = answer.answer.split(" ")
        for i in range(0, len(words), 4):
            yield {
                "event": "answer_delta",
                "data": json.dumps({"text": " ".join(words[i : i + 4]) + " "}),
            }
            await asyncio.sleep(0.01)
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
                    "cost_usd": round(ro.cost_usd + answer.usage.cost_usd, 6),
                    "run_hash": state.cfg.run_hash() if state.cfg else "",
                }
            ),
        }
        yield {"event": "done", "data": "{}"}

    # "\n" line endings (D68): sse-starlette defaults to "\r\n", and the demo page's reader
    # ends an event at a blank line "\n\n"; with "\r\n" it never parsed one.
    return EventSourceResponse(events(), sep="\n")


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
    }


@router.get("/config")
async def config() -> dict[str, Any]:
    _require_ready()
    assert state.cfg is not None
    return {
        "run_hash": state.cfg.run_hash(),
        "index_signature": state.cfg.index_signature(),
        "config": state.cfg.model_dump(mode="json"),
    }


@router.get("/metrics")
async def metrics() -> dict[str, Any]:
    from docrag.utils.cache import get_cache
    from docrag.utils.cost import get_tracker

    lat = list(state.latencies)
    tr = get_tracker()
    out: dict[str, Any] = {
        "requests": state.n_requests,
        "errors": state.n_errors,
        "latency_p50_ms": round(percentile(lat, 0.5), 1) if lat else None,
        "latency_p95_ms": round(percentile(lat, 0.95), 1) if lat else None,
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
        settings = get_settings()
        docs = {d.doc_id: d for d in load_documents(settings.raw_dir / "manifest.json")}
        if doc_id not in docs or page < 1 or page > docs[doc_id].n_pages:
            raise HTTPException(status_code=404, detail="unknown document/page")
        await run_in_threadpool(render_document, docs[doc_id], dpi, page)
    if not path.exists():
        raise HTTPException(status_code=404, detail="page not available")
    return FileResponse(
        str(path), media_type="image/png", headers={"cache-control": "public, max-age=86400"}
    )


@router.get("/documents")
async def documents() -> list[dict[str, Any]]:
    settings = get_settings()
    return [d.model_dump() for d in load_documents(settings.raw_dir / "manifest.json")]


@router.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    p = Path(FRONTEND)
    if not p.exists():
        p = REPO_ROOT / "frontend" / "index.html"
    return HTMLResponse(p.read_text(encoding="utf-8"))

"""FastAPI service for DocRAG.

* ``POST /query``                     - answer a question (JSON, or SSE stream with ``stream=true``)
* ``GET  /retrieve?q=``               - search preview while typing: candidate pages, no model call
* ``POST /prepare``                   - run a question's search ahead of its answer, no model call
* ``GET  /docs/{doc_id}/thumb/{n}.webp`` - small page thumbnail (the preview's page cards)
* ``GET  /health``                    - liveness: status, model + vector store, always 200
* ``GET  /ready``                     - readiness: 200 once the pipeline is loaded, else 503
* ``GET  /docs/{doc_id}/page/{n}.png`` - rendered page image (used by the demo to draw citations)
* ``GET  /config``                    - resolved pipeline config + run hash
* ``GET  /metrics``                   - latency percentiles, counts, spend, cache stats
* ``GET  /elements/{element_id}``     - element metadata (page, bbox, type)
* ``GET  /``                          - the single-page demo; its files are under ``/assets``

Structured JSON logging with request ids; graceful shutdown closes the vector store. With
``DOCRAG_WARM_UP=1`` the service runs one retrieval and loads the answer model's API client before
it reports ready, so the first request loads neither the embedder and reranker nor the client
(PROGRESS.md D78, D84).
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from docrag.config import (
    ABLATIONS_DIR,
    DEFAULT_BASE_CONFIG,
    REPO_ROOT,
    SERVE_CONFIG,
    PipelineConfig,
    get_settings,
    load_config,
)
from docrag.utils.logging import configure_logging, get_logger, new_request_id, request_id_var

if TYPE_CHECKING:
    from docrag.api.search import ServedSearch

log = get_logger("docrag.api")

# what the warm-up retrieves: any question over the corpus loads the same models
WARM_UP_QUERY = "What was total revenue in the fiscal year?"


def warm_up_wanted() -> bool:
    return os.environ.get("DOCRAG_WARM_UP", "").lower() in ("1", "true", "yes")


def serving_overrides() -> tuple[str, list[str | Path]]:
    """What the API serves on top of ``configs/base.yaml`` (D70), and a name for the log.

    ``DOCRAG_ARM`` names an ablation arm (``base`` for base.yaml itself), as ``docrag serve
    --arm`` sets it; otherwise ``DOCRAG_CONFIG`` names an overlay file (relative to the repo);
    otherwise ``configs/serve.yaml``, the serving default (the top_k_12 arm)."""
    arm = os.environ.get("DOCRAG_ARM") or None
    if arm:
        return arm, ([] if arm == "base" else [ABLATIONS_DIR / f"{arm}.yaml"])
    overlay = os.environ.get("DOCRAG_CONFIG") or None
    if overlay:
        path = Path(overlay)
        return path.stem, [path if path.is_absolute() else REPO_ROOT / path]
    return "serve", [SERVE_CONFIG]


class AppState:
    """Lazily-built pipeline objects shared by all requests."""

    def __init__(self) -> None:
        self.cfg: PipelineConfig | None = None
        self.retriever: Any = None
        self.answerer: Any = None
        self.stub = False
        self.ready = False
        self.error: str | None = None
        self.warm_up_s: float | None = None  # how long the warm-up retrieval took, if run
        self.client_warm_up: dict[str, Any] | None = None  # the API client's, if run (D84)
        self.latencies: deque[float] = deque(maxlen=1000)
        self.n_requests = 0
        self.n_errors = 0
        # the search preview (GET /retrieve) is counted apart: it is not an answer
        self.preview_latencies: deque[float] = deque(maxlen=1000)
        self.n_previews = 0
        self.started_at = time.time()
        self._lock = threading.Lock()
        self._search: ServedSearch | None = None
        self._search_lock = threading.Lock()

    @property
    def search(self) -> ServedSearch:
        """The retriever as previews, preparation and answers share it (D80)."""
        from docrag.api.search import ServedSearch

        with self._search_lock:
            if self._search is None or self._search.retriever is not self.retriever:
                self._search = ServedSearch(self.retriever)
            return self._search

    def close(self) -> None:
        with self._search_lock:
            if self._search is not None:
                self._search.close()

    def start_loading(self) -> None:
        """Load in the background unless it is done or under way. Opening the demo page does this
        (D81): the page only watches ``/health`` until the service is ready, so with
        ``DOCRAG_EAGER_LOAD=false``, or after a failed start, nothing else would begin a load."""
        if not self.ready and not self._lock.locked():
            threading.Thread(target=self.load, name="pipeline-loader", daemon=True).start()

    def load(self) -> None:
        with self._lock:
            if self.ready:
                return
            self.error = None  # of an earlier try
            try:
                served, overrides = serving_overrides()
                self.cfg = load_config(DEFAULT_BASE_CONFIG, overrides)
                self.stub = os.environ.get("DOCRAG_STUB", "").lower() in ("1", "true", "yes")
                from docrag.generate.answerer import Answerer
                from docrag.retrieve.router import build_retriever

                self.retriever = build_retriever(self.cfg, stub=self.stub)
                self.answerer = Answerer(self.cfg, self.retriever, stub=self.stub)
                if warm_up_wanted():
                    self.warm_up_s = self.warm_up()
                    self.client_warm_up = self.warm_up_client()
                self.ready = True
                self.error = None
                log.info(
                    "pipeline ready: config=%s hash=%s stub=%s",
                    served,
                    self.cfg.run_hash(),
                    self.stub,
                )
            except FileNotFoundError as e:
                # Most often the index of the served config is not built (D70)
                self.error = (
                    f"a file the pipeline needs is missing: {e.filename or e}. Build the index "
                    "with `docrag ingest` and `docrag index` (`docrag sample` builds the "
                    "offline sample)"
                )
                log.exception("pipeline failed to load")
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                log.exception("pipeline failed to load")

    def warm_up(self) -> float | None:
        """Retrieve once without answering, so the embedder and reranker are loaded before
        the first request. It never calls a paid model: a configured query transform would,
        so then it is skipped. Returns the seconds it took, or None when skipped."""
        assert self.cfg is not None and self.retriever is not None
        if self.cfg.retrieval.query_transform != "none":
            log.info("warm-up skipped: the query transform would call a model")
            return None
        t0 = time.perf_counter()
        self.retriever.retrieve(WARM_UP_QUERY)
        took = round(time.perf_counter() - t0, 1)
        log.info("warm-up retrieval took %.1f s (no model call)", took)
        return took

    def warm_up_client(self) -> dict[str, Any] | None:
        """Load the answer model's API client and open its connection with the endpoint's free
        model list, which generates nothing (D84). It comes after the retrieval, so the connection
        is as new as it can be. A failure, a missing key included, is logged and never stops the
        server: the first answer then loads the client itself and reports what is wrong, as it does
        without a warm-up. None when there is no client to load (the offline sample)."""
        from docrag.generate.llm import LLMError

        try:
            warm = self.answerer.llm.warm_up()
        except Exception as e:
            # our own errors say what is missing; an SDK's text is left out of the log
            why = str(e) if isinstance(e, LLMError) else type(e).__name__
            log.warning("the answer model's client is not warmed up: %s", why)
            return {"load_s": None, "request_s": None, "error": why}
        if warm is None:
            return None
        log.info(
            "warm-up of the answer model's client: loaded in %.2f s, model list in %.2f s "
            "(nothing generated)",
            warm.load_s,
            warm.request_s,
        )
        return {
            "load_s": round(warm.load_s, 2),
            "request_s": round(warm.request_s, 2),
            "error": None,
        }

    def record(self, latency_ms: float, error: bool = False) -> None:
        with self._lock:
            self.latencies.append(latency_ms)
            self.n_requests += 1
            self.n_errors += int(error)

    def record_preview(self, latency_ms: float) -> None:
        with self._lock:
            self.preview_latencies.append(latency_ms)
            self.n_previews += 1


state = AppState()


class RequestIdMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: Any) -> Any:
        rid = request.headers.get("x-request-id") or new_request_id()
        token = request_id_var.set(rid)
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error %s %s", request.method, request.url.path)
            response = JSONResponse({"error": "internal error", "request_id": rid}, status_code=500)
        finally:
            request_id_var.reset(token)
        response.headers["x-request-id"] = rid
        log.info(
            "%s %s -> %s (%.0f ms)",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - t0) * 1000,
        )
        return response


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
    settings = get_settings()
    configure_logging(settings.docrag_log_level, settings.docrag_log_json)
    eager = os.environ.get("DOCRAG_EAGER_LOAD", "true").lower() in ("1", "true", "yes")
    if eager:
        threading.Thread(target=state.load, name="pipeline-loader", daemon=True).start()
    yield
    from docrag.index.store import reset_qdrant

    state.close()  # before the store: a preparation may be reading it
    reset_qdrant()
    log.info("shutdown complete")


FRONTEND = REPO_ROOT / "frontend" / "index.html"


class Assets(StaticFiles):
    """The demo page's stylesheet, script and fonts. The fonts keep for a year; the browser asks
    whether the others changed, so a new release never runs with an old script."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        font = str(args[0]).endswith(".woff2")
        response.headers["cache-control"] = "public, max-age=31536000" if font else "no-cache"
        return response


app = FastAPI(title="DocRAG", version="0.1.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)

from docrag.api.routes import router  # noqa: E402

app.include_router(router)
app.mount("/assets", Assets(directory=FRONTEND.parent / "assets"), name="assets")

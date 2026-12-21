"""FastAPI service for DocRAG.

* ``POST /query``                     - answer a question (JSON, or SSE stream with ``stream=true``)
* ``GET  /retrieve?q=``               - search preview while typing: candidate pages, no model call
* ``GET  /docs/{doc_id}/thumb/{n}.webp`` - small page thumbnail (the preview's page cards)
* ``GET  /health``                    - liveness: status, model + vector store, always 200
* ``GET  /ready``                     - readiness: 200 once the pipeline is loaded, else 503
* ``GET  /docs/{doc_id}/page/{n}.png`` - rendered page image (used by the demo to draw citations)
* ``GET  /config``                    - resolved pipeline config + run hash
* ``GET  /metrics``                   - latency percentiles, counts, spend, cache stats
* ``GET  /elements/{element_id}``     - element metadata (page, bbox, type)
* ``GET  /``                          - the single-page demo

Structured JSON logging with request ids; graceful shutdown closes the vector store.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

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

log = get_logger("docrag.api")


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
        self.latencies: deque[float] = deque(maxlen=1000)
        self.n_requests = 0
        self.n_errors = 0
        # the search preview (GET /retrieve) is counted apart: it is not an answer
        self.preview_latencies: deque[float] = deque(maxlen=1000)
        self.n_previews = 0
        self.started_at = time.time()
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self.ready:
                return
            try:
                served, overrides = serving_overrides()
                self.cfg = load_config(DEFAULT_BASE_CONFIG, overrides)
                self.stub = os.environ.get("DOCRAG_STUB", "").lower() in ("1", "true", "yes")
                from docrag.generate.answerer import Answerer
                from docrag.retrieve.router import build_retriever

                self.retriever = build_retriever(self.cfg, stub=self.stub)
                self.answerer = Answerer(self.cfg, self.retriever, stub=self.stub)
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

    reset_qdrant()
    log.info("shutdown complete")


FRONTEND = REPO_ROOT / "frontend" / "index.html"

app = FastAPI(title="DocRAG", version="0.1.0", lifespan=lifespan)
app.add_middleware(RequestIdMiddleware)

from docrag.api.routes import router  # noqa: E402

app.include_router(router)

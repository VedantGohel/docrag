"""Parallel enrichment (ingest.workers > 1, D45): fake providers, no real calls.

* the parsed documents, the cache entries and the requests sent are the same for any number
  of workers, and each provider's max_concurrency still bounds what is in flight;
* the session's time budget stops enrichment between calls, and the rerun continues without
  repeating a finished call;
* ``ingest.workers`` is part of no signature;
* a ``parallel_map`` interrupted in the calling thread (the runner's deadline stop) drops the
  items not yet started.
"""

from __future__ import annotations

import _thread
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from docrag.config import DEFAULT_BASE_CONFIG, LLMModelConfig, PipelineConfig, load_config
from docrag.generate.llm import LLMClient
from docrag.ingest.pipeline import ingest_corpus, layout_path, parsed_dir
from docrag.schemas import ParsedDocument
from docrag.utils.budget import TimeBudgetStop
from docrag.utils.parallel import parallel_map
from tests.fakes import completion, default_reply
from tests.test_parallel import _fingerprint, _fresh_state
from tests.test_resume import _layout_corpus

pytestmark = pytest.mark.integration

EXTRA_TABLES = 6  # per document, on top of its figure and its table: 8 calls per document


class Endpoint:
    """``openai.OpenAI`` look-alike for many threads: real latency, peak in flight per model,
    and an optional hook after the n-th request (0-based) has been received."""

    def __init__(self, latency: float = 0.0, after: Any = None) -> None:
        self.lock = threading.Lock()
        self.sent: list[str] = []
        self.in_flight: Counter[str] = Counter()
        self.peak: Counter[str] = Counter()
        self._latency = latency
        self._after = after
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        model = kwargs["model"]
        with self.lock:
            n = len(self.sent)
            self.sent.append(_fingerprint(kwargs))
            self.in_flight[model] += 1
            self.peak[model] = max(self.peak[model], self.in_flight[model])
        try:
            if self._latency:
                time.sleep(self._latency)
            if self._after is not None:
                self._after(n)
            return completion(default_reply(kwargs), 300, 60)
        finally:
            with self.lock:
                self.in_flight[model] -= 1


@pytest.fixture
def api_enrichment(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Figure readings and table summaries go through the configured API models (their gates,
    limiters and spend reservations), served by an ``Endpoint``."""
    import docrag.generate.llm as llm
    import docrag.ingest.figures as figures_mod
    import docrag.ingest.tables as tables_mod

    real_get_llm = llm.get_llm

    def get_llm(cfg: LLMModelConfig, prompt_version: str = "v1", stub: bool = False) -> Any:
        return real_get_llm(cfg, prompt_version, stub=False)

    monkeypatch.setattr(figures_mod, "get_llm", get_llm)
    monkeypatch.setattr(tables_mod, "get_llm", get_llm)

    def use(endpoint: Endpoint) -> None:
        monkeypatch.setattr(LLMClient, "_get_openai_client", lambda self: endpoint)

    return use


def _corpus(parsed_doc: ParsedDocument, tmp_path: Path) -> PipelineConfig:
    """Three documents with a cached layout parse: one figure and 1 + EXTRA_TABLES tables
    each, every table distinct (one request each)."""
    cfg = _layout_corpus(parsed_doc, tmp_path)
    for path in layout_path(cfg, "x").parent.glob("*.json"):
        doc = ParsedDocument.model_validate_json(path.read_text("utf-8"))
        table = next(e for e in doc.elements if e.table_markdown)
        for k in range(EXTRA_TABLES):
            extra = table.model_copy(
                update={
                    "element_id": f"{table.element_id}x{k}",
                    "order": len(doc.elements) + k,
                    "table_markdown": f"{table.table_markdown}\n| extra {k} | {k} | {k + 1} |",
                }
            )
            doc.elements.append(extra)
        path.write_text(json.dumps(doc.model_dump(mode="json")), encoding="utf-8")
    # Models of one provider account share one limit: tables (Mistral) 3, figures (Gemini) 2.
    group = {
        cfg.models.llm(cfg.ingest.table_summarizer).concurrency_group: 3,
        cfg.models.llm(cfg.ingest.chart_vlm).concurrency_group: 2,
    }
    limits = {
        f"models.{k}.limits.max_concurrency": group[cfg.models.llm(k).concurrency_group]
        for k in cfg.models.llm_keys()
        if cfg.models.llm(k).concurrency_group in group
    }
    return load_config(
        DEFAULT_BASE_CONFIG,
        inline={"corpus.manifest": cfg.corpus.manifest, "ingest.dpi": cfg.ingest.dpi, **limits},
    )


def _outputs(cfg: PipelineConfig) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(parsed_dir(cfg).glob("*_2024.json"))}


def _cache_keys() -> set[str]:
    from docrag.utils.cache import get_cache

    return {str(k) for k in get_cache()._cache.iterkeys()}


def _clear_parsed(cfg: PipelineConfig) -> None:
    for p in parsed_dir(cfg).glob("*.json"):
        p.unlink()


def test_parallel_enrichment_is_identical_to_sequential(
    parsed_doc: ParsedDocument,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_enrichment: Any,
) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    jobs = 3 * (2 + EXTRA_TABLES)

    seq = Endpoint()
    api_enrichment(seq)
    report = ingest_corpus(cfg, workers=1)
    assert report["workers"] == 1 and report["cache_stats"]["misses"] == jobs
    sequential, seq_keys = _outputs(cfg), _cache_keys()
    assert len(sequential) == 3 and len(seq.sent) == jobs
    assert max(seq.peak.values()) == 1

    # Another machine: nothing to replay, and the same corpus enriched 6 calls at a time.
    _clear_parsed(cfg)
    _fresh_state(monkeypatch, tmp_path / "cache-parallel")
    par = Endpoint(latency=0.02)
    api_enrichment(par)
    report = ingest_corpus(cfg, workers=6)
    assert report["workers"] == 6 and report["cache_stats"]["misses"] == jobs

    assert _outputs(cfg) == sequential  # byte for byte: results assigned in element order
    assert _cache_keys() == seq_keys
    assert sorted(par.sent) == sorted(seq.sent) and len(set(par.sent)) == jobs
    table_model = cfg.models.llm(cfg.ingest.table_summarizer).model
    chart_model = cfg.models.llm(cfg.ingest.chart_vlm).model
    assert 1 < par.peak[table_model] <= 3  # parallel, within the provider's max_concurrency
    assert par.peak[chart_model] <= 2

    # A rerun replays every document from disk: nothing is sent.
    assert ingest_corpus(cfg, workers=6)["n_docs_cached"] == 3
    assert len(par.sent) == jobs


def test_enrichment_stops_at_the_time_budget_and_resumes_without_repeats(
    parsed_doc: ParsedDocument,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_enrichment: Any,
) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    jobs = 3 * (2 + EXTRA_TABLES)

    def budget_ends(n: int) -> None:
        if n == 11:  # during the second document
            os.environ["DOCRAG_DEADLINE_TS"] = "1"

    monkeypatch.setenv("DOCRAG_DEADLINE_TS", str(time.time() + 3600))
    first = Endpoint(latency=0.01, after=budget_ends)
    api_enrichment(first)
    with pytest.raises(TimeBudgetStop, match="enrichment"):
        ingest_corpus(cfg, workers=4)
    # The first document was saved; the stopped one was not (no partial file either).
    assert sorted(p.name for p in parsed_dir(cfg).iterdir()) == ["DOCA_2024.json"]
    assert 12 <= len(first.sent) < jobs  # calls in flight finished; queued ones never started

    monkeypatch.delenv("DOCRAG_DEADLINE_TS")
    again = Endpoint()
    api_enrichment(again)
    report = ingest_corpus(cfg, workers=4)
    assert report["n_docs_cached"] == 1
    # Every call was sent exactly once across the two runs: the finished ones were replayed.
    assert sorted(first.sent + again.sent) == sorted(set(first.sent + again.sent))
    assert len(first.sent) + len(again.sent) == jobs
    done = [ParsedDocument.model_validate_json(b) for b in _outputs(cfg).values()]
    assert len(done) == 3
    for d in done:
        assert all(e.figure is not None for e in d.elements if e.image_path)
        assert all(e.table_summary for e in d.elements if e.table_markdown)


def test_ingest_workers_are_part_of_no_signature() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    more = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.workers": 8})
    assert more.ingest.workers == 8
    for sig in ("run_hash", "layout_signature", "parse_signature", "index_signature"):
        assert getattr(more, sig)() == getattr(base, sig)(), sig


def test_parallel_map_drops_queued_items_when_the_caller_is_interrupted() -> None:
    started: list[int] = []
    lock = threading.Lock()

    def fn(i: int) -> int:
        with lock:
            started.append(i)
        if i == 0:
            _thread.interrupt_main()  # what the runner's SIGINT at the deadline does
        time.sleep(0.05)
        return i

    with pytest.raises(KeyboardInterrupt):
        parallel_map(fn, list(range(40)), workers=2)
    time.sleep(0.2)  # nothing keeps running in the background either
    assert len(started) < 10, started

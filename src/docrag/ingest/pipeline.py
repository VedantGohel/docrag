"""Ingestion orchestration: render -> layout -> enrich (figures via VLM, table summaries).

Two cached stages so the expensive CPU work is never repeated:

* ``data/processed/layout/<layout_signature>/<doc_id>.json`` - raw layout parse (Docling or
  PyMuPDF). Depends only on corpus, parser, dpi and table mode. Hours on CPU, no API calls.
* ``data/processed/parsed/<parse_signature>[-stub]/<doc_id>.json`` - the layout parse plus
  VLM figure readings and table summaries. Minutes of (cached) API calls.

``crops/*.png`` figure crops live under the layout directory. Enrichment is computed once per
parse signature regardless of ``table_repr`` / ``chart_handling``; those arms only change how
the enrichment is *used* at chunking time.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.table import Table

from docrag.config import REPO_ROOT, PipelineConfig, get_settings
from docrag.eval.results_db import insert_ingest_run
from docrag.ingest.acquire import load_documents, rerender_pending
from docrag.ingest.figures import FigureExtractor, crop_area_px, crop_figure, resolve_crop
from docrag.ingest.layout import parse_layout
from docrag.ingest.render import page_image_path, render_document
from docrag.ingest.tables import TableSummarizer
from docrag.ingest.textrepair import repair_parsed
from docrag.schemas import Document, Element, ElementType, FigureData, ParsedDocument
from docrag.utils.budget import TimeBudgetStop, check_deadline
from docrag.utils.cache import get_cache
from docrag.utils.cost import get_tracker
from docrag.utils.logging import get_console, get_logger
from docrag.utils.parallel import parallel_map
from docrag.utils.usage import QuotaStop

log = get_logger(__name__)
console = get_console()


# ---------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------


def layout_dir(cfg: PipelineConfig) -> Path:
    return get_settings().processed_dir / "layout" / cfg.layout_signature()


def layout_path(cfg: PipelineConfig, doc_id: str) -> Path:
    return layout_dir(cfg) / f"{doc_id}.json"


def parsed_dir(cfg: PipelineConfig, stub: bool = False) -> Path:
    suffix = "-stub" if stub else ""
    return get_settings().processed_dir / "parsed" / f"{cfg.parse_signature()}{suffix}"


def parsed_path(cfg: PipelineConfig, doc_id: str, stub: bool = False) -> Path:
    return parsed_dir(cfg, stub) / f"{doc_id}.json"


def _save(path: Path, parsed: ParsedDocument) -> Path:
    """Written to a temporary file and moved into place: a step stopped mid-write (time
    budget) never leaves a truncated file that would count as parsed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.partial")
    tmp.write_text(json.dumps(parsed.model_dump(mode="json")), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _load(path: Path) -> ParsedDocument:
    return ParsedDocument.model_validate_json(path.read_text(encoding="utf-8"))


def load_parsed(cfg: PipelineConfig, doc_id: str, stub: bool = False) -> ParsedDocument:
    return _load(parsed_path(cfg, doc_id, stub))


def corpus_documents(cfg: PipelineConfig) -> list[Document]:
    manifest = Path(cfg.corpus.manifest)
    manifest = manifest if manifest.is_absolute() else REPO_ROOT / manifest
    return load_documents(manifest, cfg.corpus.limit)


def load_parsed_corpus(cfg: PipelineConfig, stub: bool = False) -> list[ParsedDocument]:
    """Enriched parsed documents for the config. Falls back to the stub-enriched directory
    when ``stub`` is set (tests / offline runs)."""
    docs = corpus_documents(cfg)
    out, missing = [], []
    for d in docs:
        p = parsed_path(cfg, d.doc_id, stub)
        if p.exists():
            out.append(_load(p))
        else:
            missing.append(d.doc_id)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} documents not parsed for parse signature {cfg.parse_signature()}"
            f"{'-stub' if stub else ''} (e.g. {missing[:3]}). Run: docrag ingest"
            f"{' --stub' if stub else ''}"
        )
    return out


def load_layout_corpus(cfg: PipelineConfig) -> list[ParsedDocument]:
    docs = corpus_documents(cfg)
    return [_load(layout_path(cfg, d.doc_id)) for d in docs if layout_path(cfg, d.doc_id).exists()]


def _rel(path: Path) -> str:
    return (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else path.as_posix()
    )


# ---------------------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------------------


def layout_document(
    doc: Document, cfg: PipelineConfig, force: bool = False
) -> tuple[ParsedDocument, dict[str, Any]]:
    """Stage 1: render pages + layout parse + figure crops (no API calls). Cached."""
    path = layout_path(cfg, doc.doc_id)
    if path.exists() and not force:
        return _load(path), {"layout_cached": True}
    t0 = time.time()
    render_document(doc, cfg.ingest.dpi, cfg.corpus.max_pages_per_doc)
    t_render = time.time() - t0
    parsed = parse_layout(doc, cfg)
    t_parse = time.time() - t0 - t_render
    crops = layout_dir(cfg) / "crops"
    n_crops = 0
    for el in parsed.elements:
        if el.type == ElementType.FIGURE:
            page_img = page_image_path(doc.doc_id, el.page, cfg.ingest.dpi)
            if page_img.exists():
                cpath, _, _ = crop_figure(page_img, el, crops, cfg.vision.image_max_side)
                el.image_path = _rel(cpath)
                n_crops += 1
    _save(path, parsed)
    return parsed, {
        "layout_cached": False,
        "render_s": round(t_render, 1),
        "parse_s": round(t_parse, 1),
        "crops": n_crops,
    }


def enrich(
    parsed: ParsedDocument,
    cfg: PipelineConfig,
    figures: FigureExtractor | None,
    tables: TableSummarizer | None,
    workers: int = 1,
) -> dict[str, Any]:
    """Stage 2: VLM figure readings + table summaries, in place. Every call is cached.

    The calls of one document run on up to ``workers`` threads (each provider's
    ``limits.max_concurrency`` bounds what is in flight); results are assigned in element
    order, so the parsed document is the same for any ``workers``. Each call checks the
    session's time budget before it starts.
    """
    stats: dict[str, Any] = {
        "figures": 0,
        "figures_skipped_small": 0,
        "figures_cached": 0,
        "tables_summarized": 0,
        "tables_cached": 0,
        "cost_usd": 0.0,
    }
    jobs: list[tuple[Element, bytes | None]] = []  # (element, figure crop or None for a table)
    for el in parsed.elements:
        if el.type == ElementType.FIGURE and figures is not None:
            crop = resolve_crop(el)
            if crop is None:
                continue
            png = crop.read_bytes()
            if crop_area_px(crop) < cfg.ingest.min_figure_area_px:
                stats["figures_skipped_small"] += 1
                continue
            jobs.append((el, png))
        elif el.type == ElementType.TABLE and tables is not None and tables.wants(el):
            jobs.append((el, None))

    def one(job: tuple[Element, bytes | None]) -> tuple[FigureData | str, float, bool]:
        el, png = job
        check_deadline("enrichment")
        if png is not None:
            assert figures is not None
            return figures.extract(png, el.caption_text)
        assert tables is not None
        return tables.summarize(el)

    for (el, crop_png), (out, cost, cached) in zip(
        jobs, parallel_map(one, jobs, workers), strict=True
    ):
        if crop_png is not None:
            assert isinstance(out, FigureData)
            el.figure = out
            stats["figures"] += 1
            stats["figures_cached"] += int(cached)
        else:
            assert isinstance(out, str)
            el.table_summary = out
            stats["tables_summarized"] += 1
            stats["tables_cached"] += int(cached)
        stats["cost_usd"] += cost
    return stats


def ingest_document(
    doc: Document,
    cfg: PipelineConfig,
    figures: FigureExtractor | None,
    tables: TableSummarizer | None,
    stub: bool = False,
    force: bool = False,
    workers: int = 1,
) -> tuple[ParsedDocument, dict[str, Any]]:
    path = parsed_path(cfg, doc.doc_id, stub)
    if path.exists() and not force:
        return _load(path), {"cached_doc": True, "cost_usd": 0.0}
    t0 = time.time()
    parsed, stats = layout_document(doc, cfg, force=force)
    stats["cached_doc"] = False
    stats["cost_usd"] = 0.0
    if cfg.ingest.repair_mojibake:
        # On the in-memory copy only: the layout cache on disk is never rewritten.
        stats["elements_text_repaired"] = repair_parsed(parsed)
    if cfg.ingest.parser != "pymupdf_text":
        stats.update(enrich(parsed, cfg, figures, tables, workers))
    parsed.parse_signature = cfg.parse_signature()
    _save(path, parsed)
    stats["total_s"] = round(time.time() - t0, 1)
    return parsed, stats


def ingest_corpus(
    cfg: PipelineConfig, stub: bool = False, force: bool = False, workers: int | None = None
) -> dict[str, Any]:
    docs = corpus_documents(cfg)
    pending = rerender_pending([d.doc_id for d in docs])
    if pending:
        # Parsing now would cache a layout of the old, mis-encoded PDFs under the new signature.
        raise RuntimeError(
            f"{len(pending)} filings are not re-rendered yet (first: {pending[0]}); finish "
            "`docrag acquire --rerender --redownload` (make.ps1 reparse) before ingesting"
        )
    settings = get_settings()
    cache = get_cache()
    cache.reset_stats()
    tracker = get_tracker()
    spent_before = tracker.total_usd
    started = datetime.now(UTC).isoformat()
    t0 = time.time()
    enriching = cfg.ingest.parser == "docling"
    figures = FigureExtractor(cfg, stub=stub) if enriching else None
    tables = TableSummarizer(cfg, stub=stub) if enriching else None
    n_workers = workers or cfg.ingest.workers
    counts: dict[str, int] = {}
    n_pages = 0
    n_cached_docs = 0
    per_doc: list[dict[str, Any]] = []
    log.info(
        "ingest: %d docs, parser=%s, layout=%s, parse=%s%s, workers=%d",
        len(docs),
        cfg.ingest.parser,
        cfg.layout_signature(),
        cfg.parse_signature(),
        "-stub" if stub else "",
        n_workers,
    )
    for i, doc in enumerate(docs, start=1):
        try:
            parsed, stats = ingest_document(
                doc, cfg, figures, tables, stub=stub, force=force, workers=n_workers
            )
        except (QuotaStop, TimeBudgetStop):
            # Documents are saved one by one and every finished call is in the content cache:
            # the rerun skips complete documents and replays this one's finished calls.
            log.warning(
                "enrichment stopped at %s (%d/%d documents complete); rerun to continue",
                doc.doc_id,
                i - 1,
                len(docs),
            )
            raise
        n_cached_docs += int(stats.get("cached_doc", False))
        n_pages += len(parsed.pages)
        for k, v in parsed.counts_by_type().items():
            counts[k] = counts.get(k, 0) + v
        per_doc.append(
            {"doc_id": doc.doc_id, "pages": len(parsed.pages), **parsed.counts_by_type(), **stats}
        )
        log.info(
            "[%d/%d] %s: %d pages, %s (%s) elapsed=%.0fs",
            i,
            len(docs),
            doc.doc_id,
            len(parsed.pages),
            parsed.counts_by_type(),
            stats,
            time.time() - t0,
        )
    wall = time.time() - t0
    report = {
        "parse_signature": cfg.parse_signature() + ("-stub" if stub else ""),
        "layout_signature": cfg.layout_signature(),
        "parser": cfg.ingest.parser,
        "started_at": started,
        "n_docs": len(docs),
        "n_docs_cached": n_cached_docs,
        "n_pages": n_pages,
        "elements_by_type": counts,
        "cache_stats": cache.stats.as_dict(),
        "cache_hit_rate": cache.stats.hit_rate,
        "wall_seconds": round(wall, 1),
        "cost_usd": round(tracker.total_usd - spent_before, 4),
        "stub": stub,
        "workers": n_workers,
        "per_doc": per_doc,
        "data_dir": str(settings.processed_dir),
    }
    parsed_dir(cfg, stub).mkdir(parents=True, exist_ok=True)
    (parsed_dir(cfg, stub) / "ingest_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    insert_ingest_run(report)
    _print_report(report)
    return report


def _print_report(report: dict[str, Any]) -> None:
    t = Table(title=f"Ingest report ({report['parser']}, sig={report['parse_signature']})")
    t.add_column("metric")
    t.add_column("value")
    t.add_row("documents", f"{report['n_docs']} ({report['n_docs_cached']} already parsed)")
    t.add_row("pages", str(report["n_pages"]))
    for k, v in sorted(report["elements_by_type"].items()):
        t.add_row(f"elements: {k}", str(v))
    cs = report["cache_stats"]
    t.add_row(
        "API cache hit rate",
        f"{report['cache_hit_rate']:.1%} ({cs['hits']}/{cs['hits'] + cs['misses']})",
    )
    t.add_row("cost (USD)", f"{report['cost_usd']:.4f}")
    t.add_row("wall-clock (s)", str(report["wall_seconds"]))
    console.print(t)

"""Ingestion orchestration: render -> layout -> enrich (figures via VLM, table summaries).

Output lives under ``data/processed/parsed/<parse_signature>/``:

* ``<doc_id>.json``   - the :class:`ParsedDocument`
* ``crops/*.png``     - figure crops used for VLM reading, review, and the demo
* ``ingest_report.json`` - element counts by type, cache hit rate, cost, wall-clock

Enrichment is computed once per parse signature regardless of ``table_repr`` /
``chart_handling``; those arms only change how the enrichment is *used* at chunking time.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from docrag.config import REPO_ROOT, PipelineConfig, get_settings
from docrag.eval.results_db import insert_ingest_run
from docrag.ingest.acquire import load_documents
from docrag.ingest.figures import FigureExtractor, crop_figure
from docrag.ingest.layout import parse_layout
from docrag.ingest.render import page_image_path, render_document
from docrag.ingest.tables import TableSummarizer
from docrag.schemas import Document, ElementType, ParsedDocument
from docrag.utils.cache import get_cache
from docrag.utils.cost import get_tracker
from docrag.utils.logging import get_logger

log = get_logger(__name__)
console = Console()


def parsed_dir(cfg: PipelineConfig) -> Path:
    return get_settings().processed_dir / "parsed" / cfg.parse_signature()


def parsed_path(cfg: PipelineConfig, doc_id: str) -> Path:
    return parsed_dir(cfg) / f"{doc_id}.json"


def save_parsed(cfg: PipelineConfig, parsed: ParsedDocument) -> Path:
    path = parsed_path(cfg, parsed.doc.doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(parsed.model_dump(mode="json")), encoding="utf-8")
    return path


def load_parsed(cfg: PipelineConfig, doc_id: str) -> ParsedDocument:
    return ParsedDocument.model_validate_json(parsed_path(cfg, doc_id).read_text(encoding="utf-8"))


def corpus_documents(cfg: PipelineConfig) -> list[Document]:
    manifest = Path(cfg.corpus.manifest)
    manifest = manifest if manifest.is_absolute() else REPO_ROOT / manifest
    return load_documents(manifest, cfg.corpus.limit)


def load_parsed_corpus(cfg: PipelineConfig) -> list[ParsedDocument]:
    docs = corpus_documents(cfg)
    out = []
    missing = []
    for d in docs:
        p = parsed_path(cfg, d.doc_id)
        if p.exists():
            out.append(load_parsed(cfg, d.doc_id))
        else:
            missing.append(d.doc_id)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} documents not parsed for parse signature {cfg.parse_signature()} "
            f"(e.g. {missing[:3]}). Run: docrag ingest"
        )
    return out


def _rel(path: Path) -> str:
    return (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else path.as_posix()
    )


def enrich(
    parsed: ParsedDocument,
    cfg: PipelineConfig,
    figures: FigureExtractor | None,
    tables: TableSummarizer | None,
) -> dict[str, Any]:
    """Attach VLM figure readings and table summaries in place. Returns counters."""
    out_dir = parsed_dir(cfg) / "crops"
    stats = {
        "figures": 0,
        "figures_skipped_small": 0,
        "figures_cached": 0,
        "tables_summarized": 0,
        "tables_cached": 0,
        "cost_usd": 0.0,
    }
    for el in parsed.elements:
        if el.type == ElementType.FIGURE:
            page_img = page_image_path(parsed.doc.doc_id, el.page, cfg.ingest.dpi)
            if not page_img.exists():
                continue
            path, png, area = crop_figure(page_img, el, out_dir, cfg.vision.image_max_side)
            el.image_path = _rel(path)
            if area < cfg.ingest.min_figure_area_px:
                stats["figures_skipped_small"] += 1
                continue
            if figures is not None:
                fig, cost, cached = figures.extract(png, el.caption_text)
                el.figure = fig
                stats["figures"] += 1
                stats["figures_cached"] += int(cached)
                stats["cost_usd"] += cost
        elif el.type == ElementType.TABLE and tables is not None and tables.wants(el):
            summary, cost, cached = tables.summarize(el)
            el.table_summary = summary
            stats["tables_summarized"] += 1
            stats["tables_cached"] += int(cached)
            stats["cost_usd"] += cost
    return stats


def ingest_document(
    doc: Document,
    cfg: PipelineConfig,
    figures: FigureExtractor | None,
    tables: TableSummarizer | None,
    force: bool = False,
) -> tuple[ParsedDocument, dict[str, Any]]:
    path = parsed_path(cfg, doc.doc_id)
    if path.exists() and not force:
        parsed = load_parsed(cfg, doc.doc_id)
        return parsed, {"cached_doc": True, "cost_usd": 0.0}
    t0 = time.time()
    render_document(doc, cfg.ingest.dpi, cfg.corpus.max_pages_per_doc)
    t_render = time.time() - t0
    parsed = parse_layout(doc, cfg)
    t_parse = time.time() - t0 - t_render
    stats: dict[str, Any] = {"cached_doc": False, "cost_usd": 0.0}
    if cfg.ingest.parser != "pymupdf_text":
        stats.update(enrich(parsed, cfg, figures, tables))
    save_parsed(cfg, parsed)
    stats.update(
        render_s=round(t_render, 1), parse_s=round(t_parse, 1), total_s=round(time.time() - t0, 1)
    )
    return parsed, stats


def ingest_corpus(cfg: PipelineConfig, stub: bool = False, force: bool = False) -> dict[str, Any]:
    docs = corpus_documents(cfg)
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
    counts: dict[str, int] = {}
    n_pages = 0
    n_cached_docs = 0
    per_doc: list[dict[str, Any]] = []
    log.info(
        "ingest: %d docs, parser=%s, parse_signature=%s -> %s",
        len(docs),
        cfg.ingest.parser,
        cfg.parse_signature(),
        parsed_dir(cfg),
    )
    for i, doc in enumerate(docs, start=1):
        parsed, stats = ingest_document(doc, cfg, figures, tables, force=force)
        n_cached_docs += int(stats.get("cached_doc", False))
        n_pages += len(parsed.pages)
        for k, v in parsed.counts_by_type().items():
            counts[k] = counts.get(k, 0) + v
        per_doc.append(
            {"doc_id": doc.doc_id, "pages": len(parsed.pages), **parsed.counts_by_type(), **stats}
        )
        log.info(
            "[%d/%d] %s: %d pages, %s (%s)",
            i,
            len(docs),
            doc.doc_id,
            len(parsed.pages),
            parsed.counts_by_type(),
            stats,
        )
    wall = time.time() - t0
    report = {
        "parse_signature": cfg.parse_signature(),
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
        "per_doc": per_doc,
        "data_dir": str(settings.processed_dir),
    }
    parsed_dir(cfg).mkdir(parents=True, exist_ok=True)
    (parsed_dir(cfg) / "ingest_report.json").write_text(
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
    t.add_row(
        "API cache hit rate",
        f"{report['cache_hit_rate']:.1%} ({report['cache_stats']['hits']}/{report['cache_stats']['hits'] + report['cache_stats']['misses']})",
    )
    t.add_row("cost (USD)", f"{report['cost_usd']:.4f}")
    t.add_row("wall-clock (s)", str(report["wall_seconds"]))
    console.print(t)

"""Corpus statistics from the cached layout parse (``docrag corpus-stats``).

Reads ``data/processed/layout/<layout_signature>/<doc_id>.json`` (never writes there) and
reports, per filing and in total, with sector and fiscal-year breakdowns:

* pages and elements by type,
* tables with at least ``ingest.min_table_rows_for_summary`` rows, and the subset the
  enrichment stage will summarise (same predicate as the pipeline: also >= 2 columns),
* figures whose crop is at least ``ingest.min_figure_area_px`` (the ones a VLM will read),
* tokens of running text and of table Markdown (``chunking.tokenizer``).

It also derives the enrichment workload: one call per qualifying figure and table, and how
many of those are distinct after the content cache has removed identical inputs.

Output: ``results/tables/corpus_stats.csv`` and ``.md``. The output is deterministic (no
timestamps), so regenerating it on unchanged data leaves the files byte-identical.
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docrag.config import PipelineConfig, get_settings
from docrag.index.chunking import Tokenizer
from docrag.ingest.figures import crop_area_px, resolve_crop
from docrag.ingest.pipeline import _load, corpus_documents, layout_path
from docrag.ingest.tables import summary_input, wants_summary
from docrag.ingest.textrepair import repair_parsed
from docrag.schemas import ElementType, ParsedDocument
from docrag.utils.logging import get_logger

log = get_logger(__name__)

ELEMENT_TYPES = [t.value for t in ElementType]
COUNT_FIELDS = [
    "pages",
    "elements",
    *ELEMENT_TYPES,
    "tables_min_rows",
    "tables_to_summarize",
    "figures_above_min_area",
    "figures_below_min_area",
    "figures_without_crop",
    "text_tokens",
    "table_tokens",
]
CSV_HEADERS = ["scope", "key", "sector", "fiscal_year", "filings", *COUNT_FIELDS]
# Element types whose text is running text (everything except tables and figures).
TEXT_LIKE = {t.value for t in ElementType} - {ElementType.TABLE.value, ElementType.FIGURE.value}


@dataclass
class CorpusStats:
    layout_signature: str
    tokenizer: str
    min_table_rows: int
    min_figure_area_px: int
    filings: list[dict[str, Any]] = field(default_factory=list)
    by_sector: list[dict[str, Any]] = field(default_factory=list)
    by_fiscal_year: list[dict[str, Any]] = field(default_factory=list)
    total: dict[str, Any] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)  # filings in the manifest without a layout
    # Enrichment workload over the parsed filings
    figure_readings: int = 0
    table_summaries: int = 0
    unique_figure_readings: int = 0
    unique_table_summaries: int = 0
    table_summary_input_tokens: int = 0  # tokens of the tables as sent (truncated), all calls
    elements_text_repaired: int = 0  # elements whose text had mojibake undone before counting

    @property
    def enrichment_calls(self) -> int:
        return self.figure_readings + self.table_summaries

    @property
    def unique_enrichment_calls(self) -> int:
        return self.unique_figure_readings + self.unique_table_summaries


def filing_stats(
    parsed: ParsedDocument,
    cfg: PipelineConfig,
    tok: Tokenizer,
    figure_keys: set[tuple[str, str]],
    table_keys: set[tuple[str, str]],
) -> tuple[dict[str, Any], int]:
    """One filing's row, plus the tokens of its table-summary inputs. The two ``*_keys`` sets
    collect the distinct enrichment inputs seen so far across the corpus."""
    row: dict[str, Any] = {
        "scope": "filing",
        "key": parsed.doc.doc_id,
        "sector": parsed.doc.sector,
        "fiscal_year": parsed.doc.fiscal_year,
        "filings": 1,
        **dict.fromkeys(COUNT_FIELDS, 0),
    }
    row["pages"] = len(parsed.pages)
    row["elements"] = len(parsed.elements)
    summary_tokens = 0
    for el in parsed.elements:
        row[el.type.value] += 1
        if el.type == ElementType.TABLE:
            row["table_tokens"] += tok.count(el.table_markdown or "")
            if (el.n_rows or 0) >= cfg.ingest.min_table_rows_for_summary:
                row["tables_min_rows"] += 1
            if wants_summary(el, cfg.ingest.min_table_rows_for_summary):
                row["tables_to_summarize"] += 1
                section, table = summary_input(el)
                table_keys.add((section, table))
                summary_tokens += tok.count(table)
        elif el.type == ElementType.FIGURE:
            crop = resolve_crop(el)
            if crop is None:
                row["figures_without_crop"] += 1
            elif crop_area_px(crop) >= cfg.ingest.min_figure_area_px:
                row["figures_above_min_area"] += 1
                digest = hashlib.sha256(crop.read_bytes()).hexdigest()
                figure_keys.add((digest, el.caption_text or ""))
            else:
                row["figures_below_min_area"] += 1
        elif el.type.value in TEXT_LIKE:
            row["text_tokens"] += tok.count(el.text)
    return row, summary_tokens


def _aggregate(rows: list[dict[str, Any]], scope: str, key: str, **fixed: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "scope": scope,
        "key": key,
        "sector": fixed.get("sector", ""),
        "fiscal_year": fixed.get("fiscal_year", ""),
        "filings": len(rows),
    }
    for f in COUNT_FIELDS:
        out[f] = sum(r[f] for r in rows)
    return out


def collect_corpus_stats(cfg: PipelineConfig) -> CorpusStats:
    tok = Tokenizer(cfg.chunking.tokenizer)
    stats = CorpusStats(
        layout_signature=cfg.layout_signature(),
        tokenizer=cfg.chunking.tokenizer,
        min_table_rows=cfg.ingest.min_table_rows_for_summary,
        min_figure_area_px=cfg.ingest.min_figure_area_px,
    )
    figure_keys: set[tuple[str, str]] = set()
    table_keys: set[tuple[str, str]] = set()
    for doc in corpus_documents(cfg):
        path = layout_path(cfg, doc.doc_id)
        if not path.exists():
            stats.missing.append(doc.doc_id)
            continue
        parsed = _load(path)
        if cfg.ingest.repair_mojibake:  # count what enrichment and chunking will actually see
            stats.elements_text_repaired += repair_parsed(parsed)
        row, summary_tokens = filing_stats(parsed, cfg, tok, figure_keys, table_keys)
        stats.filings.append(row)
        stats.table_summary_input_tokens += summary_tokens
    rows = stats.filings
    for sector in sorted({r["sector"] for r in rows}):
        stats.by_sector.append(
            _aggregate([r for r in rows if r["sector"] == sector], "sector", sector, sector=sector)
        )
    for year in sorted({r["fiscal_year"] for r in rows}):
        stats.by_fiscal_year.append(
            _aggregate(
                [r for r in rows if r["fiscal_year"] == year],
                "fiscal_year",
                str(year),
                fiscal_year=year,
            )
        )
    stats.total = _aggregate(rows, "total", "all")
    stats.figure_readings = stats.total["figures_above_min_area"]
    stats.table_summaries = stats.total["tables_to_summarize"]
    stats.unique_figure_readings = len(figure_keys)
    stats.unique_table_summaries = len(table_keys)
    if stats.missing:
        log.warning(
            "%d filings have no layout parse yet and are not counted (e.g. %s)",
            len(stats.missing),
            stats.missing[:3],
        )
    return stats


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def cell(v: Any) -> str:
        return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)

    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


BREAKDOWN_FIELDS = [
    "filings",
    "pages",
    "elements",
    "text",
    "heading",
    "list_item",
    "table",
    "figure",
    "tables_to_summarize",
    "figures_above_min_area",
    "text_tokens",
    "table_tokens",
]


def render_markdown(stats: CorpusStats) -> str:
    t = stats.total
    present = [e for e in ELEMENT_TYPES if t.get(e)]
    lines = [
        "# Corpus statistics",
        "",
        "Generated by `docrag corpus-stats` from the cached layout parse "
        f"(layout signature `{stats.layout_signature}`); regenerate after re-parsing. "
        f"Tokens are counted with `{stats.tokenizer}`.",
        "",
    ]
    if stats.elements_text_repaired:
        lines += [
            f"Text repair (`ingest.repair_mojibake`): mojibake was undone in "
            f"{stats.elements_text_repaired:,} elements before counting, as it is before "
            "enrichment and chunking. Element counts are those of the layout parse.",
            "",
        ]
    if stats.missing:
        lines += [
            f"**Incomplete:** {len(stats.missing)} filings in the manifest have no layout parse "
            f"yet and are not counted ({', '.join(stats.missing[:10])}"
            + (", ..." if len(stats.missing) > 10 else "")
            + ").",
            "",
        ]
    lines += [
        "## Totals",
        "",
        _md_table(
            ["measure", "value"],
            [
                ["filings", t["filings"]],
                ["pages", t["pages"]],
                ["elements", t["elements"]],
                *[[f"elements: {e}", t[e]] for e in present],
                [f"tables with >= {stats.min_table_rows} rows", t["tables_min_rows"]],
                [
                    f"tables to summarise (>= {stats.min_table_rows} rows and >= 2 columns)",
                    t["tables_to_summarize"],
                ],
                [
                    f"figures with a crop of >= {stats.min_figure_area_px:,} px",
                    t["figures_above_min_area"],
                ],
                ["figures below that size (not sent to the VLM)", t["figures_below_min_area"]],
                ["figures without a crop", t["figures_without_crop"]],
                [
                    f"text tokens ({stats.tokenizer}, all non-table non-figure elements)",
                    t["text_tokens"],
                ],
                [f"table tokens ({stats.tokenizer}, table Markdown)", t["table_tokens"]],
            ],
        ),
        "## Enrichment workload",
        "",
        "One VLM call per qualifying figure and one LLM call per qualifying table. Calls with "
        "identical inputs (the same crop and caption, or the same table under the same section) "
        "are served from the content cache, so the number of API requests is the distinct count.",
        "",
        _md_table(
            ["stage", "calls", "distinct (API requests)"],
            [
                ["figure readings", stats.figure_readings, stats.unique_figure_readings],
                ["table summaries", stats.table_summaries, stats.unique_table_summaries],
                ["total", stats.enrichment_calls, stats.unique_enrichment_calls],
            ],
        ),
        f"Table-summary input: {stats.table_summary_input_tokens:,} tokens of table Markdown over "
        f"all {stats.table_summaries:,} calls (tables are truncated to the summariser's input cap).",
        "",
    ]
    for title, rows in (("By sector", stats.by_sector), ("By fiscal year", stats.by_fiscal_year)):
        lines += [
            f"## {title}",
            "",
            _md_table(
                [title.split()[-1] if title == "By sector" else "fiscal year", *BREAKDOWN_FIELDS],
                [[r["key"], *[r[f] for f in BREAKDOWN_FIELDS]] for r in rows],
            ),
        ]
    lines += [
        "## Per filing",
        "",
        _md_table(
            ["filing", "sector", "FY", *BREAKDOWN_FIELDS[1:]],
            [
                [
                    r["key"],
                    r["sector"],
                    str(r["fiscal_year"]),
                    *[r[f] for f in BREAKDOWN_FIELDS[1:]],
                ]
                for r in stats.filings
            ],
        ),
        "All columns, including the remaining element types, are in `corpus_stats.csv`.",
        "",
    ]
    return "\n".join(lines)


def write_corpus_stats(stats: CorpusStats, out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or (get_settings().results_dir / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = out_dir / "corpus_stats.csv", out_dir / "corpus_stats.md"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_HEADERS, lineterminator="\n")
        w.writeheader()
        for row in [*stats.filings, *stats.by_sector, *stats.by_fiscal_year, stats.total]:
            w.writerow(row)
    md_path.write_text(render_markdown(stats), encoding="utf-8", newline="\n")
    return [csv_path, md_path]

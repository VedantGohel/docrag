"""`docrag corpus-stats`: counts, thresholds, breakdowns and output files from layout JSONs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from docrag.cli import app
from docrag.ingest.corpus_stats import (
    CSV_HEADERS,
    collect_corpus_stats,
    render_markdown,
    write_corpus_stats,
)
from docrag.ingest.pipeline import layout_path
from docrag.schemas import ParsedDocument
from tests.test_resume import _layout_corpus


def _edit(path: Path, fn) -> None:  # type: ignore[no-untyped-def]
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _corpus(parsed_doc: ParsedDocument, tmp_path: Path):  # type: ignore[no-untyped-def]
    """DOCA: as built. DOCB: healthcare FY2025, its table has 1 row, and the same figure crop
    and caption as DOCA. DOCC: its figure crop is below the size floor."""
    cfg = _layout_corpus(parsed_doc, tmp_path)

    def doc_b(d: dict) -> None:  # type: ignore[type-arg]
        d["doc"].update(sector="healthcare", fiscal_year=2025)
        for el in d["elements"]:
            if el["type"] == "table":
                el["n_rows"] = 1
            if el["type"] == "figure":
                el["image_path"] = str(tmp_path / "crops" / "DOCA_2024.png")
                el["caption_text"] = "Figure 1: Quarterly revenue"

    _edit(layout_path(cfg, "DOCB_2024"), doc_b)
    _edit(
        layout_path(cfg, "DOCA_2024"),
        lambda d: [
            el.update(caption_text="Figure 1: Quarterly revenue")
            for el in d["elements"]
            if el["type"] == "figure"
        ],
    )
    Image.new("RGB", (100, 100), (0, 0, 0)).save(tmp_path / "crops" / "DOCC_2024.png")
    return cfg


def test_counts_thresholds_and_breakdowns(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    stats = collect_corpus_stats(cfg)
    assert [r["key"] for r in stats.filings] == ["DOCA_2024", "DOCB_2024", "DOCC_2024"]
    a, b, c = stats.filings
    assert (a["pages"], a["elements"]) == (2, 8)
    assert (a["heading"], a["text"], a["table"], a["figure"], a["page_footer"]) == (2, 3, 1, 1, 1)
    assert a["tables_min_rows"] == 1 and a["tables_to_summarize"] == 1
    assert b["tables_min_rows"] == 0 and b["tables_to_summarize"] == 0  # 1 row < min 2
    assert a["figures_above_min_area"] == 1 and c["figures_above_min_area"] == 0
    assert c["figures_below_min_area"] == 1 and c["figures_without_crop"] == 0
    assert a["text_tokens"] > 300 and a["table_tokens"] > 20  # the long paragraph, the table

    t = stats.total
    assert (t["filings"], t["pages"], t["elements"]) == (3, 6, 24)
    assert t["elements"] == sum(t[k] for k in ("heading", "text", "table", "figure", "page_footer"))
    assert t["text_tokens"] == sum(r["text_tokens"] for r in stats.filings)
    by_sector = {r["key"]: r for r in stats.by_sector}
    assert by_sector["technology"]["filings"] == 2 and by_sector["healthcare"]["filings"] == 1
    assert by_sector["healthcare"]["pages"] == 2
    by_year = {r["key"]: r for r in stats.by_fiscal_year}
    assert by_year["2024"]["filings"] == 2 and by_year["2025"]["elements"] == 8

    # enrichment workload: 2 figures (A, B) but the same crop + caption -> 1 distinct call;
    # tables of A and C qualify and differ
    assert (stats.figure_readings, stats.unique_figure_readings) == (2, 1)
    assert (stats.table_summaries, stats.unique_table_summaries) == (2, 2)
    assert stats.enrichment_calls == 4 and stats.unique_enrichment_calls == 3
    assert stats.table_summary_input_tokens == a["table_tokens"] + c["table_tokens"]


def test_min_thresholds_come_from_config(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    loose = cfg.model_copy(
        update={
            "ingest": cfg.ingest.model_copy(
                update={"min_table_rows_for_summary": 1, "min_figure_area_px": 5000}
            )
        }
    )
    stats = collect_corpus_stats(loose)
    assert stats.table_summaries == 3 and stats.figure_readings == 3


def test_missing_layouts_are_reported_not_counted(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    layout_path(cfg, "DOCC_2024").rename(tmp_path / "moved.json")
    stats = collect_corpus_stats(cfg)
    assert stats.missing == ["DOCC_2024"] and stats.total["filings"] == 2
    assert "**Incomplete:** 1 filings" in render_markdown(stats)


def test_output_files_are_deterministic_and_layout_is_untouched(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    layout_dir = layout_path(cfg, "x").parent
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in layout_dir.iterdir()}
    out = tmp_path / "tables"
    csv_path, md_path = write_corpus_stats(collect_corpus_stats(cfg), out)
    first = (csv_path.read_bytes(), md_path.read_bytes())
    write_corpus_stats(collect_corpus_stats(cfg), out)
    assert (csv_path.read_bytes(), md_path.read_bytes()) == first
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in layout_dir.iterdir()}

    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == CSV_HEADERS
    assert [r["scope"] for r in rows] == ["filing"] * 3 + ["sector"] * 2 + ["fiscal_year"] * 2 + [
        "total"
    ]
    assert rows[-1]["key"] == "all" and rows[-1]["elements"] == "24"
    md = md_path.read_text(encoding="utf-8")
    for heading in ("## Totals", "## Enrichment workload", "## By sector", "## By fiscal year"):
        assert heading in md
    assert "| DOCA_2024 | technology | 2024 |" in md and "| figure readings | 2 | 1 |" in md


def test_cli_writes_the_tables(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    base = tmp_path / "base.yaml"
    import yaml

    base.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    result = CliRunner().invoke(app, ["corpus-stats", "--base", str(base)])
    assert result.exit_code == 0, result.output
    from docrag.config import get_settings

    tables = get_settings().results_dir / "tables"
    assert (tables / "corpus_stats.csv").exists() and (tables / "corpus_stats.md").exists()
    assert "enrichment calls" in result.output

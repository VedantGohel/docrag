"""The offline sample (PROGRESS.md D70): three synthetic two-page filings, parsed and indexed
with the stub models, so the API can be tried and smoke-tested with no key, no model download
and no real filings (``docrag sample``; ``configs/sample.yaml``).

The same three filings back the integration tests. Nothing here is a result of this project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docrag.config import (
    DEFAULT_BASE_CONFIG,
    REPO_ROOT,
    SAMPLE_CONFIG,
    PipelineConfig,
    load_config,
)

SAMPLE_DOCS: dict[str, list[str]] = {
    "ACME_2024": [
        "Item 7. Management's Discussion and Analysis\n\nTotal net sales were $391,035 million in "
        "fiscal 2024, an increase of 2% compared with fiscal 2023. The increase was driven by "
        "higher Services revenue. Gross margin percentage was 46.2%. Research and development "
        "expense grew to $31.4 billion.",
        "Item 8. Financial Statements\n\nConsolidated Statements of Operations\n"
        "Net sales 391,035 383,285\nCost of sales 210,352 214,137\nOperating income 123,216 "
        "114,301\nThe Company's effective tax rate was 24.1% in 2024. Cash and cash equivalents "
        "were $29.9 billion.",
    ],
    "BOLT_2024": [
        "Item 1. Business\n\nBolt Corporation manufactures industrial fasteners and employs "
        "approximately 12,400 people. The Company operates 14 manufacturing plants across three "
        "continents and sells to 1,900 customers.",
        "Item 7. Results\n\nRevenue for fiscal 2024 was $4,820 million versus $4,510 million in "
        "fiscal 2023, growth of 6.9%. Backlog reached a record $2.1 billion. The auditor is Ernst "
        "& Young LLP.",
    ],
    "CORE_2024": [
        "Item 1A. Risk Factors\n\nCore Health depends on a single supplier for 38% of its active "
        "ingredients. Approximately 61% of revenue is generated outside the United States.",
        "Item 7. Liquidity\n\nFree cash flow was $1,150 million in fiscal 2024. Dividends paid "
        "totaled $412 million. The Company repurchased 3.2 million shares for $480 million.",
    ],
}


def make_pdf(path: Path, pages: list[str]) -> None:
    """A text PDF with one page per string (US letter, Helvetica 11 pt)."""
    import fitz

    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(54, 54, 558, 738), text, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()


def write_sample_corpus(manifest: Path) -> Path:
    """Write the sample filings next to ``manifest`` (one folder per filing) and the manifest
    itself; returns the manifest path."""
    root = manifest.parent
    docs: list[dict[str, Any]] = []
    for doc_id, pages in SAMPLE_DOCS.items():
        d = root / doc_id
        d.mkdir(parents=True, exist_ok=True)
        pdf = d / f"{doc_id}.pdf"
        make_pdf(pdf, pages)
        docs.append(
            {
                "doc_id": doc_id,
                "company": doc_id.split("_")[0].title() + " Inc.",
                "ticker": doc_id.split("_")[0],
                "cik": "1",
                "sector": "technology",
                "fiscal_year": 2024,
                "form_type": "10-K",
                "url": f"https://example.com/{doc_id}.htm",
                "pdf_path": pdf.resolve().as_posix(),
                "n_pages": len(pages),
            }
        )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"documents": docs}, indent=1), encoding="utf-8")
    return manifest


def sample_config(manifest: Path | None = None) -> PipelineConfig:
    """``configs/sample.yaml`` on base; ``manifest`` moves the sample elsewhere (tests)."""
    inline = {"corpus.manifest": manifest.as_posix()} if manifest is not None else None
    return load_config(DEFAULT_BASE_CONFIG, [SAMPLE_CONFIG], inline=inline)


def prepare_sample(manifest: Path | None = None) -> dict[str, Any]:
    """Write, parse and index the sample with the stub models (no API call, no download).
    A relative manifest path is under the repository, as every command reads it (in the
    Docker image: /app/data, the data volume)."""
    from docrag.eval.runner import ensure_indexes
    from docrag.ingest.pipeline import ingest_corpus

    cfg = sample_config(manifest)
    path = Path(cfg.corpus.manifest)
    write_sample_corpus(path if path.is_absolute() else REPO_ROOT / path)
    report = ingest_corpus(cfg, stub=True)
    meta, _ = ensure_indexes(cfg, stub=True)
    return {
        "manifest": (path if path.is_absolute() else REPO_ROOT / path).as_posix(),
        "n_docs": report["n_docs"],
        "n_pages": report["n_pages"],
        "n_embedded": meta.get("n_embedded"),
        "run_hash": cfg.run_hash(),
    }

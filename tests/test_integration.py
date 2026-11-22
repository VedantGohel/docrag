"""End-to-end integration over a 3-document synthetic corpus, no API keys, no model downloads.

Builds three small PDFs with PyMuPDF, ingests them with the naive parser, indexes with the
offline hash embedder, evaluates pipelines A, B and C with the stub LLM, and checks that rows
land in a temporary DuckDB with per-category breakdowns.
"""

from __future__ import annotations

import json
from pathlib import Path

import fitz
import pytest

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.eval import results_db
from docrag.eval.report import build_report
from docrag.eval.runner import run_eval, run_key
from docrag.index.embedders import HashEmbedder
from docrag.index.store import build_index, load_index, reset_qdrant
from docrag.ingest.pipeline import ingest_corpus, load_parsed_corpus
from docrag.retrieve.dense import DenseRetriever
from docrag.retrieve.sparse import SparseRetriever
from docrag.schemas import GoldRecord

pytestmark = pytest.mark.integration

DOCS = {
    "ACME_2024": [
        "Item 7. Management's Discussion and Analysis\n\nTotal net sales were $391,035 million in fiscal 2024, "
        "an increase of 2% compared with fiscal 2023. The increase was driven by higher Services revenue. "
        "Gross margin percentage was 46.2%. Research and development expense grew to $31.4 billion.",
        "Item 8. Financial Statements\n\nConsolidated Statements of Operations\n"
        "Net sales 391,035 383,285\nCost of sales 210,352 214,137\nOperating income 123,216 114,301\n"
        "The Company's effective tax rate was 24.1% in 2024. Cash and cash equivalents were $29.9 billion.",
    ],
    "BOLT_2024": [
        "Item 1. Business\n\nBolt Corporation manufactures industrial fasteners and employs approximately 12,400 people. "
        "The Company operates 14 manufacturing plants across three continents and sells to 1,900 customers.",
        "Item 7. Results\n\nRevenue for fiscal 2024 was $4,820 million versus $4,510 million in fiscal 2023, "
        "growth of 6.9%. Backlog reached a record $2.1 billion. The auditor is Ernst & Young LLP.",
    ],
    "CORE_2024": [
        "Item 1A. Risk Factors\n\nCore Health depends on a single supplier for 38% of its active ingredients. "
        "Approximately 61% of revenue is generated outside the United States.",
        "Item 7. Liquidity\n\nFree cash flow was $1,150 million in fiscal 2024. Dividends paid totaled $412 million. "
        "The Company repurchased 3.2 million shares for $480 million.",
    ],
}

GOLD = [
    GoldRecord(
        qid="q01",
        question="What were total net sales in fiscal 2024?",
        answer="$391,035 million",
        answer_type="numeric",
        tolerance=0.001,
        category="table_lookup",
        gold_doc_id="ACME_2024",
        gold_pages=[1],
        gold_elements=["ACME_2024:p1:text0"],
        difficulty="easy",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q02",
        question="What was the effective tax rate in 2024?",
        answer="24.1%",
        answer_type="numeric",
        tolerance=0.01,
        category="text_lookup",
        gold_doc_id="ACME_2024",
        gold_pages=[2],
        gold_elements=["ACME_2024:p2:text0"],
        difficulty="easy",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q03",
        question="How many manufacturing plants does Bolt operate?",
        answer="14",
        answer_type="numeric",
        tolerance=0.0,
        category="text_lookup",
        gold_doc_id="BOLT_2024",
        gold_pages=[1],
        gold_elements=["BOLT_2024:p1:text0"],
        difficulty="easy",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q04",
        question="Who is Bolt's auditor?",
        answer="Ernst & Young LLP",
        answer_type="string",
        tolerance=None,
        category="text_lookup",
        gold_doc_id="BOLT_2024",
        gold_pages=[2],
        gold_elements=["BOLT_2024:p2:text0"],
        difficulty="easy",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q05",
        question="By how much did Bolt's revenue grow in dollars from 2023 to 2024?",
        answer="310 million",
        answer_type="numeric",
        tolerance=0.01,
        category="numeric_computation",
        gold_doc_id="BOLT_2024",
        gold_pages=[2],
        gold_elements=["BOLT_2024:p2:text0"],
        difficulty="medium",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q06",
        question="What share of Core Health's active ingredients come from a single supplier?",
        answer="38%",
        answer_type="numeric",
        tolerance=0.01,
        category="text_lookup",
        gold_doc_id="CORE_2024",
        gold_pages=[1],
        gold_elements=["CORE_2024:p1:text0"],
        difficulty="easy",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q07",
        question="Does Core Health generate most of its revenue outside the United States?",
        answer="yes",
        answer_type="boolean",
        tolerance=None,
        category="multi_hop",
        gold_doc_id="CORE_2024",
        gold_pages=[1],
        gold_elements=["CORE_2024:p1:text0"],
        difficulty="medium",
        verified_by="fixture",
    ),
    GoldRecord(
        qid="q08",
        question="What was the CEO's salary at Core Health in 2024?",
        answer="unanswerable",
        answer_type="unanswerable",
        tolerance=None,
        category="unanswerable",
        gold_doc_id="CORE_2024",
        gold_pages=[],
        gold_elements=[],
        difficulty="medium",
        verified_by="fixture",
    ),
]


def _make_pdf(path: Path, pages: list[str]) -> None:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(54, 54, 558, 738), text, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()


@pytest.fixture
def corpus(tmp_path: Path) -> tuple[Path, Path]:
    settings = get_settings()
    raw = settings.raw_dir
    raw.mkdir(parents=True, exist_ok=True)
    docs = []
    for doc_id, pages in DOCS.items():
        d = raw / doc_id
        d.mkdir(parents=True, exist_ok=True)
        pdf = d / f"{doc_id}.pdf"
        _make_pdf(pdf, pages)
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
                "pdf_path": pdf.as_posix(),
                "n_pages": len(pages),
            }
        )
    manifest = raw / "manifest.json"
    manifest.write_text(json.dumps({"documents": docs}), encoding="utf-8")
    gold_path = settings.eval_dir / "goldset.jsonl"
    gold_path.parent.mkdir(parents=True, exist_ok=True)
    gold_path.write_text("\n".join(g.model_dump_json() for g in GOLD) + "\n", encoding="utf-8")
    reset_qdrant()
    yield manifest, gold_path
    reset_qdrant()


def _cfg(manifest: Path, gold: Path, **over: object):  # type: ignore[no-untyped-def]
    inline: dict[str, object] = {
        "corpus.manifest": manifest.as_posix(),
        "eval.goldset": gold.as_posix(),
        "ingest.parser": "pymupdf_text",
        "ingest.dpi": 72,
        "chunking.strategy": "fixed",
        "chunking.chunk_tokens": 96,
        "chunking.overlap_tokens": 16,
        "vision.image_max_side": 512,
        "run.name": "integration",
    }
    inline.update(over)
    return load_config(DEFAULT_BASE_CONFIG, inline=inline)


def test_ingest_index_retrieve(corpus: tuple[Path, Path]) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    report = ingest_corpus(cfg, stub=True)
    assert report["n_docs"] == 3 and report["n_pages"] == 6
    assert report["elements_by_type"] == {"text": 6}
    parsed = load_parsed_corpus(cfg, stub=True)
    meta = build_index(cfg, parsed, stub=True)
    assert meta["n_embedded"] >= meta["n_docs"] == 3
    index = load_index(cfg, stub=True)
    dense = DenseRetriever(
        index, HashEmbedder(dim=cfg.embedder_model.dim, model_id=f"hash:{cfg.embedder.name}")
    )
    hits = dense.search("How many manufacturing plants does Bolt operate?", 3)
    assert any("BOLT_2024:p1:text0" in h.element_ids for h in hits)
    sparse = SparseRetriever(index).search("effective tax rate 2024", 3)
    assert sparse and "ACME_2024:p2:text0" in sparse[0].element_ids
    # second ingest is fully cached
    report2 = ingest_corpus(cfg, stub=True)
    assert report2["n_docs_cached"] == 3


@pytest.mark.parametrize("pipeline", ["A", "B", "C"])
def test_full_eval_run_writes_duckdb_row(corpus: tuple[Path, Path], pipeline: str) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold, pipeline=pipeline)
    ingest_corpus(cfg, stub=True)
    summary = run_eval(cfg, stub=True)
    assert summary.n_questions == len(GOLD)
    assert summary.run_hash == run_key(cfg, stub=True) == f"{cfg.run_hash()}-stub"
    assert set(summary.per_category) >= {"text_lookup", "unanswerable"}
    assert 0.0 <= summary.metrics["accuracy"] <= 1.0
    if pipeline != "B":
        assert (
            summary.metrics["element_recall@5"] > 0.5
        )  # hash retrieval finds the right page most of the time
        assert summary.metrics["citation_precision"] == pytest.approx(
            1.0
        )  # stub cites only shown ids
    assert summary.metrics["page_recall@3"] > 0.5
    runs = results_db.fetch_runs()
    assert [r["run_hash"] for r in runs] == [run_key(cfg, stub=True)]
    assert runs[0]["per_category"]["text_lookup"]["n"] == 4
    qres = results_db.fetch_question_results(run_key(cfg, stub=True))
    assert len(qres) == len(GOLD)
    # idempotent upsert
    run_eval(cfg, stub=True)
    assert len(results_db.fetch_runs()) == 1
    written = build_report(with_figures=False, include_stub=True)
    assert any(p.name == "per_category_accuracy.md" for p in written)


def test_parent_chunking_end_to_end(corpus: tuple[Path, Path]) -> None:
    manifest, gold = corpus
    cfg = _cfg(
        manifest,
        gold,
        **{"chunking.strategy": "parent", "chunking.parent_tokens": 256, "retrieval.rerank": False},
    )
    ingest_corpus(cfg, stub=True)
    summary = run_eval(cfg, stub=True, max_questions=3)
    assert summary.n_questions == 3
    index = load_index(cfg, stub=True)
    child = next(c for c in index.chunks.values() if c.kind == "text" and c.parent_id)
    assert len(index.generation_text(child.chunk_id)) >= len(child.text)


def test_vision_subset_restricts_pipeline_b_questions(corpus: tuple[Path, Path]) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold, pipeline="B", **{"vision.doc_ids": ["BOLT_2024"]})
    ingest_corpus(cfg, stub=True)
    summary = run_eval(cfg, stub=True)
    assert summary.n_questions == 3  # only BOLT questions
    assert set(summary.per_category) == {"text_lookup", "numeric_computation"}
    cfg2 = _cfg(manifest, gold, pipeline="B", **{"vision.max_docs": 1})
    assert cfg2.vision_index_signature() != cfg.vision_index_signature()
    assert run_eval(cfg2, stub=True).n_questions == 2  # ACME_2024 sorts first

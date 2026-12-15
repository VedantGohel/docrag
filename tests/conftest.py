"""Shared fixtures: a small synthetic parsed document with text, a table and a figure."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from docrag.schemas import BBox, Document, Element, ElementType, FigureData, Page, ParsedDocument


@pytest.fixture(autouse=True)
def _isolated_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point cache/spend/results at a temp dir so tests never touch the real data folders."""
    monkeypatch.setenv("DOCRAG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("DOCRAG_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("DOCRAG_RESULTS_DIR", str(tmp_path / "results"))
    # indexes too (a developer's .env may point DOCRAG_INDEX_DIR at a scratch index folder)
    monkeypatch.setenv("DOCRAG_INDEX_DIR", str(tmp_path / "data" / "processed"))
    monkeypatch.setenv("DOCRAG_SPEND_CEILING_USD", "5")
    monkeypatch.setenv("DOCRAG_SPEND_CEILING_BY_FAMILY_USD", "{}")
    monkeypatch.setenv("DOCRAG_LEDGER_ORIGIN", "local")
    # Empty values override anything a developer's .env provides, so tests stay key-free.
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY"):
        monkeypatch.setenv(k, "")
    from docrag.config import get_settings
    from docrag.generate.llm import reset_llm_clients
    from docrag.utils.cache import reset_cache_singleton
    from docrag.utils.cost import reset_tracker_singleton
    from docrag.utils.usage import reset_usage_store

    get_settings.cache_clear()
    reset_cache_singleton()
    reset_tracker_singleton()
    reset_usage_store()
    reset_llm_clients()
    yield
    from docrag.utils.logging import close_log_file

    close_log_file()
    get_settings.cache_clear()
    reset_cache_singleton()
    reset_tracker_singleton()
    reset_usage_store()
    reset_llm_clients()


@pytest.fixture(autouse=True)
def fake_time(monkeypatch: pytest.MonkeyPatch):  # type: ignore[no-untyped-def]
    """Rate-limit waits and 429 backoffs move a fake clock instead of sleeping."""
    import time

    import docrag.generate.llm as llm
    import docrag.utils.parallel as parallel
    import docrag.utils.usage as usage
    from tests.fakes import FakeTime

    ft = FakeTime(time.time())
    monkeypatch.setattr(usage, "_now", ft.now)
    monkeypatch.setattr(usage, "_sleep", ft.sleep)
    monkeypatch.setattr(llm, "_sleep", ft.sleep)
    monkeypatch.setattr(parallel, "_now", ft.now)
    monkeypatch.setattr(parallel, "_sleep", ft.sleep)
    return ft


def _bbox(t: float, b: float) -> BBox:
    return BBox(l=0.1, t=t, r=0.9, b=b)


LONG_PARA = (
    "Net sales increased 8% year over year, driven primarily by higher unit volumes in the "
    "Americas and a favorable product mix. Gross margin expanded 120 basis points. "
) * 12


@pytest.fixture
def parsed_doc() -> ParsedDocument:
    doc = Document(
        doc_id="TEST_2024",
        company="Test Corp",
        ticker="TEST",
        cik="1",
        sector="technology",
        fiscal_year=2024,
        form_type="10-K",
        url="https://example.com/test.htm",
        pdf_path="data/raw/TEST_2024/TEST_2024.pdf",
        n_pages=2,
    )
    els = [
        Element(
            element_id="TEST_2024:p1:heading0",
            doc_id=doc.doc_id,
            page=1,
            type=ElementType.HEADING,
            bbox=_bbox(0.05, 0.08),
            text="Item 7. Management's Discussion",
            section_path=["Item 7. Management's Discussion"],
            order=0,
        ),
        Element(
            element_id="TEST_2024:p1:text1",
            doc_id=doc.doc_id,
            page=1,
            type=ElementType.TEXT,
            bbox=_bbox(0.1, 0.3),
            text=LONG_PARA,
            section_path=["Item 7. Management's Discussion"],
            order=1,
        ),
        Element(
            element_id="TEST_2024:p1:table2",
            doc_id=doc.doc_id,
            page=1,
            type=ElementType.TABLE,
            bbox=_bbox(0.35, 0.6),
            text="Revenue by segment",
            section_path=["Item 7. Management's Discussion"],
            order=2,
            table_markdown="| Segment | 2024 | 2023 |\n|---|---|---|\n| Cloud | 1,200 | 1,000 |\n| Devices | 800 | 900 |",
            table_html="<table><tr><th>Segment</th><th>2024</th><th>2023</th></tr><tr><td>Cloud</td><td>1,200</td><td>1,000</td></tr><tr><td>Devices</td><td>800</td><td>900</td></tr></table>",
            table_summary="Revenue by segment for 2024 and 2023: Cloud grew to 1,200 from 1,000; Devices fell to 800 from 900.",
            n_rows=3,
            n_cols=3,
        ),
        Element(
            element_id="TEST_2024:p1:text3",
            doc_id=doc.doc_id,
            page=1,
            type=ElementType.TEXT,
            bbox=_bbox(0.62, 0.8),
            text="Operating expenses were flat. " * 20,
            section_path=["Item 7. Management's Discussion"],
            order=3,
        ),
        Element(
            element_id="TEST_2024:p2:heading0",
            doc_id=doc.doc_id,
            page=2,
            type=ElementType.HEADING,
            bbox=_bbox(0.05, 0.08),
            text="Item 8. Financial Statements",
            section_path=["Item 8. Financial Statements"],
            order=0,
        ),
        Element(
            element_id="TEST_2024:p2:figure1",
            doc_id=doc.doc_id,
            page=2,
            type=ElementType.FIGURE,
            bbox=_bbox(0.1, 0.5),
            text="",
            section_path=["Item 8. Financial Statements"],
            order=1,
            caption_text="Figure 1: Quarterly revenue",
            figure=FigureData(
                chart_type="simple_bar",
                title="Quarterly revenue",
                axis_labels={"x": "Quarter", "y": "Revenue ($M)"},
                units="$ millions",
                data_table=[
                    ["Quarter", "Revenue"],
                    ["Q1", "300"],
                    ["Q2", "320"],
                    ["Q3", "310"],
                    ["Q4", "350"],
                ],
                summary="Revenue rose through the year, peaking in Q4 at $350M.",
            ),
        ),
        Element(
            element_id="TEST_2024:p2:text2",
            doc_id=doc.doc_id,
            page=2,
            type=ElementType.TEXT,
            bbox=_bbox(0.55, 0.9),
            text="Cash and equivalents totaled $4.2 billion at year end.",
            section_path=["Item 8. Financial Statements"],
            order=2,
        ),
        Element(
            element_id="TEST_2024:p2:footer3",
            doc_id=doc.doc_id,
            page=2,
            type=ElementType.PAGE_FOOTER,
            bbox=_bbox(0.95, 0.98),
            text="Page 2",
            order=3,
        ),
    ]
    pages = [
        Page(doc_id=doc.doc_id, page=1, width_pt=612, height_pt=792),
        Page(doc_id=doc.doc_id, page=2, width_pt=612, height_pt=792),
    ]
    return ParsedDocument(
        doc=doc, pages=pages, elements=els, parser="fixture", parse_signature="fixture"
    )

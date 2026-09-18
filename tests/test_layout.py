"""Layout parser helpers and the naive PyMuPDF parser."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import fitz

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.ingest.layout import (
    _norm_bbox,
    clean_text,
    element_id,
    heading_level,
    page_texts,
    parse_with_pymupdf,
)
from docrag.schemas import Document, ElementType


def test_heading_level_follows_10k_conventions() -> None:
    assert heading_level("PART II", 1) == 1
    assert heading_level("Part I", 3) == 1
    assert heading_level("Item 7. Management's Discussion and Analysis", 1) == 2
    assert heading_level("ITEM 1A. Risk Factors", 1) == 2
    assert heading_level("Products", 1) == 3
    assert heading_level("Products", 2) == 4
    assert heading_level("Partnerships", 1) == 3  # 'Part' prefix without a numeral is not a PART


def test_clean_text_normalises_whitespace() -> None:
    assert clean_text("a" + chr(0xA0) + " b\t c") == "a b c"
    assert clean_text("x\r\n\n\n\n y ") == "x\n\ny"
    assert clean_text("  ") == ""


def test_norm_bbox_without_origin_conversion() -> None:
    fake = SimpleNamespace(l=61.2, t=79.2, r=550.8, b=158.4)
    b = _norm_bbox(fake, 612.0, 792.0)
    assert (round(b.l, 2), round(b.t, 2), round(b.r, 2), round(b.b, 2)) == (0.1, 0.1, 0.9, 0.2)
    flipped = SimpleNamespace(l=550.8, t=158.4, r=61.2, b=79.2)
    b2 = _norm_bbox(flipped, 612.0, 792.0)
    assert b2.l < b2.r and b2.t < b2.b
    huge = SimpleNamespace(l=-10, t=-10, r=9999, b=9999)
    b3 = _norm_bbox(huge, 612.0, 792.0)
    assert (b3.l, b3.t, b3.r, b3.b) == (0.0, 0.0, 1.0, 1.0)


def test_element_id_format() -> None:
    assert element_id("AAPL_2024", 3, ElementType.TABLE, 2) == "AAPL_2024:p3:table2"


def _pdf(path: Path, pages: list[str]) -> Document:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=612, height=792)
        page.insert_textbox(fitz.Rect(54, 54, 558, 738), text, fontsize=11, fontname="helv")
    doc.save(str(path))
    doc.close()
    return Document(
        doc_id="X_2024",
        company="X",
        ticker="X",
        cik="1",
        sector="technology",
        fiscal_year=2024,
        form_type="10-K",
        url="https://example.com",
        pdf_path=path.as_posix(),
        n_pages=len(pages),
    )


def test_parse_with_pymupdf_one_text_element_per_page(tmp_path: Path) -> None:
    doc = _pdf(tmp_path / "x.pdf", ["Hello world page one.", "", "Third page text."])
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.parser": "pymupdf_text"})
    parsed = parse_with_pymupdf(doc, cfg)
    assert parsed.parser == "pymupdf_text" and len(parsed.pages) == 3
    assert [e.page for e in parsed.elements] == [1, 3]  # empty page yields no element
    assert parsed.elements[0].element_id == "X_2024:p1:text0"
    assert parsed.elements[0].bbox.area == 1.0
    assert parsed.pages[0].width_pt == 612 and parsed.pages[0].n_text_chars > 0
    cfg2 = load_config(
        DEFAULT_BASE_CONFIG, inline={"ingest.parser": "pymupdf_text", "corpus.max_pages_per_doc": 1}
    )
    assert len(parse_with_pymupdf(doc, cfg2).pages) == 1
    assert page_texts(doc)[3].startswith("Third page")
    assert set(page_texts(doc, max_pages=2)) == {1, 2}

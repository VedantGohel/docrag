"""Chunking boundaries: tables never split, strategies respect limits, IDs are deterministic."""

from __future__ import annotations

import numpy as np
import pytest

from docrag.config import ChunkingConfig, IngestConfig
from docrag.index.chunking import (
    Tokenizer,
    chunk_document,
    embeddable,
    linearize_table,
    render_figure,
    render_table,
    split_sentences,
)
from docrag.schemas import ParsedDocument

STRATEGIES = ["fixed", "layout", "parent", "semantic"]


def _embed_fn(texts):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    return rng.normal(size=(len(texts), 8))


def _chunks(parsed: ParsedDocument, strategy: str, **kw):  # type: ignore[no-untyped-def]
    cfg = ChunkingConfig(
        strategy=strategy,
        chunk_tokens=kw.pop("chunk_tokens", 128),
        overlap_tokens=kw.pop("overlap_tokens", 16),
        parent_tokens=kw.pop("parent_tokens", 400),
    )
    ingest = IngestConfig(**kw)
    return chunk_document(parsed, cfg, ingest, embed_fn=_embed_fn)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_tables_are_never_split(parsed_doc: ParsedDocument, strategy: str) -> None:
    chunks = _chunks(parsed_doc, strategy, table_repr="markdown")
    table_chunks = [c for c in chunks if c.kind == "table"]
    assert len(table_chunks) == 1
    tc = table_chunks[0]
    assert tc.element_ids == ["TEST_2024:p1:table2"]
    assert "| Cloud | 1,200 | 1,000 |" in tc.text and "| Devices | 800 | 900 |" in tc.text
    # no text chunk contains table rows
    for c in chunks:
        if c.kind == "text":
            assert "| Cloud |" not in c.text


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_table_never_split_even_when_larger_than_chunk(
    parsed_doc: ParsedDocument, strategy: str
) -> None:
    big_rows = "\n".join(f"| Row {i} | {i * 10} | {i * 11} |" for i in range(300))
    parsed_doc.elements[2].table_markdown = "| Segment | 2024 | 2023 |\n|---|---|---|\n" + big_rows
    chunks = _chunks(parsed_doc, strategy, table_repr="markdown", chunk_tokens=64)
    table_chunks = [c for c in chunks if c.kind == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].token_count > 64
    assert "| Row 299 |" in table_chunks[0].text


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_text_chunks_respect_token_limit(parsed_doc: ParsedDocument, strategy: str) -> None:
    chunks = _chunks(parsed_doc, strategy, chunk_tokens=128)
    tok = Tokenizer()
    for c in chunks:
        if c.kind == "text":
            assert tok.count(c.text) <= 128 + 8, f"{c.chunk_id} has {tok.count(c.text)} tokens"


def test_fixed_windows_overlap_and_cover_everything(parsed_doc: ParsedDocument) -> None:
    chunks = [
        c
        for c in _chunks(parsed_doc, "fixed", chunk_tokens=100, overlap_tokens=20)
        if c.kind == "text"
    ]
    assert len(chunks) > 2
    joined = " ".join(c.text for c in chunks)
    assert "Cash and equivalents totaled $4.2 billion" in joined
    assert "Page 2" not in joined  # page footers are skipped
    # element attribution: the first window belongs to page 1 text
    assert chunks[0].pages == [1]


def test_layout_never_merges_across_headings(parsed_doc: ParsedDocument) -> None:
    chunks = [c for c in _chunks(parsed_doc, "layout", chunk_tokens=2000) if c.kind == "text"]
    sections = {tuple(c.section_path) for c in chunks}
    assert ("Item 7. Management's Discussion",) in sections
    assert ("Item 8. Financial Statements",) in sections
    for c in chunks:
        assert (
            len(
                {
                    tuple(parsed_doc_el.section_path)
                    for parsed_doc_el in parsed_doc.elements
                    if parsed_doc_el.element_id in c.element_ids
                }
            )
            == 1
        )


def test_parent_children_point_to_parents(parsed_doc: ParsedDocument) -> None:
    chunks = _chunks(parsed_doc, "parent", chunk_tokens=100, parent_tokens=400)
    parents = {c.chunk_id: c for c in chunks if c.kind == "parent"}
    children = [c for c in chunks if c.kind == "text"]
    assert parents and children
    for ch in children:
        assert ch.parent_id in parents
        parent = parents[ch.parent_id]
        assert set(ch.element_ids) <= set(parent.element_ids)
        assert parent.token_count >= ch.token_count
    assert all(c.kind != "parent" for c in embeddable(chunks))


def test_semantic_produces_chunks_and_respects_limit(parsed_doc: ParsedDocument) -> None:
    chunks = _chunks(parsed_doc, "semantic", chunk_tokens=80)
    text_chunks = [c for c in chunks if c.kind == "text"]
    assert len(text_chunks) >= 3
    assert all(c.token_count <= 80 for c in text_chunks)


def test_semantic_budget_includes_the_section_prefix_and_splits_long_sentences(
    parsed_doc: ParsedDocument,
) -> None:
    """Found by the pipeline A smoke test: semantic chunks exceeded chunk_tokens by the length
    of the "Section: ..." prefix, and a single over-long sentence was never split."""
    deep = ["PART II", "Item 7. Management's Discussion and Analysis", "Liquidity and Capital"]
    one_sentence = "The Company's cash requirements include " + "debt, leases and taxes, " * 60
    for el in parsed_doc.elements:
        if el.section_path:
            el.section_path = deep
    parsed_doc.elements[3].text = one_sentence.strip() + "."
    tok = Tokenizer()
    for limit in (64, 128):
        chunks = _chunks(parsed_doc, "semantic", chunk_tokens=limit, overlap_tokens=8)
        text_chunks = [c for c in chunks if c.kind == "text"]
        assert all(c.text.startswith("Section: PART II > Item 7.") for c in text_chunks)
        assert max(tok.count(c.text) for c in text_chunks) <= limit
        assert all(c.token_count <= limit for c in text_chunks)
        joined = " ".join(c.text for c in text_chunks)
        assert "cash requirements include" in joined and "Cash and equivalents" in joined
        assert sum("debt, leases and taxes" in c.text for c in text_chunks) > 1  # windowed


def test_chunk_ids_deterministic(parsed_doc: ParsedDocument) -> None:
    a = [c.chunk_id for c in _chunks(parsed_doc, "layout")]
    b = [c.chunk_id for c in _chunks(parsed_doc, "layout")]
    assert a == b and len(set(a)) == len(a)


def test_table_repr_variants(parsed_doc: ParsedDocument) -> None:
    el = parsed_doc.elements[2]
    md_e, md_g, s = render_table(el, "markdown")
    assert "|" in md_e and s is None and md_e == md_g
    h_e, h_g, _ = render_table(el, "html")
    assert "<table>" in h_e and h_e == h_g
    ms_e, ms_g, ms_s = render_table(el, "markdown_summary")
    assert "|" in ms_e and "<table>" in ms_g and ms_s and "Cloud grew" in ms_s
    lin_e, _, _ = render_table(el, "linearized")
    assert "Cloud: 2024: 1,200; 2023: 1,000" in lin_e
    chunks = _chunks(parsed_doc, "layout", table_repr="markdown_summary")
    kinds = [c.kind for c in chunks]
    assert kinds.count("table") == 1 and kinds.count("table_summary") == 1
    summary_chunk = next(c for c in chunks if c.kind == "table_summary")
    assert summary_chunk.element_ids == ["TEST_2024:p1:table2"]
    assert "<table>" in summary_chunk.generation_text


def test_chart_handling_variants(parsed_doc: ParsedDocument) -> None:
    el = parsed_doc.elements[5]
    assert render_figure(el, "none") is None
    cap, _ = render_figure(el, "caption")  # type: ignore[misc]
    assert "Quarterly revenue" in cap and "| Q4 | 350 |" not in cap
    vt, _ = render_figure(el, "vlm_table")  # type: ignore[misc]
    assert "| Q4 | 350 |" in vt and "peaking in Q4" not in vt
    vts, _ = render_figure(el, "vlm_table_summary")  # type: ignore[misc]
    assert "| Q4 | 350 |" in vts and "peaking in Q4" in vts
    assert not [
        c for c in _chunks(parsed_doc, "layout", chart_handling="none") if c.kind == "figure"
    ]
    assert (
        len(
            [
                c
                for c in _chunks(parsed_doc, "layout", chart_handling="vlm_table")
                if c.kind == "figure"
            ]
        )
        == 1
    )


def test_linearize_and_sentences() -> None:
    assert linearize_table("| A | B |\n|---|---|\n| x | 1 |") == "x: B: 1"
    assert split_sentences("First one. Second one! Third?") == [
        "First one.",
        "Second one!",
        "Third?",
    ]


def test_token_windows_never_contain_replacement_characters(parsed_doc: ParsedDocument) -> None:
    """Found by the pipeline A smoke test: a window boundary inside a multi-byte character
    (curly quotes, dashes) left U+FFFD in the chunk text."""
    tok = Tokenizer()
    em_dash, quote = chr(0x2014), chr(0x2019)
    text = (f"Revenue{em_dash}the Company{quote}s largest segment{em_dash}grew. ") * 40
    assert "�" not in text
    ids = tok.encode(text)
    windows = [tok.decode(ids[i : i + 7]) for i in range(len(ids) - 7)]
    assert all("�" not in w for w in windows)
    assert tok.decode(ids) == text  # a whole encoding still round-trips exactly
    for el in parsed_doc.elements:
        if el.type.value == "text":
            el.text = text
    for strategy in STRATEGIES:
        chunks = _chunks(parsed_doc, strategy, chunk_tokens=33, overlap_tokens=5)
        assert all("�" not in c.text for c in chunks), strategy

"""Chunk audit used by the pipeline A smoke test."""

from __future__ import annotations

import numpy as np
import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.index.chunk_audit import audit_chunks, body_text, percentile
from docrag.index.chunking import Tokenizer, chunk_document
from docrag.schemas import BBox, Chunk, Element, ElementType, ParsedDocument

STRATEGIES = ["fixed", "layout", "parent", "semantic"]


def _embed(texts):  # type: ignore[no-untyped-def]
    return np.random.default_rng(0).normal(size=(len(texts), 8))


def _audit(parsed: ParsedDocument, strategy: str, **chunking: int):  # type: ignore[no-untyped-def]
    inline = {"chunking.strategy": strategy, **{f"chunking.{k}": v for k, v in chunking.items()}}
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    tok = Tokenizer(cfg.chunking.tokenizer)
    chunks = chunk_document(parsed, cfg.chunking, cfg.ingest, tok, embed_fn=_embed)
    return audit_chunks(parsed, chunks, cfg, tok), chunks


def test_percentile() -> None:
    assert percentile([], 0.5) == 0
    assert percentile([5], 0.95) == 5
    assert percentile(list(range(1, 101)), 0.5) == 51
    assert percentile(list(range(1, 101)), 0.95) == 95
    assert percentile([3, 1, 2], 1.0) == 3


def test_body_text_strips_only_the_section_line() -> None:
    c = Chunk(chunk_id="c", doc_id="D", kind="text", text="Section: Item 7\nRevenue grew.")
    assert body_text(c) == "Revenue grew."
    assert body_text(c.model_copy(update={"text": "Section: Item 7"})) == ""
    assert body_text(c.model_copy(update={"text": "Revenue grew."})) == "Revenue grew."


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_clean_document_has_no_structural_problems(
    parsed_doc: ParsedDocument, strategy: str
) -> None:
    a, chunks = _audit(parsed_doc, strategy, chunk_tokens=128, overlap_tokens=16)
    assert a["strategy"] == strategy and a["doc_id"] == "TEST_2024"
    assert a["chunks"] == len(chunks) and a["tables"] == 1
    assert a["tables_split"] == 0 and a["tables_without_chunk"] == 0
    assert a["empty_chunks"] == 0
    assert a["chunks_without_element_ids"] == 0 and a["chunks_without_pages"] == 0
    assert a["chunks_with_unknown_element_ids"] == 0 and a["chunks_with_unknown_pages"] == 0
    assert a["text_elements_not_in_any_chunk"] == 0
    assert a["children_with_missing_parent"] == 0
    assert a["headings"] == 2
    assert a["tokens_max"] >= a["tokens_p95"] >= a["tokens_p50"] > 0


def test_tables_larger_than_the_limits_are_counted(parsed_doc: ParsedDocument) -> None:
    rows = "\n".join(f"| Row {i} | {i * 10} | {i * 11} |" for i in range(900))
    table = parsed_doc.elements[2]
    table.table_markdown = "| Segment | 2024 | 2023 |\n|---|---|---|\n" + rows
    table.table_html = "<table>" + "".join(
        f"<tr><td>Row {i}</td><td>{i * 10}</td><td>{i * 11}</td></tr>" for i in range(900)
    )
    a, _ = _audit(parsed_doc, "layout")
    assert a["tables_split"] == 0  # still one chunk
    assert a["table_chunks_over_chunk_tokens"] == 1
    assert a["table_chunks_over_embedder_max_length"] == 1
    assert a["table_gen_text_over_context_budget"] == 1  # the HTML the generator would see
    assert a["table_gen_tokens_max"] > a["table_tokens_max"] > 1024


def test_heading_only_and_separated_headings_are_detected(parsed_doc: ParsedDocument) -> None:
    def el(n: int, etype: ElementType, text: str, section: list[str]) -> Element:
        return Element(
            element_id=f"TEST_2024:p1:{etype.value}{n}",
            doc_id="TEST_2024",
            page=1,
            type=etype,
            bbox=BBox(l=0.1, t=0.1, r=0.9, b=0.2),
            text=text,
            section_path=section,
            order=n,
        )

    long_para = "Net sales increased in every segment during the fiscal year. " * 80
    doc = parsed_doc.model_copy(
        update={
            "elements": [
                el(0, ElementType.HEADING, "PART II", ["PART II"]),
                el(1, ElementType.HEADING, "Item 7. MD&A", ["PART II", "Item 7. MD&A"]),
                el(2, ElementType.TEXT, long_para, ["PART II", "Item 7. MD&A"]),
                el(3, ElementType.HEADING, "Liquidity", ["PART II", "Item 7. MD&A", "Liquidity"]),
                el(
                    4,
                    ElementType.TEXT,
                    "Cash was $4 billion.",
                    ["PART II", "Item 7. MD&A", "Liquidity"],
                ),
            ]
        }
    )
    a, chunks = _audit(doc, "layout", chunk_tokens=128, overlap_tokens=16)
    assert a["headings"] == 3
    assert a["headings_without_text_body"] == 1  # "PART II" is followed by another heading
    # "Item 7" + an 800-token paragraph exceeds the chunk limit: the heading is flushed alone
    assert a["headings_separated_from_body"] == 1
    assert a["heading_only_chunks"] == 2  # "PART II" and "Item 7. MD&A"
    assert a["near_empty_chunks"] == 2  # those two chunks hold nothing but the heading
    liquidity = next(c for c in chunks if "Cash was $4 billion." in c.text)
    assert "TEST_2024:p1:heading3" in liquidity.element_ids  # this heading stays with its body


def test_unknown_ids_and_pages_are_flagged(parsed_doc: ParsedDocument) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    tok = Tokenizer(cfg.chunking.tokenizer)
    chunks = chunk_document(parsed_doc, cfg.chunking, cfg.ingest, tok, embed_fn=_embed)
    chunks.append(
        Chunk(
            chunk_id="x",
            doc_id="TEST_2024",
            kind="text",
            text="orphan",
            element_ids=["TEST_2024:p9:text0"],
            pages=[9],
            token_count=1,
        )
    )
    chunks.append(Chunk(chunk_id="y", doc_id="TEST_2024", kind="text", text="  ", token_count=0))
    a = audit_chunks(parsed_doc, chunks, cfg, tok)
    assert a["chunks_with_unknown_element_ids"] == 1 and a["chunks_with_unknown_pages"] == 1
    assert a["chunks_without_element_ids"] == 1 and a["chunks_without_pages"] == 1
    assert a["empty_chunks"] == 1

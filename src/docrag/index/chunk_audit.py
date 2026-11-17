"""Structural audit of a chunking result (used by ``scripts/smoke_pipeline_a.py``).

Answers, for one filing and one strategy: how many chunks of each kind, how large they are,
whether tables stayed whole, whether any chunk is empty or lacks provenance, and whether
headings ended up apart from the text they introduce. Purely descriptive: it never changes
chunks.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from docrag.config import PipelineConfig
from docrag.index.chunking import SKIP_TYPES, TEXT_TYPES, Tokenizer, embeddable
from docrag.schemas import Chunk, ElementType, ParsedDocument

SECTION_PREFIX = "Section: "


def percentile(values: list[int], q: float) -> int:
    """Nearest-rank percentile (``q`` in 0..1) of a non-empty list; 0 for an empty one."""
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, max(0, round(q * (len(s) - 1))))]


def body_text(chunk: Chunk) -> str:
    """Chunk text without the ``Section: ...`` line that layout-aware strategies prepend."""
    if chunk.text.startswith(SECTION_PREFIX):
        return chunk.text.split("\n", 1)[1] if "\n" in chunk.text else ""
    return chunk.text


def audit_chunks(
    parsed: ParsedDocument,
    chunks: list[Chunk],
    cfg: PipelineConfig,
    tok: Tokenizer,
    near_empty_tokens: int = 10,
) -> dict[str, Any]:
    """Audit ``chunks`` (the output of ``chunk_document`` for ``parsed`` under ``cfg``)."""
    limit = cfg.chunking.chunk_tokens
    emb = embeddable(chunks)
    text_chunks = [c for c in emb if c.kind == "text"]
    table_chunks = [c for c in emb if c.kind == "table"]
    by_id = {e.element_id: e for e in parsed.elements}

    # -- sizes ------------------------------------------------------------------------
    all_tokens = [c.token_count for c in emb]
    text_tokens = [c.token_count for c in text_chunks]

    # -- tables -----------------------------------------------------------------------
    table_ids = [e.element_id for e in parsed.elements if e.type == ElementType.TABLE]
    chunks_per_table = Counter(eid for c in table_chunks for eid in c.element_ids)
    gen_tokens = [tok.count(c.generation_text) for c in table_chunks]

    # -- emptiness and provenance -------------------------------------------------------
    empty = [c for c in emb if not c.text.strip()]
    near_empty = [
        c
        for c in emb
        if c.text.strip() and tok.count(body_text(c)) < near_empty_tokens and c.kind == "text"
    ]
    known_pages = {p.page for p in parsed.pages}
    bad_ids = [c for c in chunks if any(eid not in by_id for eid in c.element_ids)]
    bad_pages = [c for c in chunks if any(p not in known_pages for p in c.pages)]

    # -- headings -----------------------------------------------------------------------
    reading = sorted(
        (e for e in parsed.elements if e.type not in SKIP_TYPES), key=lambda e: (e.page, e.order)
    )
    chunks_of: dict[str, set[str]] = {}
    for c in text_chunks:
        for eid in c.element_ids:
            chunks_of.setdefault(eid, set()).add(c.chunk_id)
    headings = [e for e in reading if e.type == ElementType.HEADING and e.text.strip()]
    separated = no_body = 0
    for i, e in enumerate(reading):
        if e.type != ElementType.HEADING or not e.text.strip():
            continue
        nxt = reading[i + 1] if i + 1 < len(reading) else None
        if nxt is None or nxt.type == ElementType.HEADING or nxt.type not in TEXT_TYPES:
            no_body += 1  # followed by another heading, a table/figure, or nothing
        elif not (chunks_of.get(e.element_id, set()) & chunks_of.get(nxt.element_id, set())):
            separated += 1
    heading_only = [
        c
        for c in text_chunks
        if c.element_ids
        and all(by_id[e].type == ElementType.HEADING for e in c.element_ids if e in by_id)
    ]

    # -- coverage -----------------------------------------------------------------------
    chunked_ids = {eid for c in chunks for eid in c.element_ids}
    text_like = [e for e in reading if e.type in TEXT_TYPES and e.text.strip()]
    lost = [e.element_id for e in text_like if e.element_id not in chunked_ids]

    parents = {c.chunk_id for c in chunks if c.kind == "parent"}
    return {
        "doc_id": parsed.doc.doc_id,
        "strategy": cfg.chunking.strategy,
        "chunks": len(chunks),
        "embeddable": len(emb),
        "by_kind": dict(Counter(c.kind for c in chunks)),
        "tokens_p50": percentile(all_tokens, 0.5),
        "tokens_p95": percentile(all_tokens, 0.95),
        "tokens_max": max(all_tokens, default=0),
        "text_tokens_p50": percentile(text_tokens, 0.5),
        "text_tokens_p95": percentile(text_tokens, 0.95),
        "text_tokens_max": max(text_tokens, default=0),
        "text_chunks_over_limit": sum(1 for t in text_tokens if t > limit),
        "tables": len(table_ids),
        "tables_split": sum(1 for n in chunks_per_table.values() if n > 1),
        "tables_without_chunk": sum(1 for t in table_ids if t not in chunks_per_table),
        "table_chunks_over_chunk_tokens": sum(1 for c in table_chunks if c.token_count > limit),
        "table_chunks_over_embedder_max_length": sum(
            1 for c in table_chunks if c.token_count > cfg.embedder.max_length
        ),
        "table_gen_text_over_context_budget": sum(
            1 for t in gen_tokens if t > cfg.generation.max_context_tokens
        ),
        "table_tokens_max": max((c.token_count for c in table_chunks), default=0),
        "table_gen_tokens_max": max(gen_tokens, default=0),
        "empty_chunks": len(empty),
        "near_empty_chunks": len(near_empty),
        "chunks_without_element_ids": sum(1 for c in chunks if not c.element_ids),
        "chunks_without_pages": sum(1 for c in chunks if not c.pages),
        "chunks_with_unknown_element_ids": len(bad_ids),
        "chunks_with_unknown_pages": len(bad_pages),
        "headings": len(headings),
        "heading_only_chunks": len(heading_only),
        "headings_separated_from_body": separated,
        "headings_without_text_body": no_body,
        "text_elements_not_in_any_chunk": len(lost),
        "children_with_missing_parent": sum(
            1 for c in chunks if c.parent_id and c.parent_id not in parents
        ),
        "duplicate_chunk_texts": len(emb) - len({c.text for c in emb}),
    }

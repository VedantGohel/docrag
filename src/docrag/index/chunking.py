"""Chunking strategies (all config-selectable) and element -> text rendering.

Strategies
----------
* ``fixed``     - concatenate text in reading order, cut into ``chunk_tokens`` windows with overlap
* ``layout``    - one chunk per layout group: consecutive text elements under the same section
                  are merged up to ``chunk_tokens``; never merged across headings
* ``parent``    - small-to-big: ``chunk_tokens`` children embedded, ``parent_tokens`` parents
                  handed to the generator (``Chunk.parent_id``)
* ``semantic``  - sentences are grouped where adjacent-embedding cosine similarity stays above
                  ``semantic_threshold``; capped at ``chunk_tokens``

Invariant for every strategy: **tables and figures are never split** - each is exactly one chunk
(plus, for ``markdown_summary``, one extra ``table_summary`` chunk pointing at the same element).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np

from docrag.config import ChunkingConfig, IngestConfig
from docrag.schemas import Chunk, Element, ElementType, ParsedDocument

TEXT_TYPES = {
    ElementType.TEXT,
    ElementType.HEADING,
    ElementType.LIST_ITEM,
    ElementType.FOOTNOTE,
    ElementType.CAPTION,
}
SKIP_TYPES = {ElementType.PAGE_HEADER, ElementType.PAGE_FOOTER}

EmbedFn = Callable[[Sequence[str]], np.ndarray]


class Tokenizer:
    def __init__(self, name: str = "cl100k_base") -> None:
        self.name = name
        self._enc = _load_encoding(name)

    def count(self, text: str) -> int:
        return len(self._enc.encode(text, disallowed_special=()))

    def encode(self, text: str) -> list[int]:
        return self._enc.encode(text, disallowed_special=())

    def decode(self, tokens: Sequence[int]) -> str:
        """Text of a token slice. A slice can start or end inside a multi-byte character
        (a curly quote or a dash spans several tokens); those partial bytes are dropped
        instead of becoming U+FFFD replacement characters. Text decoded from a whole
        encoding is unaffected, because its bytes are always complete."""
        return self._enc.decode_bytes(list(tokens)).decode("utf-8", errors="ignore")


@lru_cache(maxsize=4)
def _load_encoding(name: str):  # type: ignore[no-untyped-def]
    import tiktoken

    return tiktoken.get_encoding(name)


# ---------------------------------------------------------------------------------------
# Element rendering (table_repr / chart_handling)
# ---------------------------------------------------------------------------------------


def _section_prefix(el: Element) -> str:
    return f"Section: {' > '.join(el.section_path)}\n" if el.section_path else ""


def linearize_table(markdown: str) -> str:
    """Row-wise ``header: value; header: value`` sentences from a Markdown table."""
    rows = [r.strip() for r in markdown.splitlines() if r.strip().startswith("|")]
    cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c or "-") for c in r)]
    if not cells:
        return markdown
    header, body = cells[0], cells[1:]
    out = []
    for r in body:
        label = r[0] if r else ""
        pairs = [f"{h}: {v}" for h, v in zip(header[1:], r[1:], strict=False) if v]
        out.append(f"{label}: " + "; ".join(pairs) if pairs else label)
    return "\n".join(out)


def render_table(el: Element, table_repr: str) -> tuple[str, str, str | None]:
    """Return ``(embed_text, gen_text, summary_text_or_None)`` for a table element."""
    md = el.table_markdown or el.text
    html = el.table_html or md
    prefix = _section_prefix(el)
    if table_repr == "markdown":
        return prefix + md, prefix + md, None
    if table_repr == "html":
        return prefix + html, prefix + html, None
    if table_repr == "linearized":
        lin = linearize_table(md)
        return prefix + lin, prefix + lin, None
    if table_repr == "markdown_summary":
        summary = el.table_summary
        return prefix + md, prefix + html, (prefix + summary) if summary else None
    raise ValueError(f"unknown table_repr {table_repr}")


def render_figure(el: Element, chart_handling: str) -> tuple[str, str] | None:
    """Return ``(embed_text, gen_text)`` for a figure, or ``None`` to drop it."""
    if chart_handling == "none":
        return None
    prefix = _section_prefix(el)
    caption = el.caption_text or (el.figure.caption if el.figure else None) or ""
    if chart_handling == "caption":
        text = prefix + (caption or f"Figure on page {el.page}")
        return text, text
    fig = el.figure
    if fig is None:
        text = prefix + (caption or f"Figure on page {el.page}")
        return text, text
    lines = [prefix.rstrip("\n")] if prefix else []
    lines.append(f"Figure ({fig.chart_type}): {fig.title or caption or 'untitled'}")
    if fig.axis_labels:
        lines.append("Axes: " + "; ".join(f"{k}={v}" for k, v in fig.axis_labels.items()))
    if fig.units:
        lines.append(f"Units: {fig.units}")
    if fig.legend:
        lines.append("Series: " + ", ".join(fig.legend))
    table_md = fig.data_table_markdown()
    if table_md:
        lines.append(table_md)
    embed = "\n".join(lines)
    if chart_handling == "vlm_table":
        return embed, embed
    if chart_handling == "vlm_table_summary":
        summary = fig.summary or ""
        text = embed + (f"\nSummary: {summary}" if summary else "")
        return text, text
    raise ValueError(f"unknown chart_handling {chart_handling}")


# ---------------------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------------------


def _mk(
    doc_id: str,
    idx: int,
    kind: str,
    text: str,
    gen_text: str | None,
    els: list[Element],
    tok: Tokenizer,
    strategy: str,
    parent_id: str | None = None,
) -> Chunk:
    pages = sorted({e.page for e in els})
    section = els[0].section_path if els else []
    return Chunk(
        chunk_id=f"{doc_id}:{strategy}:{idx:05d}",
        doc_id=doc_id,
        kind=kind,
        text=text,
        gen_text=gen_text if gen_text != text else None,
        element_ids=[e.element_id for e in els],
        pages=pages,
        section_path=list(section),
        parent_id=parent_id,
        token_count=tok.count(text),
        order=idx,
    )


def _split_by_tokens(text: str, tok: Tokenizer, size: int, overlap: int) -> list[str]:
    ids = tok.encode(text)
    if len(ids) <= size:
        return [text]
    out, start, step = [], 0, max(1, size - overlap)
    while start < len(ids):
        out.append(tok.decode(ids[start : start + size]))
        if start + size >= len(ids):
            break
        start += step
    return out


_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|\n{2,}")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text) if p and p.strip()]
    return parts or ([text.strip()] if text.strip() else [])


def _non_text_chunks(
    parsed: ParsedDocument, ingest: IngestConfig, tok: Tokenizer, strategy: str, start_idx: int
) -> tuple[list[Chunk], int]:
    """Tables and figures: one chunk each, never split."""
    out: list[Chunk] = []
    idx = start_idx
    for el in parsed.elements:
        if el.type == ElementType.TABLE:
            embed, gen, summary = render_table(el, ingest.table_repr)
            out.append(_mk(parsed.doc.doc_id, idx, "table", embed, gen, [el], tok, strategy))
            idx += 1
            if summary:
                out.append(
                    _mk(parsed.doc.doc_id, idx, "table_summary", summary, gen, [el], tok, strategy)
                )
                idx += 1
        elif el.type == ElementType.FIGURE:
            rendered = render_figure(el, ingest.chart_handling)
            if rendered is None:
                continue
            embed, gen = rendered
            out.append(_mk(parsed.doc.doc_id, idx, "figure", embed, gen, [el], tok, strategy))
            idx += 1
    return out, idx


def _text_elements(parsed: ParsedDocument) -> list[Element]:
    return [
        e
        for e in sorted(parsed.elements, key=lambda e: (e.page, e.order))
        if e.type in TEXT_TYPES and e.type not in SKIP_TYPES and e.text.strip()
    ]


def chunk_fixed(
    parsed: ParsedDocument, cfg: ChunkingConfig, ingest: IngestConfig, tok: Tokenizer
) -> list[Chunk]:
    doc_id = parsed.doc.doc_id
    els = _text_elements(parsed)
    # Build one token stream with element boundaries so windows can be attributed back.
    stream: list[int] = []
    bounds: list[tuple[int, int, Element]] = []
    sep = tok.encode("\n\n")
    for e in els:
        ids = tok.encode(e.text)
        bounds.append((len(stream), len(stream) + len(ids), e))
        stream.extend(ids)
        stream.extend(sep)
    chunks: list[Chunk] = []
    idx = 0
    size, step = cfg.chunk_tokens, max(1, cfg.chunk_tokens - cfg.overlap_tokens)
    start = 0
    while start < len(stream):
        end = min(len(stream), start + size)
        covered = [e for (s, t, e) in bounds if s < end and t > start]
        text = tok.decode(stream[start:end]).strip()
        if text:
            chunks.append(_mk(doc_id, idx, "text", text, None, covered, tok, "fixed"))
            idx += 1
        if end >= len(stream):
            break
        start += step
    non_text, _ = _non_text_chunks(parsed, ingest, tok, "fixed", idx)
    return chunks + non_text


def _layout_groups(
    els: list[Element], cfg: ChunkingConfig, tok: Tokenizer, limit: int
) -> list[list[Element]]:
    groups: list[list[Element]] = []
    cur: list[Element] = []
    cur_tokens = 0
    cur_section: tuple[str, ...] | None = None
    for e in els:
        section = tuple(e.section_path)
        n = tok.count(e.text)
        new_section = cur_section is not None and section != cur_section
        if cur and (new_section or cur_tokens + n > limit or e.type == ElementType.HEADING):
            groups.append(cur)
            cur, cur_tokens = [], 0
        cur.append(e)
        cur_tokens += n
        cur_section = section
    if cur:
        groups.append(cur)
    return groups


def _emit_group(
    doc_id: str,
    group: list[Element],
    idx: int,
    tok: Tokenizer,
    cfg: ChunkingConfig,
    strategy: str,
    limit: int,
    parent_id: str | None = None,
) -> tuple[list[Chunk], int]:
    prefix = _section_prefix(group[0])
    body = "\n\n".join(e.text for e in group)
    out: list[Chunk] = []
    if tok.count(prefix + body) <= limit:
        out.append(_mk(doc_id, idx, "text", prefix + body, None, group, tok, strategy, parent_id))
        return out, idx + 1
    # An oversized group (single huge paragraph): window it, attributing all elements.
    for piece in _split_by_tokens(body, tok, limit - tok.count(prefix), cfg.overlap_tokens):
        out.append(_mk(doc_id, idx, "text", prefix + piece, None, group, tok, strategy, parent_id))
        idx += 1
    return out, idx


def chunk_layout(
    parsed: ParsedDocument, cfg: ChunkingConfig, ingest: IngestConfig, tok: Tokenizer
) -> list[Chunk]:
    doc_id = parsed.doc.doc_id
    chunks: list[Chunk] = []
    idx = 0
    for group in _layout_groups(_text_elements(parsed), cfg, tok, cfg.chunk_tokens):
        new, idx = _emit_group(doc_id, group, idx, tok, cfg, "layout", cfg.chunk_tokens)
        chunks.extend(new)
    non_text, _ = _non_text_chunks(parsed, ingest, tok, "layout", idx)
    return chunks + non_text


def chunk_parent(
    parsed: ParsedDocument, cfg: ChunkingConfig, ingest: IngestConfig, tok: Tokenizer
) -> list[Chunk]:
    """Children (``chunk_tokens``) are embedded; parents (``parent_tokens``) are returned with
    ``kind='parent'`` and are what the generator sees for a matched child."""
    doc_id = parsed.doc.doc_id
    chunks: list[Chunk] = []
    idx = 0
    for pgroup in _layout_groups(_text_elements(parsed), cfg, tok, cfg.parent_tokens):
        parent_text = _section_prefix(pgroup[0]) + "\n\n".join(e.text for e in pgroup)
        parent = _mk(doc_id, idx, "parent", parent_text, None, pgroup, tok, "parent")
        idx += 1
        chunks.append(parent)
        for cgroup in _layout_groups(pgroup, cfg, tok, cfg.chunk_tokens):
            new, idx = _emit_group(
                doc_id, cgroup, idx, tok, cfg, "parent", cfg.chunk_tokens, parent_id=parent.chunk_id
            )
            chunks.extend(new)
    non_text, _ = _non_text_chunks(parsed, ingest, tok, "parent", idx)
    return chunks + non_text


def chunk_semantic(
    parsed: ParsedDocument,
    cfg: ChunkingConfig,
    ingest: IngestConfig,
    tok: Tokenizer,
    embed_fn: EmbedFn,
) -> list[Chunk]:
    doc_id = parsed.doc.doc_id
    chunks: list[Chunk] = []
    idx = 0
    for group in _layout_groups(_text_elements(parsed), cfg, tok, 10**9):
        # Sentences within a section; boundaries where similarity drops below threshold.
        prefix = _section_prefix(group[0])
        # The section prefix is part of every chunk, so it comes out of the token budget
        # (as in the layout strategy); a single sentence longer than the budget is windowed.
        budget = max(1, cfg.chunk_tokens - tok.count(prefix))
        sents: list[tuple[str, Element]] = []
        for e in group:
            for s in split_sentences(e.text):
                pieces = (
                    _split_by_tokens(s, tok, budget, min(cfg.overlap_tokens, budget - 1))
                    if tok.count(s) > budget
                    else [s]
                )
                sents.extend((piece, e) for piece in pieces)
        if not sents:
            continue
        texts = [s for s, _ in sents]
        vecs = embed_fn(texts) if len(texts) > 1 else np.ones((1, 1))
        cur_texts: list[str] = []
        cur_els: list[Element] = []
        cur_tokens = 0

        def flush(prefix: str = prefix, budget: int = budget) -> None:
            nonlocal idx, cur_texts, cur_els, cur_tokens
            if cur_texts:
                els = list({e.element_id: e for e in cur_els}.values())
                body = " ".join(cur_texts)
                # Joining sentences can add a token or two over the sum of their counts.
                bodies = (
                    [body]
                    if tok.count(prefix + body) <= cfg.chunk_tokens
                    else _split_by_tokens(body, tok, budget, min(cfg.overlap_tokens, budget - 1))
                )
                for piece in bodies:
                    chunks.append(
                        _mk(doc_id, idx, "text", prefix + piece, None, els, tok, "semantic")
                    )
                    idx += 1
            cur_texts, cur_els, cur_tokens = [], [], 0

        for i, (s, e) in enumerate(sents):
            n = tok.count(s)
            if cur_texts:
                sim = (
                    float(
                        np.dot(vecs[i - 1], vecs[i])
                        / (np.linalg.norm(vecs[i - 1]) * np.linalg.norm(vecs[i]) + 1e-9)
                    )
                    if len(texts) > 1
                    else 1.0
                )
                if sim < cfg.semantic_threshold or cur_tokens + n > budget:
                    flush()
            cur_texts.append(s)
            cur_els.append(e)
            cur_tokens += n
        flush()
    non_text, _ = _non_text_chunks(parsed, ingest, tok, "semantic", idx)
    return chunks + non_text


def chunk_document(
    parsed: ParsedDocument,
    cfg: ChunkingConfig,
    ingest: IngestConfig,
    tok: Tokenizer | None = None,
    embed_fn: EmbedFn | None = None,
) -> list[Chunk]:
    tok = tok or Tokenizer(cfg.tokenizer)
    if cfg.strategy == "fixed":
        return chunk_fixed(parsed, cfg, ingest, tok)
    if cfg.strategy == "layout":
        return chunk_layout(parsed, cfg, ingest, tok)
    if cfg.strategy == "parent":
        return chunk_parent(parsed, cfg, ingest, tok)
    if cfg.strategy == "semantic":
        if embed_fn is None:
            raise ValueError("semantic chunking requires embed_fn")
        return chunk_semantic(parsed, cfg, ingest, tok, embed_fn)
    raise ValueError(f"unknown chunking strategy {cfg.strategy}")


def embeddable(chunks: Sequence[Chunk]) -> list[Chunk]:
    """Chunks that go into the retriever (parents are looked up, not retrieved)."""
    return [c for c in chunks if c.kind != "parent"]

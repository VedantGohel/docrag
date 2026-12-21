"""The search preview behind the demo's type-ahead (``GET /retrieve``, PROGRESS.md D76).

It runs the served configuration's first retrieval stage on the question as typed: the dense
and sparse candidates fused with RRF, exactly as ``Retriever._text_candidates`` builds them for
every pipeline with a text index. There is no query transform, no reranker and no model call,
so a preview costs nothing and stays fast enough to run while someone types.

Its pages are a preview, not the answer's context. ``POST /query`` reranks the candidates (and,
in configurations that have one, transforms the query) before the answer cites anything, so
the cited page can differ from the preview's best match. The demo page shows that plainly.
This module reads the retriever and changes nothing in it; evaluation never calls it.
"""

from __future__ import annotations

from typing import Any

from docrag.retrieve.router import Retriever

DEFAULT_PAGES = 5
MAX_PAGES = 12


class PreviewUnavailable(RuntimeError):
    """The served configuration has no text index (pipeline B), so there is nothing to search
    without its page index."""


def preview_pages(
    retriever: Retriever, question: str, n_pages: int = DEFAULT_PAGES
) -> list[dict[str, Any]]:
    """The first ``n_pages`` distinct pages of the fused candidate list, best first.

    Each page carries its best candidate's fused score and rank and the element of that
    candidate on that page, with its bounding box (page fractions), for the dashed
    "best match so far" box. A candidate that spans pages counts for each of its pages."""
    index = retriever.index
    if index is None:
        raise PreviewUnavailable(
            "the search preview needs a text index; the served configuration has none "
            "(pipeline B searches page images only)"
        )
    candidates = retriever._text_candidates([question])  # the served first stage, as is
    pages: dict[tuple[str, int], dict[str, Any]] = {}
    for item in candidates:
        for page in item.pages:
            key = (item.doc_id, page)
            if key in pages:
                continue
            element = next(
                (
                    index.elements[eid]
                    for eid in item.element_ids
                    if eid in index.elements and index.elements[eid].page == page
                ),
                None,
            )
            pages[key] = {
                "doc_id": item.doc_id,
                "page": page,
                "rank": len(pages) + 1,
                "score": round(float(item.score), 6),
                "chunk_id": item.chunk_id,
                "element": None
                if element is None
                else {
                    "element_id": element.element_id,
                    "type": element.type.value,
                    "bbox": element.bbox.model_dump(),
                },
            }
            if len(pages) >= n_pages:
                return list(pages.values())
    return list(pages.values())

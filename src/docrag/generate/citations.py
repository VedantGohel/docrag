"""Citation verification.

Every element_id the model cites must be one it was actually shown. Ungrounded citations are
flagged and counted as a metric; they are never silently dropped from the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from docrag.schemas import Answer, CitationReport, RetrievedItem

ELEMENT_ID_RE = re.compile(r"[A-Z0-9]+_[0-9]{4}:p[0-9]+:[a-z_]+[0-9]+")


def extract_inline_citations(text: str) -> list[str]:
    """Element ids mentioned in free text (fallback when the model does not fill ``citations``)."""
    seen: dict[str, None] = {}
    for m in ELEMENT_ID_RE.finditer(text):
        seen.setdefault(m.group(0), None)
    return list(seen)


def shown_element_ids(items: Iterable[RetrievedItem]) -> set[str]:
    out: set[str] = set()
    for it in items:
        out.update(it.element_ids)
    return out


def verify_citations(
    answer: Answer, shown: Sequence[RetrievedItem] | set[str], gold_elements: Iterable[str] = ()
) -> CitationReport:
    shown_ids = shown if isinstance(shown, set) else shown_element_ids(shown)
    cited = list(dict.fromkeys(answer.citations or extract_inline_citations(answer.answer)))
    grounded = [c for c in cited if c in shown_ids]
    ungrounded = [c for c in cited if c not in shown_ids]
    gold = set(gold_elements)
    return CitationReport(
        cited=cited,
        grounded=grounded,
        ungrounded=ungrounded,
        gold_hit=[c for c in grounded if c in gold],
    )

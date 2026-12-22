"""Pre-screen recommendations for the goldset review (``data/eval/prescreen.jsonl``).

A pre-screening pass checks every candidate before the author reviews it and records one
recommendation per candidate: accept, edit (with the proposed change) or reject, the reasons, the
evidence (a quote or number and its page) and the checks behind it (answer checked against the
evidence digit by digit with units and the year column, question clear with one answer, category
right, page-number or unspecific questions flagged, "the page/table/chart" reworded, unanswerable
candidates searched in the PDF for the key term and synonyms, near-duplicates flagged, the crop
looked at for every chart and table question).

A recommendation is never a decision: ``docrag eval-review --assist`` shows it next to the
candidate and the author's keypress decides; ``goldset.jsonl`` records the author as
``verified_by``. A proposed edit that the author takes goes into the goldset without a mark; the
review's progress file records it (PROGRESS.md D53, D86).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from docrag.config import StrictModel
from docrag.eval.generate_candidates import TARGET_MIX
from docrag.schemas import CandidateRecord

PRESCREEN_FILE = "prescreen.jsonl"
# what an edit may change (the fields `docrag eval-review` asks for when editing)
EDITABLE = (
    "question",
    "answer",
    "answer_type",
    "tolerance",
    "category",
    "difficulty",
    "gold_pages",
    "gold_elements",
    "notes",
)


class Evidence(StrictModel):
    page: int | None = None  # page of the gold filing (None: the whole filing, e.g. a search)
    quote: str  # the words or number on that page, as printed
    where: str = ""  # e.g. "table, 2024 column", "chart crop", "PDF text search"


class PrescreenRecord(StrictModel):
    qid: str
    recommendation: Literal["accept", "edit", "reject"]
    reasons: list[str] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)  # e.g. page_number, unspecific, duplicate
    proposed_edit: dict[str, Any] | None = None  # changed fields only
    evidence: list[Evidence] = Field(default_factory=list)
    near_duplicates: list[str] = Field(default_factory=list)
    checks: dict[str, Any] = Field(default_factory=dict)  # crop_viewed, pdf_search terms, ...
    by: str = "prescreen"
    at: str = ""

    @model_validator(mode="after")
    def _edit_needs_a_proposal(self) -> PrescreenRecord:
        if self.recommendation == "edit" and not self.proposed_edit:
            raise ValueError(f"{self.qid}: an edit recommendation needs a proposed_edit")
        unknown = set(self.proposed_edit or {}) - set(EDITABLE)
        if unknown:
            raise ValueError(f"{self.qid}: proposed_edit changes unknown fields {sorted(unknown)}")
        cat = (self.proposed_edit or {}).get("category")
        if cat is not None and cat not in TARGET_MIX:
            raise ValueError(f"{self.qid}: proposed category {cat!r} is not a category")
        return self


def load_prescreen(path: Path) -> dict[str, PrescreenRecord]:
    """One record per qid (a later line replaces an earlier one for the same qid)."""
    out: dict[str, PrescreenRecord] = {}
    if not path.exists():
        return out
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = PrescreenRecord.model_validate_json(line)
        except ValueError as e:
            raise ValueError(f"{path.name} line {i}: {e}") from e
        out[rec.qid] = rec
    return out


def proposed_record(c: CandidateRecord, rec: PrescreenRecord) -> dict[str, Any]:
    """The full edit record (every editable field) with the pre-screen's proposal applied."""
    base = {k: getattr(c, k) for k in EDITABLE}
    base.update(rec.proposed_edit or {})
    return base


def expected_categories(recs: dict[str, PrescreenRecord]) -> dict[str, str]:
    """The category a candidate lands in if its proposed edit is taken, for the proposals that
    change it: eval-review --assist draws such a candidate for that category."""
    return {
        q: str(r.proposed_edit["category"])
        for q, r in recs.items()
        if r.recommendation == "edit" and r.proposed_edit and "category" in r.proposed_edit
    }


def summary(
    candidates: list[CandidateRecord], recs: dict[str, PrescreenRecord]
) -> dict[str, Counter[str]]:
    """Recommendations per category (the candidate's category as generated)."""
    out: dict[str, Counter[str]] = {cat: Counter() for cat in TARGET_MIX}
    for c in candidates:
        r = recs.get(c.qid)
        out.setdefault(str(c.category), Counter())[r.recommendation if r else "missing"] += 1
    return out


def summary_lines(candidates: list[CandidateRecord], recs: dict[str, PrescreenRecord]) -> list[str]:
    lines = []
    for cat, n in summary(candidates, recs).items():
        parts = [f"accept {n['accept']}", f"edit {n['edit']}", f"reject {n['reject']}"]
        if n["missing"]:
            parts.append(f"not pre-screened {n['missing']}")
        lines.append(f"{cat}: " + ", ".join(parts))
    return lines

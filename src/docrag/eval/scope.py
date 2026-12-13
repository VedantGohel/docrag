"""Filing scope for goldset questions, and keyword hits for checking unanswerable ones.

Retrieval searches all 60 filings, and most generated questions do not say which company or
year they are about ("the corporation", "the company"). Every goldset question is therefore
scoped to its filing with one fixed prefix, ``In Alphabet's fiscal 2024 Form 10-K: ...``,
applied when the goldset is written and shown in the review, the same for every question and
every pipeline (PROGRESS D50). The fiscal year is the year in the document id
(``GOOGL_2024``), which is the year the filing's fiscal year ended (checked against the cover
page of all 60 filings).
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from docrag.config import REPO_ROOT, get_settings

COMPANY_NAMES = {
    "AAPL": "Apple",
    "ABBV": "AbbVie",
    "ADBE": "Adobe",
    "COST": "Costco",
    "CSCO": "Cisco",
    "GOOGL": "Alphabet",
    "JNJ": "Johnson & Johnson",
    "KO": "Coca-Cola",
    "LLY": "Eli Lilly",
    "MCD": "McDonald's",
    "META": "Meta",
    "MRK": "Merck",
    "MSFT": "Microsoft",
    "NKE": "Nike",
    "NVDA": "NVIDIA",
    "PEP": "PepsiCo",
    "PFE": "Pfizer",
    "PG": "Procter & Gamble",
    "TMO": "Thermo Fisher Scientific",
    "UNH": "UnitedHealth Group",
    "WMT": "Walmart",
}


def filing_prefix(doc_id: str) -> str:
    """``In Alphabet's fiscal 2024 Form 10-K: `` for ``GOOGL_2024``."""
    ticker, _, year = doc_id.rpartition("_")
    name = COMPANY_NAMES.get(ticker, ticker)
    owner = name if name.endswith("'s") else f"{name}'s"
    return f"In {owner} fiscal {year} Form 10-K: "


def scope_question(question: str, doc_id: str) -> str:
    """The question with its filing prefix (added once: a scoped question is left as it is)."""
    prefix = filing_prefix(doc_id)
    q = question.strip()
    return q if q.startswith(prefix) else prefix + q


# ---------------------------------------------------------------------------------------
# Keyword hits (review aid for unanswerable questions)
# ---------------------------------------------------------------------------------------

_STOP_WORDS = """a an and any are as at be been by can could did do does for from had has have how in
    into is it its of on or per than that the their there these this those to under was
    were what when where which while who whom whose why will with within would company
    company's companies corporation fiscal year years form 10-k report reported reports
    total exact exactly specific specifically amount number value percentage percent much
    many disclosed mentioned according during between inc end ended january february
    march april may june july august september october november december"""
_STOP = set(_STOP_WORDS.split())


def keywords(question: str, doc_id: str) -> list[str]:
    """Content words of the question, without the filing prefix, the company name, years and
    common 10-K words."""
    body = question.removeprefix(filing_prefix(doc_id))
    name_words = set(
        re.findall(r"[a-z]+", COMPANY_NAMES.get(doc_id.rpartition("_")[0], "").lower())
    )
    out: list[str] = []
    for w in re.findall(r"[a-z][a-z0-9&'-]*[a-z0-9]|[a-z]{3,}", body.lower()):
        w = w.removesuffix("'s")
        if len(w) >= 3 and w not in _STOP and w not in name_words and w not in out:
            out.append(w)
    return out


def _parsed_path(doc_id: str) -> Path | None:
    """The parsed (else layout) JSON for the document, ignoring stub parses."""
    processed = get_settings().processed_dir
    for base in (processed / "parsed", processed / "layout"):
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            p = d / f"{doc_id}.json"
            if not d.name.endswith("-stub") and p.exists():
                return p
    return None


@lru_cache(maxsize=4)
def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _element_text(e: dict[str, Any]) -> str:
    parts = [e.get("text") or "", e.get("table_markdown") or ""]
    fig = e.get("figure") or {}
    parts += [fig.get("title") or "", fig.get("summary") or ""]
    parts += [" ".join(map(str, row)) for row in fig.get("data_table") or []]
    return " ".join(p for p in parts if p)


def pdf_path(doc_id: str) -> Path:
    path = _parsed_path(doc_id)
    stored = _load(path)["doc"].get("pdf_path") if path else None
    p = Path(stored) if stored else Path("data/raw") / doc_id / f"{doc_id}.pdf"
    return p if p.is_absolute() else REPO_ROOT / p


def keyword_hits(question: str, doc_id: str, n: int = 5) -> tuple[list[str], list[dict[str, Any]]]:
    """The question's keywords and the ``n`` elements of the filing that contain the most of
    them (distinct keywords, then total occurrences), each with page, type and a snippet."""
    kws = keywords(question, doc_id)
    path = _parsed_path(doc_id)
    if not kws or path is None:
        return kws, []
    pats = {k: re.compile(r"(?<![a-z0-9])" + re.escape(k), re.I) for k in kws}
    scored: list[dict[str, Any]] = []
    for e in _load(path)["elements"]:
        text = " ".join(_element_text(e).split())
        found = {k: len(p.findall(text)) for k, p in pats.items()}
        matched = [k for k, c in found.items() if c]
        if not matched:
            continue
        first = min(m.start() for k in matched if (m := pats[k].search(text)))
        snippet = text[max(0, first - 60) : first + 160]
        scored.append(
            {
                "page": e["page"],
                "type": e["type"],
                "element_id": e["element_id"],
                "matched": matched,
                "n_hits": sum(found.values()),
                "snippet": ("..." if first > 60 else "") + snippet + "...",
            }
        )
    scored.sort(key=lambda h: (-len(h["matched"]), -h["n_hits"], h["page"]))
    return kws, scored[:n]

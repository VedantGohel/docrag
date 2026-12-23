"""Evaluation metrics.

Retrieval: element-level recall@k, page-level recall@k, nDCG@10, MRR.
Generation: numeric exact-match with per-question tolerance, boolean match, normalised string
match, refusal accuracy on unanswerables, citation precision.
Systems: latency percentiles, cost per query.

All functions are pure and covered by hand-computed fixtures in ``tests/test_metrics.py``.
"""

from __future__ import annotations

import math
import re
import statistics
from collections.abc import Iterable, Sequence

from docrag.schemas import RetrievedItem

# ---------------------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------------------


def _relevant_ranks(
    retrieved: Sequence[RetrievedItem],
    gold_elements: Iterable[str],
    gold_pages: Iterable[int],
    doc_id: str | None,
) -> tuple[list[bool], list[bool]]:
    ge, gp = set(gold_elements), set(gold_pages)
    el_hits, pg_hits = [], []
    for it in sorted(retrieved, key=lambda r: r.rank):
        same_doc = doc_id is None or it.doc_id == doc_id
        el_hits.append(bool(ge) and same_doc and any(e in ge for e in it.element_ids))
        pg_hits.append(bool(gp) and same_doc and any(p in gp for p in it.pages))
    return el_hits, pg_hits


def recall_at_k(
    retrieved: Sequence[RetrievedItem],
    gold: Iterable[str | int],
    k: int,
    level: str = "element",
    doc_id: str | None = None,
) -> float:
    """Fraction of gold items (elements or pages) covered by the top-k retrieved chunks."""
    gold_set = set(gold)
    if not gold_set:
        return float("nan")
    covered: set[object] = set()
    for it in sorted(retrieved, key=lambda r: r.rank)[:k]:
        if doc_id is not None and it.doc_id != doc_id:
            continue
        items: Iterable[object] = it.element_ids if level == "element" else it.pages
        covered.update(x for x in items if x in gold_set)
    return len(covered) / len(gold_set)


def mrr(
    retrieved: Sequence[RetrievedItem],
    gold_elements: Iterable[str],
    gold_pages: Iterable[int],
    doc_id: str | None = None,
) -> float:
    """Reciprocal rank of the first chunk hitting a gold element (falls back to pages)."""
    el_hits, pg_hits = _relevant_ranks(retrieved, gold_elements, gold_pages, doc_id)
    hits = el_hits if any(el_hits) or list(gold_elements) else pg_hits
    for i, h in enumerate(hits, start=1):
        if h:
            return 1.0 / i
    return 0.0


def ndcg_at_k(
    retrieved: Sequence[RetrievedItem],
    gold_elements: Iterable[str],
    gold_pages: Iterable[int],
    k: int = 10,
    doc_id: str | None = None,
) -> float:
    """Binary-relevance nDCG@k. Relevance = chunk contains a gold element (or gold page when
    the question has no element annotations). Ideal DCG assumes ``min(|gold|, k)`` relevant hits."""
    ge, gp = list(gold_elements), list(gold_pages)
    el_hits, pg_hits = _relevant_ranks(retrieved, ge, gp, doc_id)
    hits, n_gold = (el_hits, len(set(ge))) if ge else (pg_hits, len(set(gp)))
    if n_gold == 0:
        return float("nan")
    dcg = sum(1.0 / math.log2(i + 1) for i, h in enumerate(hits[:k], start=1) if h)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(n_gold, k) + 1))
    return dcg / idcg if idcg else 0.0


# ---------------------------------------------------------------------------------------
# Answer scoring
# ---------------------------------------------------------------------------------------

_NUM_RE = re.compile(
    r"(?P<neg>\(|-|−|–)?\s*(?P<cur>[$€£¥])?\s*(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)\s*(?P<close>\))?\s*(?P<scale>trillion|billion|million|thousand|tn|bn|mm|m|k|b|t)?(?![\w.])\s*(?P<pct>%|percent)?",
    re.I,
)
_SCALE = {
    "trillion": 1e12,
    "t": 1e12,
    "tn": 1e12,
    "billion": 1e9,
    "b": 1e9,
    "bn": 1e9,
    "million": 1e6,
    "m": 1e6,
    "mm": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}


def parse_numbers(text: str) -> list[float]:
    """Extract numbers with financial conventions: commas, $, %, (negatives), scale words."""
    out: list[float] = []
    for m in _NUM_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        scale = (m.group("scale") or "").lower()
        # Avoid treating a trailing "m" in ordinary words as a scale: require it to be standalone
        if scale and scale in _SCALE:
            val *= _SCALE[scale]
        neg = m.group("neg")
        if (neg == "(" and m.group("close") == ")") or (
            neg in ("-", "−", "–") and m.start("neg") == m.start()
        ):
            val = -val
        out.append(val)
    return out


def numeric_match(
    predicted: str, gold: str, tolerance: float | None, default_tolerance: float = 0.01
) -> bool | None:
    """Compare the last number in ``predicted`` with the (single) gold number.

    ``tolerance`` is relative (``|p-g| <= tol*|g|``); an absolute floor of ``tol`` handles gold==0.
    Returns ``None`` when the gold value cannot be parsed (question is malformed).
    Scale mismatches (e.g. gold ``383.3`` in billions vs predicted ``383,300,000,000``) are
    accepted when the values differ by an exact factor of 1e3/1e6/1e9/1e12.
    """
    gold_nums = parse_numbers(gold)
    if not gold_nums:
        return None
    g = gold_nums[-1]
    pred_nums = parse_numbers(predicted)
    if not pred_nums:
        return False
    p = pred_nums[-1]
    tol = default_tolerance if tolerance is None else tolerance
    candidates = (
        [p] + [p / f for f in (1e3, 1e6, 1e9, 1e12)] + [p * f for f in (1e3, 1e6, 1e9, 1e12)]
    )
    return any(abs(c - g) <= max(tol * abs(g), tol) for c in candidates)


_TRUE = {"yes", "true", "correct", "y"}
_FALSE = {"no", "false", "incorrect", "n"}


def boolean_match(predicted: str, gold: str) -> bool | None:
    def norm(s: str) -> bool | None:
        w = re.findall(r"[a-z]+", s.lower())
        for t in w:
            if t in _TRUE:
                return True
            if t in _FALSE:
                return False
        return None

    g = norm(gold)
    if g is None:
        return None
    p = norm(predicted)
    return p is not None and p == g


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s%$.]", " ", s)
    s = re.sub(r"\b(the|a|an|of|in|on|at|to|for|and|is|was|were|are)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def string_match(predicted: str, gold: str) -> bool:
    """Normalised containment either way (a cheap proxy; the LLM judge is authoritative)."""
    p, g = normalize_text(predicted), normalize_text(gold)
    return bool(g) and (g in p or (p in g and len(p) >= 0.6 * len(g)))


def refusal_correct(is_refusal: bool, answer_type: str) -> bool:
    return is_refusal if answer_type == "unanswerable" else not is_refusal


# ---------------------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------------------


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    vals = sorted(values)
    if len(vals) == 1:
        return vals[0]
    pos = (len(vals) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def mean(values: Iterable[float | None]) -> float:
    vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return statistics.fmean(vals) if vals else float("nan")


def cohens_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Cohen's kappa for two raters over the same items (labels are ints)."""
    if len(a) != len(b) or not a:
        raise ValueError("raters must label the same non-empty items")
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    pe = sum((a.count(lbl) / n) * (b.count(lbl) / n) for lbl in labels)
    if pe == 1.0:
        return 1.0
    return (po - pe) / (1 - pe)

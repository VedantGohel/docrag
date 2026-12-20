"""Paired significance tests of each run against its comparison run, question by question.

Every run answers the same verified goldset, so runs are compared on the questions they share
(paired), never as independent samples:

* accuracy (correct / incorrect per question): the exact McNemar test, a two-sided binomial
  test on the discordant pairs (questions one run got right and the other wrong), with a
  paired bootstrap 95% interval for the accuracy difference;
* retrieval metrics (element recall@5, page recall@5, nDCG@10, MRR; answerable questions): a
  two-sided paired sign-flip permutation test on the per-question differences.

Across the arms compared with the same run, p-values get Holm's step-down correction (one
family per metric), since some of ~25 comparisons will look "significant" by chance at 0.05.
Resampling uses fixed seeds, so the report is deterministic.

A second, separate family is pre-specified by the FINDINGS skeleton (2026-09-18: the naive
baseline "anchors every comparison"): pipelines A, B and C against the naive baseline, Holm
over those three only (``anchor_rows``). It leaves the vs-base family as it is.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

PERMUTATIONS = 10_000
BOOTSTRAP = 10_000
SEED = 0
RETRIEVAL_METRICS = (
    ("element_recall@5", "element_recall_json", "5"),
    ("page_recall@5", "page_recall_json", "5"),
    ("ndcg@10", "ndcg10", None),
    ("mrr", "mrr", None),
)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for ``b`` and ``c`` discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def sign_flip_p(diffs: Sequence[float], n: int = PERMUTATIONS, seed: int = SEED) -> float:
    """Two-sided paired permutation p-value: how often randomly flipping the sign of each
    per-question difference gives a mean at least as far from 0 as the observed one."""
    d = np.asarray([x for x in diffs if x is not None and not math.isnan(x)], dtype=float)
    if d.size == 0 or not np.any(d):
        return 1.0
    observed = abs(d.mean())
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n, d.size))
    extreme = np.sum(np.abs((signs * d).mean(axis=1)) >= observed - 1e-12)
    return float((extreme + 1) / (n + 1))


def bootstrap_ci(
    diffs: Sequence[float], n: int = BOOTSTRAP, seed: int = SEED
) -> tuple[float, float]:
    """Paired bootstrap 95% interval for the mean per-question difference."""
    d = np.asarray(diffs, dtype=float)
    if d.size == 0:
        return (math.nan, math.nan)
    idx = np.random.default_rng(seed).integers(0, d.size, size=(n, d.size))
    means = d[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def holm(pvalues: Sequence[float | None]) -> list[float | None]:
    """Holm step-down adjusted p-values (None stays None)."""
    present = sorted((p, i) for i, p in enumerate(pvalues) if p is not None)
    m = len(present)
    out: list[float | None] = [None] * len(pvalues)
    running = 0.0
    for rank, (p, i) in enumerate(present):
        running = max(running, min(1.0, (m - rank) * p))
        out[i] = running
    return out


def _metric(row: dict[str, Any], column: str, key: str | None) -> float | None:
    v = row.get(column)
    if key is not None:
        v = json.loads(v or "{}").get(key)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def compare(arm: list[dict[str, Any]], ref: list[dict[str, Any]]) -> dict[str, Any]:
    """Paired comparison of one run's question rows with its comparison run's."""
    a = {r["qid"]: r for r in arm}
    b = {r["qid"]: r for r in ref}
    shared = sorted(set(a) & set(b))
    pairs = [
        (bool(a[q]["correct"]), bool(b[q]["correct"]))
        for q in shared
        if a[q]["correct"] is not None and b[q]["correct"] is not None
    ]
    wins = sum(1 for x, y in pairs if x and not y)
    losses = sum(1 for x, y in pairs if y and not x)
    acc_diffs = [float(x) - float(y) for x, y in pairs]
    out: dict[str, Any] = {
        "n_pairs": len(pairs),
        "delta_accuracy": float(np.mean(acc_diffs)) if acc_diffs else math.nan,
        "wins": wins,
        "losses": losses,
        "p_accuracy": mcnemar_exact(wins, losses) if pairs else None,
    }
    lo, hi = bootstrap_ci(acc_diffs)
    out["ci_low"], out["ci_high"] = lo, hi
    for name, column, key in RETRIEVAL_METRICS:
        diffs = []
        for q in shared:
            if a[q].get("answer_type") == "unanswerable":
                continue
            x, y = _metric(a[q], column, key), _metric(b[q], column, key)
            if x is not None and y is not None:
                diffs.append(x - y)
        out[f"delta_{name}"] = float(np.mean(diffs)) if diffs else math.nan
        out[f"p_{name}"] = sign_flip_p(diffs) if diffs else None
    return out


def significance_rows(
    runs: list[dict[str, Any]], questions: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """One row per (run, comparison run): every run against base, and an arm that names a
    reference run (``run.reference``) against that run as well. Holm-adjusted within each
    comparison run, per metric."""
    by_name = {r["run_name"]: r for r in runs}
    base = next((r for r in runs if r.get("arm_factor") == "base"), None)
    rows: list[dict[str, Any]] = []
    for r in runs:
        refs = []
        if base is not None and r is not base:
            refs.append(base)
        ref_name = ((r.get("config") or {}).get("run") or {}).get("reference")
        if ref_name and ref_name in by_name and by_name[ref_name] is not r:
            ref = by_name[ref_name]
            if ref is not base:
                refs.append(ref)
        for ref in refs:
            c = compare(questions.get(r["run_hash"], []), questions.get(ref["run_hash"], []))
            rows.append(
                {"run": r["run_name"], "factor": r.get("arm_factor"), "vs": ref["run_name"], **c}
            )
    for vs in {row["vs"] for row in rows}:
        _add_holm([row for row in rows if row["vs"] == vs])
    return rows


def _add_holm(family: list[dict[str, Any]]) -> None:
    """Holm-adjust every metric's p-values within one family of comparisons, in place."""
    for m in ["accuracy"] + [name for name, _, _ in RETRIEVAL_METRICS]:
        for row, adj in zip(family, holm([row[f"p_{m}"] for row in family]), strict=True):
            row[f"p_{m}_holm"] = adj


def anchor_rows(
    runs: list[dict[str, Any]], questions: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Pipelines A, B and C, each against the naive baseline: the family the FINDINGS skeleton
    pre-specified ("the naive baseline anchors every comparison", 2026-09-18). Pipeline A is
    base; B and C are the ``pipeline`` arms. No other arm joins this family, and Holm is applied
    over these comparisons only, per metric. Empty without a naive baseline run."""
    naive = next((r for r in runs if r.get("arm_factor") == "baseline"), None)
    if naive is None:
        return []
    family = [r for r in runs if r.get("arm_factor") == "base"] + sorted(
        (r for r in runs if r.get("arm_factor") == "pipeline"),
        key=lambda r: ((r.get("config") or {}).get("pipeline") or "", r["run_name"]),
    )
    rows = []
    for r in family:
        c = compare(questions.get(r["run_hash"], []), questions.get(naive["run_hash"], []))
        rows.append(
            {
                "run": r["run_name"],
                "pipeline": (r.get("config") or {}).get("pipeline"),
                "vs": naive["run_name"],
                **c,
            }
        )
    _add_holm(rows)
    return rows

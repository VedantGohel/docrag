"""Paired significance tests in the report (D60): McNemar, sign-flip permutation, Holm."""

from __future__ import annotations

import json
import math
from typing import Any

import pytest

from docrag.eval.significance import (
    bootstrap_ci,
    compare,
    holm,
    mcnemar_exact,
    sign_flip_p,
    significance_rows,
)


def test_mcnemar_exact_matches_the_binomial_tail() -> None:
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(9, 0) == pytest.approx(2 / 2**9)  # 9 wins, no losses
    assert mcnemar_exact(10, 7) == mcnemar_exact(7, 10)  # two-sided, symmetric
    assert mcnemar_exact(10, 7) == pytest.approx(
        2 * sum(math.comb(17, i) for i in range(8)) / 2**17
    )
    assert mcnemar_exact(3, 3) == 1.0


def test_holm_steps_down_and_stays_monotone() -> None:
    assert holm([0.01, 0.04, 0.03, None]) == pytest.approx([0.03, 0.06, 0.06, None])
    assert holm([0.5, 0.5]) == [1.0, 1.0]
    assert holm([]) == []


def test_sign_flip_is_deterministic_and_sensible() -> None:
    assert sign_flip_p([0.0] * 20) == 1.0
    assert sign_flip_p([]) == 1.0
    strong = [0.2] * 30
    assert sign_flip_p(strong) < 0.001
    assert sign_flip_p(strong) == sign_flip_p(strong)  # fixed seed
    assert sign_flip_p([0.1, -0.1] * 15) > 0.5


def test_bootstrap_interval_brackets_the_mean() -> None:
    lo, hi = bootstrap_ci([1.0] * 9 + [0.0] * 141)
    assert lo <= 9 / 150 <= hi and lo >= 0
    assert all(math.isnan(x) for x in bootstrap_ci([]))


def _rows(correct: list[bool], recall: list[float], answer_type: str = "numeric") -> list[dict]:
    return [
        {
            "qid": f"q{i}",
            "answer_type": answer_type,
            "correct": c,
            "no_answer": False,
            "element_recall_json": json.dumps({"5": r}),
            "page_recall_json": json.dumps({"5": r}),
            "ndcg10": r,
            "mrr": r,
        }
        for i, (c, r) in enumerate(zip(correct, recall, strict=True))
    ]


def test_compare_pairs_questions_by_qid() -> None:
    ref = _rows([True] * 5 + [False] * 5, [0.5] * 10)
    arm = _rows([True] * 9 + [False], [0.7] * 10)
    c = compare(arm, list(reversed(ref)))  # order does not matter, qids do
    assert (c["n_pairs"], c["wins"], c["losses"]) == (10, 4, 0)
    assert c["delta_accuracy"] == pytest.approx(0.4)
    assert c["delta_element_recall@5"] == pytest.approx(0.2)
    assert c["p_accuracy"] == pytest.approx(mcnemar_exact(4, 0))


def test_rows_compare_every_arm_with_base_and_a_reference_arm_with_its_run() -> None:
    def run(name: str, factor: str, reference: str | None = None) -> dict[str, Any]:
        return {
            "run_name": name,
            "run_hash": name,
            "arm_factor": factor,
            "config": {"run": {"reference": reference}},
        }

    runs = [
        run("base", "base"),
        run("pipeline_B", "pipeline"),
        run("vision_colqwen", "vision_embedder", reference="pipeline_B"),
    ]
    q = {r["run_hash"]: _rows([True, False] * 5, [0.5] * 10) for r in runs}
    rows = significance_rows(runs, q)
    assert [(r["run"], r["vs"]) for r in rows] == [
        ("pipeline_B", "base"),
        ("vision_colqwen", "base"),
        ("vision_colqwen", "pipeline_B"),
    ]
    assert all(r["p_accuracy_holm"] == 1.0 for r in rows)  # identical answers

"""Metrics against hand-computed fixtures."""

from __future__ import annotations

import math

import pytest

from docrag.eval.metrics import (
    boolean_match,
    cohens_kappa,
    mrr,
    ndcg_at_k,
    numeric_match,
    parse_numbers,
    percentile,
    recall_at_k,
    refusal_correct,
    string_match,
)
from docrag.retrieve.fusion import fuse_results, rrf_rank, rrf_scores
from docrag.schemas import RetrievedItem


def _items(spec: list[tuple[str, list[str], list[int]]]) -> list[RetrievedItem]:
    return [
        RetrievedItem(
            chunk_id=cid,
            doc_id="D",
            score=1.0 / (i + 1),
            rank=i + 1,
            source="dense",
            element_ids=els,
            pages=pages,
        )
        for i, (cid, els, pages) in enumerate(spec)
    ]


RETRIEVED = _items(
    [
        ("c1", ["e9"], [9]),
        ("c2", ["e1", "e2"], [1]),
        ("c3", ["e7"], [7]),
        ("c4", ["e3"], [2]),
        ("c5", ["e8"], [8]),
    ]
)


def test_recall_at_k_element_and_page() -> None:
    gold_e, gold_p = ["e1", "e3", "e4"], [1, 2]
    # top-1 covers nothing; top-2 covers e1 (1/3); top-4 covers e1,e3 (2/3)
    assert recall_at_k(RETRIEVED, gold_e, 1) == 0.0
    assert recall_at_k(RETRIEVED, gold_e, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RETRIEVED, gold_e, 4) == pytest.approx(2 / 3)
    assert recall_at_k(RETRIEVED, gold_p, 2, level="page") == pytest.approx(0.5)
    assert recall_at_k(RETRIEVED, gold_p, 4, level="page") == pytest.approx(1.0)
    assert math.isnan(recall_at_k(RETRIEVED, [], 3))


def test_mrr_first_relevant_rank() -> None:
    assert mrr(RETRIEVED, ["e3"], [2]) == pytest.approx(1 / 4)
    assert mrr(RETRIEVED, ["e1"], [1]) == pytest.approx(1 / 2)
    assert mrr(RETRIEVED, ["zzz"], [99]) == 0.0
    # page fallback when no element annotations
    assert mrr(RETRIEVED, [], [7]) == pytest.approx(1 / 3)


def test_ndcg_hand_computed() -> None:
    # relevant at ranks 2 and 4 with 2 gold elements:
    # DCG = 1/log2(3) + 1/log2(5); IDCG = 1/log2(2) + 1/log2(3)
    dcg = 1 / math.log2(3) + 1 / math.log2(5)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg_at_k(RETRIEVED, ["e1", "e3"], [1, 2], k=10) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RETRIEVED, ["e1"], [1], k=1) == 0.0
    # three gold elements, only two findable within k -> IDCG still counts min(gold, k)=3 slots
    idcg3 = sum(1 / math.log2(i + 1) for i in range(1, 4))
    assert ndcg_at_k(RETRIEVED, ["e1", "e3", "e4"], [], k=10) == pytest.approx(dcg / idcg3)


def test_parse_numbers_financial_conventions() -> None:
    assert parse_numbers("$383.3 billion") == [383.3e9]
    assert parse_numbers("(1,234)") == [-1234.0]
    assert parse_numbers("grew 12.5% to 1,500") == [12.5, 1500.0]
    assert parse_numbers("-3.2") == [-3.2]
    assert parse_numbers("no numbers here") == []
    assert parse_numbers("$1.2M and 4k") == [1.2e6, 4000.0]


def test_numeric_match_with_tolerance_and_scale() -> None:
    assert numeric_match("Revenue was $383.3 billion", "383.3", None) is True
    assert (
        numeric_match("383,285 million", "383.3", tolerance=0.001) is True
    )  # 383285e6 / 1e9 = 383.285 within 0.1%
    assert numeric_match("The answer is 100", "105", tolerance=0.01) is False
    assert numeric_match("The answer is 100", "105", tolerance=0.05) is True
    assert numeric_match("about 0.0", "0", None) is True
    assert numeric_match("nothing", "5", None) is False
    assert numeric_match("5", "not a number", None) is None
    # last number wins
    assert numeric_match("from 100 to 120", "120", None) is True
    assert numeric_match("from 100 to 120", "100", None) is False


def test_boolean_and_string_match() -> None:
    assert boolean_match("Yes, it did.", "yes") is True
    assert boolean_match("No.", "true") is False
    assert boolean_match("unclear", "yes") is False
    assert boolean_match("yes", "maybe") is None
    assert string_match("The auditor is Ernst & Young LLP.", "Ernst & Young") is True
    assert string_match("Deloitte", "Ernst & Young") is False


def test_refusal_accuracy() -> None:
    assert refusal_correct(True, "unanswerable") is True
    assert refusal_correct(False, "unanswerable") is False
    assert refusal_correct(False, "numeric") is True
    assert refusal_correct(True, "numeric") is False


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([10], 0.95) == 10
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == pytest.approx(9.55)


def test_cohens_kappa() -> None:
    assert cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    # classic textbook example: po=0.7, pe=0.5 -> kappa=0.4
    a = [1] * 5 + [0] * 5
    b = [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]  # agree on 7 of 10; b has six 1s -> pe = 0.5
    assert cohens_kappa(a, b) == pytest.approx(0.4)
    with pytest.raises(ValueError):
        cohens_kappa([1], [1, 0])


# ---------------------------------------------------------------------------------------
# RRF
# ---------------------------------------------------------------------------------------


def test_rrf_scores_hand_computed() -> None:
    s = rrf_scores([["a", "b", "c"], ["b", "a", "d"]], k=60)
    assert s["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert s["c"] == pytest.approx(1 / 63)
    assert s["d"] == pytest.approx(1 / 63)
    ranked = [cid for cid, _ in rrf_rank([["a", "b", "c"], ["b", "a", "d"]], k=60)]
    assert ranked[:2] == ["a", "b"]  # tie broken by id
    assert set(ranked[2:]) == {"c", "d"}


def test_rrf_item_in_both_lists_beats_single_list_top() -> None:
    ranked = rrf_rank([["x", "y"], ["y", "z"]], k=1)
    assert ranked[0][0] == "y"  # 1/3 + 1/2 > 1/2


def test_rrf_weights_and_duplicates() -> None:
    s = rrf_scores([["a", "a", "b"]], k=10)
    assert s["a"] == pytest.approx(1 / 11)  # duplicates ignored
    s = rrf_scores([["a"], ["b"]], k=10, weights=[2.0, 1.0])
    assert s["a"] == pytest.approx(2 / 11) and s["b"] == pytest.approx(1 / 11)
    with pytest.raises(ValueError):
        rrf_scores([["a"]], k=0)


def test_fuse_results_reranks_and_keeps_metadata() -> None:
    dense = _items([("c1", ["e1"], [1]), ("c2", ["e2"], [2]), ("c3", ["e3"], [3])])
    sparse = _items([("c3", ["e3"], [3]), ("c1", ["e1"], [1]), ("c9", ["e9"], [9])])
    fused = fuse_results([dense, sparse], k=60, top_n=3)
    ids = [f.chunk_id for f in fused]
    assert ids[0] in {"c1", "c3"} and set(ids[:2]) == {"c1", "c3"}
    assert [f.rank for f in fused] == [1, 2, 3]
    assert all(f.source == "fused" for f in fused)
    assert fused[0].element_ids  # metadata preserved

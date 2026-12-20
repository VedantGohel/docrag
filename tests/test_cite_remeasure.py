"""The citation re-measure (PROGRESS.md D71) with fakes: no model, no key, no API call."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from docrag.eval import cite_remeasure as cr
from docrag.generate.citations import verify_citations
from docrag.schemas import Answer, QueryResult

SHOWN = {"AAPL_2024:p38:table0", "AAPL_2024:p40:text1", "AAPL_2024:p40:text2"}

# question -> the citation strings the fake model writes. Session D's demo wrote the first
# form (D69).
CITES: dict[str, list[str]] = {
    "q1": ["element_id=AAPL_2024:p38:table0"],
    "q2": ["AAPL_2024:p38:table0"],
    "q3": ["[element_ids=AAPL_2024:p40:text1; AAPL_2024:p40:text2]"],
    "q4": ["AAPL_2024:p99:text0"],  # an id that was not shown: ungrounded either way
    "q5": [],
}


def test_citation_forms() -> None:
    assert cr.citation_forms(
        [
            "AAPL_2024:p38:table0",
            "element_id=AAPL_2024:p38:table0",
            "[element_ids=AAPL_2024:p40:text1; AAPL_2024:p40:text2]",
            "[AAPL_2024:p38:table0]",
            "'AAPL_2024:p38:table0'",
            "the income statement",
        ]
    ) == {"bare": 1, "tag": 2, "other_wrapped": 2, "no_id": 1}


def test_the_exact_check_is_the_sweeps() -> None:
    """``score_answer`` reproduces the check the sweep used (D69: exact string match)."""
    for raw in CITES.values():
        ans = Answer(answer="x", citations=raw)
        fixed = verify_citations(ans, SHOWN)
        exact = cr.score_answer(raw, "x", fixed.grounded)
        cited = list(dict.fromkeys(raw))
        assert exact["cited_exact"] == cited
        assert exact["grounded_exact"] == [c for c in cited if c in SHOWN]


def _fake_answer_one(g: Any, retriever: Any, answerer: Any) -> QueryResult:
    ans = Answer(answer=f"answer {g.qid}", citations=CITES[g.qid])
    return QueryResult(
        qid=g.qid,
        question=g.question,
        retrieved=[],
        answer=ans,
        citation_report=verify_citations(ans, SHOWN),
        latency_ms=1.0,
        cost_usd=0.01,
    )


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    import docrag.eval.quota_plan as qp
    import docrag.eval.runner as runner
    import docrag.generate.answerer as answerer
    import docrag.retrieve.router as router

    gold = [SimpleNamespace(qid=q, question=f"question {q}") for q in CITES]
    monkeypatch.setattr(runner, "load_goldset", lambda path: gold)
    monkeypatch.setattr(runner, "answer_one", _fake_answer_one)
    monkeypatch.setattr(router, "build_retriever", lambda cfg: object())
    monkeypatch.setattr(answerer, "Answerer", lambda cfg, retriever: object())
    monkeypatch.setattr(qp, "demo_cost_by_family", lambda cfg, questions=1: {"mistral": 0.02})


def _sweep_db(results: Path, run_hash: str) -> None:
    import duckdb

    results.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(results / "runs.duckdb"))
    con.execute("CREATE TABLE question_results (run_hash VARCHAR, qid VARCHAR, predicted VARCHAR)")
    con.executemany(
        "INSERT INTO question_results VALUES (?, ?, ?)",
        [(run_hash, "q1", "answer q1"), (run_hash, "q2", "a different answer")],
    )
    con.close()


def test_remeasure_scores_new_answers_both_ways(fakes: None, tmp_path: Path) -> None:
    from docrag.config import get_settings

    base_hash = cr.arm_config("base").run_hash()
    _sweep_db(get_settings().results_dir, base_hash)
    res = cr.remeasure(["base"], cap_usd=0.50, out_dir=tmp_path)
    s = res["arms"]["base"]
    assert res["complete"] and res["stopped"] is None
    assert s["n"] == s["questions"] == 5 and s["run_hash"] == base_hash == "8bb6ece876939dac"
    assert s["answers_with_citations"] == 4 and s["raw_citations"] == 4
    assert s["forms"] == {"bare": 2, "tag": 2, "other_wrapped": 0, "no_id": 0}
    # exact (the sweep's check): only q2 grounded; fixed (D69): q1, q2, q3 grounded
    assert s["citation_precision_exact"] == pytest.approx(1 / 4)
    assert s["citation_precision_fixed"] == pytest.approx(3 / 4)
    assert s["ungrounded_rate_exact"] == pytest.approx(3 / 5)
    assert s["ungrounded_rate_fixed"] == pytest.approx(1 / 5)
    assert (s["same_answer_text_as_sweep"], s["compared_with_sweep"]) == (1, 2)
    assert res["spent_usd"] == pytest.approx(0.05)
    rows = [json.loads(x) for x in (tmp_path / "citation_remeasure_answers.jsonl").open()]
    assert [r["raw_citations"] for r in rows] == list(CITES.values())  # kept as written
    md = (tmp_path / "citation_remeasure.md").read_text(encoding="utf-8")
    assert "re-measured after D69 (new answers)" in md
    assert "| base | 8bb6ece876939dac | 5/5 |" in md and "complete" in md
    assert json.loads((tmp_path / "citation_remeasure.json").read_text())["complete"] is True


def test_remeasure_stops_before_the_cap(fakes: None, tmp_path: Path) -> None:
    # $0.01 per answer, worst case $0.02 a question: a $0.035 cap lets two answers start
    # (0 + 0.02 and 0.01 + 0.02); the third (0.02 + 0.02) would pass it
    res = cr.remeasure(["base", "top_k_12"], cap_usd=0.035, out_dir=tmp_path)
    assert not res["complete"]
    assert res["arms"]["base"]["n"] == 2 and "top_k_12" not in res["arms"]
    assert res["spent_usd"] == pytest.approx(0.02) and "stopped before base q3" in res["stopped"]
    md = (tmp_path / "citation_remeasure.md").read_text(encoding="utf-8")
    assert "| base | 8bb6ece876939dac | 2/5 |" in md and "stopped before base q3" in md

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
    import docrag.eval.runner as runner
    import docrag.generate.answerer as answerer
    import docrag.retrieve.router as router

    gold = [SimpleNamespace(qid=q, question=f"question {q}") for q in CITES]
    monkeypatch.setattr(runner, "load_goldset", lambda path: gold)
    monkeypatch.setattr(runner, "answer_one", _fake_answer_one)
    monkeypatch.setattr(router, "build_retriever", lambda cfg: object())
    monkeypatch.setattr(answerer, "Answerer", lambda cfg, retriever: object())
    monkeypatch.setattr(cr, "question_worst_usd", lambda cfg: 0.02)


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
    assert s["complete"] and s["stopped"] is None and s["error"] is None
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
    rows = [json.loads(x) for x in (tmp_path / "citation_remeasure_base_answers.jsonl").open()]
    assert [r["raw_citations"] for r in rows] == list(CITES.values())  # kept as written
    # the other three arms have not run: the combined result says so
    assert not res["complete"] and res["not_run"] == ["top_k_12", "naive_baseline", "pipeline_C"]
    md = (tmp_path / "citation_remeasure.md").read_text(encoding="utf-8")
    assert "re-measured after D69 (new answers)" in md
    assert "| base | 8bb6ece876939dac | 5/5 |" in md and "- pipeline_C: not run" in md
    saved = json.loads((tmp_path / "citation_remeasure.json").read_text())
    assert saved["arms"]["base"]["complete"] is True and saved["complete"] is False


def test_the_four_headline_systems_in_session_d_order() -> None:
    """ADV-021 (D72): base, the serving default, the naive baseline and pipeline C, last."""
    assert cr.REMEASURE_ARMS == ("base", "top_k_12", "naive_baseline", "pipeline_C")
    assert cr.DEFAULT_CAP_USD == 0.75
    hashes = {a: cr.arm_config(a).run_hash() for a in cr.REMEASURE_ARMS}
    assert hashes == {
        "base": "8bb6ece876939dac",
        "top_k_12": "69f1d41182b637c2",
        "naive_baseline": "02bfcf5506620c97",
        "pipeline_C": "304e44739d48edfd",
    }


# The sweep's largest answer per arm (D72, D73), from the run files in results/runs/ on
# results-draft: answer-only cost (answers that were not judged), input tokens (prompt,
# context and images) and output tokens. The planning's bound ($0.001064 for base) was below
# two of the costs; top_k_12's inputs carried figure crops, which it does not count for A.
SWEEP_LARGEST_ANSWER_USD = {
    "base": 0.001128,
    "top_k_12": 0.001648,
    "naive_baseline": 0.000642,
    "pipeline_C": 0.001512,
}
SWEEP_LARGEST_INPUT_TOKENS = {
    "base": 7306,
    "top_k_12": 10777,
    "naive_baseline": 3982,
    "pipeline_C": 10448,
}
SWEEP_LARGEST_OUTPUT_TOKENS = 302


def test_the_per_answer_bound_covers_the_sweeps_largest_answers() -> None:
    from docrag.eval.quota_plan import demo_cost_by_family

    for arm, largest in SWEEP_LARGEST_ANSWER_USD.items():
        cfg = cr.arm_config(arm)
        bound = cr.question_worst_usd(cfg)
        assert bound > 2 * largest, (arm, bound, largest)
        assert bound > sum(demo_cost_by_family(cfg).values())  # never below the planning's
        assert cr.answer_input_bound_tokens(cfg) > 2 * SWEEP_LARGEST_INPUT_TOKENS[arm], arm
        assert cr.answer_output_bound_tokens(cfg) > 3 * SWEEP_LARGEST_OUTPUT_TOKENS


def test_pipeline_a_counts_its_figure_crops() -> None:
    """The answerer attaches up to max_crops figure crops in pipeline A too (D73)."""
    base = cr.arm_config("base")
    text_only = base.model_copy(
        update={"generation": base.generation.model_copy(update={"include_page_crops": False})}
    )
    extra = cr.answer_input_bound_tokens(base) - cr.answer_input_bound_tokens(text_only)
    images = base.generation.max_crops * base.answerer_model.limits.image_tokens_estimate
    assert extra == round(images * cr.INPUT_MARGIN) > 0


def test_remeasure_stops_before_the_cap(fakes: None, tmp_path: Path) -> None:
    # $0.01 per answer, worst case $0.02 a question: a $0.035 cap lets two answers start
    # (0 + 0.02 and 0.01 + 0.02); the third (0.02 + 0.02) would pass it
    res = cr.remeasure(["base", "top_k_12"], cap_usd=0.035, out_dir=tmp_path)
    assert not res["complete"]
    base = res["arms"]["base"]
    assert base["n"] == 2 and not base["complete"] and "top_k_12" not in res["arms"]
    assert res["spent_usd"] == pytest.approx(0.02) and "stopped before base q3" in base["stopped"]
    md = (tmp_path / "citation_remeasure.md").read_text(encoding="utf-8")
    assert "| base | 8bb6ece876939dac | 2/5 |" in md and "stopped before base q3" in md


def test_the_cap_covers_every_arm_across_steps(fakes: None, tmp_path: Path) -> None:
    """Each arm is its own Session D step (its own process): the next arm counts what the
    arms before it spent, from their files."""
    first = cr.remeasure_arm("base", cap_usd=0.095, out_dir=tmp_path)
    assert first["complete"] and first["cost_usd"] == pytest.approx(0.05)
    # $0.05 already spent: answers start at 0.07, 0.08 and 0.09; the fourth (0.10) would not
    second = cr.remeasure_arm("top_k_12", cap_usd=0.095, out_dir=tmp_path)
    assert second["n"] == 3 and "stopped before top_k_12 q4" in second["stopped"]
    # running an arm again replaces its own spend, not the others'
    assert cr.spent_by_other_arms(tmp_path, "top_k_12") == pytest.approx(0.05)
    assert cr.spent_by_other_arms(tmp_path, "base") == pytest.approx(0.03)


def test_a_failed_arm_keeps_the_others(
    fakes: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docrag.retrieve.router as router

    def build(cfg: Any) -> object:
        if cfg.run.name == "naive_baseline":
            raise FileNotFoundError("index meta.json is missing")
        return object()

    monkeypatch.setattr(router, "build_retriever", build)
    res = cr.remeasure(["base", "naive_baseline", "pipeline_C"], cap_usd=0.50, out_dir=tmp_path)
    failed = res["arms"]["naive_baseline"]
    assert failed["error"] == "FileNotFoundError: index meta.json is missing"
    assert failed["n"] == 0 and not failed["complete"] and failed["cost_usd"] == 0
    assert res["arms"]["base"]["complete"] and res["arms"]["pipeline_C"]["complete"]
    md = (tmp_path / "citation_remeasure.md").read_text(encoding="utf-8")
    assert "- naive_baseline failed: FileNotFoundError" in md and "- top_k_12: not run" in md


def test_a_quota_stop_is_recorded_then_stops(
    fakes: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import docrag.eval.runner as runner
    from docrag.utils.usage import QuotaStop

    def billing(g: Any, retriever: Any, answerer: Any) -> QueryResult:
        if g.qid == "q3":
            raise QuotaStop("mistral: billing limit reached")
        return _fake_answer_one(g, retriever, answerer)

    monkeypatch.setattr(runner, "answer_one", billing)
    with pytest.raises(QuotaStop):
        cr.remeasure_arm("base", cap_usd=0.50, out_dir=tmp_path)
    saved = json.loads((tmp_path / "citation_remeasure_base.json").read_text())
    assert saved["n"] == 2 and "QuotaStop" in saved["stopped"] and not saved["complete"]


def test_the_cli_exits_5_when_an_arm_does_not_complete(
    fakes: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5 is "some runs failed" (D60), which the Kaggle runner does not treat as a stop."""
    from typer.testing import CliRunner

    import docrag.retrieve.router as router
    from docrag.cli import EXIT_CODE_RUNS_FAILED, app
    from docrag.config import get_settings

    def build(cfg: Any) -> object:
        if cfg.run.name == "pipeline_C":
            raise RuntimeError("out of memory")
        return object()

    monkeypatch.setattr(router, "build_retriever", build)
    ok = CliRunner().invoke(app, ["cite-remeasure", "--arm", "base"])
    assert ok.exit_code == 0, ok.output
    bad = CliRunner().invoke(app, ["cite-remeasure", "--arm", "pipeline_C"])
    assert bad.exit_code == EXIT_CODE_RUNS_FAILED == 5, bad.output
    assert "FAILED: RuntimeError: out of memory" in " ".join(bad.output.split())
    tables = get_settings().results_dir / "tables"
    saved = json.loads((tables / "citation_remeasure.json").read_text())
    assert saved["arms"]["base"]["complete"] and saved["arms"]["pipeline_C"]["error"]


def test_index_keep_going_exits_5_on_a_failed_build(monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    import docrag.eval.runner as runner
    from docrag.cli import app

    def fail(cfg: Any, stub: bool = False) -> None:
        raise FileNotFoundError("page vectors of colsmol-256m are missing")

    monkeypatch.setattr(runner, "ensure_indexes", fail)
    kept = CliRunner().invoke(app, ["index", "--arm", "pipeline_C", "--keep-going"])
    assert kept.exit_code == 5 and "index FAILED: FileNotFoundError" in " ".join(
        kept.output.split()
    )
    plain = CliRunner().invoke(app, ["index", "--arm", "pipeline_C"])
    assert plain.exit_code == 1 and isinstance(plain.exception, FileNotFoundError)

"""Judge validation (kappa) and chart ground-truth scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.eval import results_db
from docrag.eval.chart_labels import (
    compare_tables,
    run_labeling,
    sample_charts,
    score_labels,
    write_results,
)
from docrag.eval.judge_validation import (
    compute_kappa,
    sample_for_validation,
    write_report,
)
from docrag.eval.judge_validation import (
    run_labeling as run_judge_labeling,
)
from docrag.schemas import ParsedDocument, QuestionScore, RunSummary


def test_compare_tables_counts() -> None:
    vlm = [["Quarter", "Revenue"], ["Q1", "300"], ["Q2", "330"], ["Q3", "310"], ["Q9", "999"]]
    truth = [["Quarter", "Revenue"], ["Q1", "300"], ["Q2", "320"], ["Q3", "310"], ["Q4", "350"]]
    s = compare_tables(vlm, truth, tol=0.02)
    assert s["n_values"] == 3 and s["n_within_tol"] == 2 and s["n_wrong"] == 1
    assert s["n_fabricated"] == 1 and s["n_missing"] == 1
    assert s["hallucination_rate"] == pytest.approx(2 / 4)
    assert s["mean_abs_rel_err"] == pytest.approx((0 + 10 / 320 + 0) / 3, abs=1e-4)


def test_compare_tables_non_numeric_and_empty() -> None:
    s = compare_tables([["A", "B"], ["x", "yes"]], [["A", "B"], ["x", "no"]])
    assert s["n_wrong"] == 1 and s["hallucination_rate"] == 1.0
    s2 = compare_tables([], [["A", "B"], ["x", "1"]])
    assert s2["n_missing"] == 1 and s2["hallucination_rate"] is None


def test_score_labels_by_type() -> None:
    labels = {
        "D:p1:figure0": {
            "doc_id": "D",
            "chart_type": "line",
            "vlm_table": [["y", "v"], ["2023", "10"], ["2024", "12"]],
            "truth_table": [["y", "v"], ["2023", "10"], ["2024", "15"]],
        },
        "D:p2:figure0": {
            "doc_id": "D",
            "chart_type": "pie",
            "vlm_table": [["seg", "pct"], ["a", "50"]],
            "truth_table": [["seg", "pct"], ["a", "50"], ["b", "50"]],
        },
    }
    _, rows = score_labels(labels)
    assert {r["chart_type"] for r in rows} == {"line", "pie"}
    line = next(r for r in rows if r["chart_type"] == "line")
    assert line["hallucination_rate"] == pytest.approx(0.5) and line["n_charts"] == 1
    pie = next(r for r in rows if r["chart_type"] == "pie")
    assert pie["hallucination_rate"] == 0.0 and pie["missing_rate"] == pytest.approx(0.5)


def test_chart_labeling_scripted(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    charts = sample_charts([parsed_doc], n=5, seed=1)
    assert [c.element_id for c in charts] == ["TEST_2024:p2:figure1"]
    answers = iter(["", "325", "x", "", "+ Q5, 400", ""])
    labels = run_labeling(
        cfg,
        n=5,
        ask=lambda p, **kw: next(answers),
        opener=lambda p: None,
        labels_path=tmp_path / "labels.json",
        parsed_docs=[parsed_doc],
    )
    lab = labels["TEST_2024:p2:figure1"]
    assert lab["truth_table"] == [
        ["Quarter", "Revenue"],
        ["Q1", "300"],
        ["Q2", "325"],
        ["Q4", "350"],
        ["Q5", "400"],
    ]
    out = write_results(
        labels, tol=0.02, db_path=tmp_path / "r.duckdb", out_dir=tmp_path / "tables"
    )
    assert out.exists() and (tmp_path / "tables" / "chart_hallucination.json").exists()
    con = results_db.connect(tmp_path / "r.duckdb")
    assert con.execute("SELECT count(*) FROM chart_hallucination").fetchone()[0] == 1
    con.close()


def test_kappa_report_and_labeling_cli(tmp_path: Path) -> None:
    db = tmp_path / "runs.duckdb"
    scores = [
        QuestionScore(
            qid=f"q{i}",
            category="text_lookup",
            answer_type="string",
            difficulty="easy",
            predicted=f"p{i}",
            gold=f"g{i}",
            correct=bool(i % 2),
            judge_score=float(i % 2),
            judge_rationale="r",
        )
        for i in range(10)
    ]
    summary = RunSummary(
        run_hash="abc",
        run_name="base",
        arm_factor="base",
        arm_kind="base",
        config={},
        n_questions=10,
        metrics={},
        per_category={},
        latency_p50_ms=1,
        latency_p95_ms=2,
        cost_usd=0,
        index_size_mb=0,
        ingest_seconds=0,
        started_at="",
        finished_at="",
    )
    results_db.upsert_run(summary, scores, path=db)
    sample = sample_for_validation("abc", n=6, seed=1, db_path=db)
    assert len(sample) == 6 and all(s["judge_score"] is not None for s in sample)
    # human agrees with the judge except on one item
    decisions = iter(
        ["y" if (s["judge_score"] == 1.0) != (k == 0) else "n" for k, s in enumerate(sample)]
    )
    labels = run_judge_labeling(
        "abc",
        n=6,
        seed=1,
        ask=lambda p, **kw: next(decisions),
        db_path=db,
        labels_path=tmp_path / "labels.json",
    )
    rep = compute_kappa(labels)
    assert rep["n"] == 6 and rep["agreement"] == pytest.approx(5 / 6, abs=1e-3)
    assert -1.0 <= rep["kappa"] <= 1.0
    md = write_report(labels, "abc", out_dir=tmp_path / "tables")
    assert "Cohen's kappa" in md.read_text(encoding="utf-8")
    assert compute_kappa({})["kappa"] is None


def _judged_run(db: Path, n: int = 10) -> None:
    scores = [
        QuestionScore(
            qid=f"q{i}",
            category="text_lookup",
            answer_type="string",
            difficulty="easy",
            predicted=f"p{i}",
            gold=f"g{i}",
            correct=bool(i % 2),
            judge_score=float(i % 2),
            judge_rationale=f"judge reason {i}",
        )
        for i in range(n)
    ]
    summary = RunSummary(
        run_hash="abc", run_name="base", arm_factor="base", arm_kind="base", config={},
        n_questions=n, metrics={}, per_category={}, latency_p50_ms=1, latency_p95_ms=2,
        cost_usd=0, index_size_mb=0, ingest_seconds=0, started_at="", finished_at="",
    )  # fmt: skip
    results_db.upsert_run(summary, scores, path=db)


def test_the_blind_sample_never_shows_the_judge(tmp_path: Path) -> None:
    from docrag.eval.judge_validation import write_blind_sample

    db = tmp_path / "runs.duckdb"
    _judged_run(db)
    questions = {f"q{i}": f"question {i}?" for i in range(10)}
    path = write_blind_sample("abc", tmp_path / "blind.jsonl", questions, n=6, seed=1, db_path=db)
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    sample = sample_for_validation("abc", n=6, seed=1, db_path=db)
    assert [r["qid"] for r in rows] == [s["qid"] for s in sample]
    assert all(r["question"] == questions[r["qid"]] for r in rows)
    text = path.read_text(encoding="utf-8")
    assert "judge" not in text and "correct" not in text  # no verdict, score or rationale


def test_assist_mode_shows_the_suggestion_and_the_author_types_every_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from docrag.eval.judge_validation import JudgePrescreenRecord

    db = tmp_path / "runs.duckdb"
    _judged_run(db)
    sample = sample_for_validation("abc", n=4, seed=1, db_path=db)
    pre = tmp_path / "judge_prescreen.jsonl"
    with pytest.raises(FileNotFoundError, match="pre-screen"):
        run_judge_labeling(
            "abc",
            n=4,
            seed=1,
            ask=lambda p, **kw: "y",
            db_path=db,
            labels_path=tmp_path / "l.json",
            assist=True,
            prescreen_path=pre,
        )
    recs = [
        JudgePrescreenRecord(item=s["qid"], suggestion="incorrect", reasons=[f"why {s['qid']}"])
        for s in sample
    ]
    pre.write_text(recs[0].model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no suggestion for 3 items"):
        run_judge_labeling(
            "abc",
            n=4,
            seed=1,
            ask=lambda p, **kw: "y",
            db_path=db,
            labels_path=tmp_path / "l.json",
            assist=True,
            prescreen_path=pre,
        )
    pre.write_text("".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8")
    keys = iter(["", "x", "y", "n", "y", "n"])  # Enter alone and a wrong key ask again
    asked: list[dict[str, object]] = []

    def ask(prompt: str, **kw: object) -> str:
        asked.append(kw)
        return next(keys)

    labels = run_judge_labeling("abc", n=4, seed=1, ask=ask, db_path=db,
                                labels_path=tmp_path / "l.json", assist=True, prescreen_path=pre,
                                questions={s["qid"]: f"Q {s['qid']}?" for s in sample})  # fmt: skip
    assert all("default" not in kw for kw in asked)  # no default in assist mode
    assert [labels[s["qid"]]["human_correct"] for s in sample] == [True, False, True, False]
    assert all(v["suggested"] == "incorrect" for v in labels.values())  # recorded, not used
    out = capsys.readouterr().out
    assert "pre-screen suggests" in out and f"why {sample[0]['qid']}" in out
    assert f"Q {sample[0]['qid']}?" in out
    assert "judge reason" not in out  # the judge's rationale is never shown

"""Judge validation (METHODOLOGY section 6, PROGRESS.md D64): a frozen sample of distinct judged
answers from every run, labeled without the judge's verdict, scored only afterwards."""

from __future__ import annotations

import json
import os
import stat
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from docrag.eval import judge_validation as jv
from docrag.eval import results_db
from docrag.schemas import QuestionScore, RunSummary

Answers = dict[str, tuple[str, float | None]]  # qid -> (prediction, judge score; None: no-answer)


def _run(db: Path, run_hash: str, name: str, answers: Answers, pipeline: str = "A") -> None:
    scores = [
        QuestionScore(
            qid=qid, category="text_lookup", answer_type="string", difficulty="easy",
            predicted=pred, gold=f"gold {qid}", correct=bool(js),
            judge_score=js, judge_rationale=f"judge reason {qid}",
            no_answer=js is None,
        )
        for qid, (pred, js) in answers.items()
    ]  # fmt: skip
    summary = RunSummary(
        run_hash=run_hash, run_name=name, arm_factor="x", arm_kind="arm",
        config={"pipeline": pipeline}, n_questions=len(scores), metrics={}, per_category={},
        latency_p50_ms=1, latency_p95_ms=2, cost_usd=0, index_size_mb=0, ingest_seconds=0,
        started_at="", finished_at="",
    )  # fmt: skip
    results_db.upsert_run(summary, scores, path=db)


RUNS = {"base": "h1", "chart_none": "h2", "generator_alt": "h3", "pipeline_B": "h4"}
QUESTIONS = {f"q{i}": f"question {i}?" for i in range(8)}


def _sweep(db: Path) -> None:
    same = {f"q{i}": (f"Answer {i}", float(i % 2)) for i in range(8)}
    _run(db, "h1", "base", same)
    # the same answers up to case and spacing: the same 8 items
    _run(
        db,
        "h2",
        "chart_none",
        {q: (f"  answer   {p.split()[1]} ", s) for q, (p, s) in same.items()},
    )
    _run(db, "h3", "generator_alt", {f"q{i}": (f"other {i}", 1.0) for i in range(8)})
    _run(db, "h4", "pipeline_B", {f"q{i}": (f"page {i}", 0.0) for i in range(8)}, pipeline="B")


def _frozen(tmp_path: Path, n: int = 10) -> tuple[Path, Path, list[jv.SampleItem], str]:
    db = tmp_path / "runs.duckdb"
    _sweep(db)
    items, info = jv.draw_sample(RUNS, QUESTIONS, n=n, db_path=db)
    out = tmp_path / "jv"
    jv.freeze_sample(items, info, RUNS, out_dir=out, db_path=db)
    _, manifest = jv.load_sample(out)
    return db, out, items, manifest["sha256"]


def test_the_sample_is_drawn_only_when_every_run_of_the_sweep_is_in(tmp_path: Path) -> None:
    db = tmp_path / "runs.duckdb"
    _sweep(db)
    with pytest.raises(jv.JudgeValidationError, match=r"missing \['top_k_3'\]"):
        jv.draw_sample({**RUNS, "top_k_3": "h9"}, QUESTIONS, db_path=db)
    with pytest.raises(jv.JudgeValidationError, match=r"different run ID \['base'\]"):
        jv.draw_sample({**RUNS, "base": "hX"}, QUESTIONS, db_path=db)


def test_the_pool_merges_normalized_answers_leaves_out_no_answers_and_caps_each_run(
    tmp_path: Path,
) -> None:
    db = tmp_path / "runs.duckdb"
    _sweep(db)
    _run(db, "h5", "top_k_3", {"q0": ("", None), "q1": ("x", None)})  # two no-answers
    runs = {**RUNS, "top_k_3": "h5"}
    pool, counts = jv.pool_answers(results_db.fetch_runs(db), db)
    assert counts["no_answers_left_out"] == 2 and counts["judged_answers"] == 32
    assert counts["distinct_items"] == len(pool) == 24  # base and chart_none: the same 8
    assert jv.item_key("q1", "  Answer   1 ") == jv.item_key("q1", "answer 1")
    with pytest.raises(jv.JudgeValidationError, match="only 12 of 50"):
        jv.draw_sample(runs, QUESTIONS, n=50, db_path=db)  # 4 runs with answers x 3
    items, info = jv.draw_sample(runs, QUESTIONS, n=12, db_path=db)
    assert len({it.item for it in items}) == 12
    assert max(Counter(it.run_name for it in items).values()) == 3
    assert "top_k_3" not in {it.run_name for it in items}
    shared = [it for it in items if it.predicted.strip().lower().startswith("answer")]
    assert shared and all([p.run_name for p in it.runs] == ["base", "chart_none"] for it in shared)
    assert all(it.item == jv.item_key(it.qid, it.predicted) for it in items)
    assert {it.family for it in items if it.run_name == "pipeline_B"} <= {"vision arms"}
    assert info["families"] == dict(sorted(Counter(it.family for it in items).items()))
    again, _ = jv.draw_sample(runs, QUESTIONS, n=12, db_path=db)
    assert again == items  # seeded


def test_the_frozen_sample_holds_no_verdict_and_is_never_drawn_again(tmp_path: Path) -> None:
    db, out, items, sha = _frozen(tmp_path)
    sample = out / jv.SAMPLE_FILE
    text = sample.read_text(encoding="utf-8")
    assert "judge" not in text and "score" not in text and "correct" not in text
    assert not os.access(sample, os.W_OK)  # read-only
    manifest = json.loads((out / jv.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert manifest["n"] == 10 and manifest["seed"] == 42 and manifest["per_run_cap"] == 3
    assert manifest["runs"] == dict(sorted(RUNS.items())) and len(sha) == 64
    with pytest.raises(jv.JudgeValidationError, match="never drawn again"):
        jv.freeze_sample(items, {}, RUNS, out_dir=out, db_path=db)
    os.chmod(sample, stat.S_IWRITE | stat.S_IREAD)
    sample.write_text(text.replace("question", "Question"), encoding="utf-8")
    with pytest.raises(jv.JudgeValidationError, match="changed after it was frozen"):
        jv.load_sample(out)


def _prescreen(out: Path, items: list[jv.SampleItem], sha: str, **over: Any) -> Path:
    path = out / jv.PRESCREEN_FILE
    recs = [
        jv.JudgePrescreenRecord(
            item=it.item, sample_sha256=sha, suggestion="incorrect", reasons=[f"why {it.qid}"],
        ).model_copy(update=over)
        for it in items
    ]  # fmt: skip
    path.write_text("".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8")
    return path


def test_assist_shows_no_verdict_and_the_author_types_every_label(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, out, items, sha = _frozen(tmp_path, n=4)

    def label(keys: list[str]) -> dict[str, dict[str, Any]]:
        it = iter(keys)
        return jv.run_labeling(out_dir=out, ask=lambda p, **kw: next(it), assist=True)

    with pytest.raises(jv.JudgeValidationError, match="needs the pre-screen"):
        label(["y"])
    _prescreen(out, items, "0" * 64)
    with pytest.raises(jv.JudgeValidationError, match="not the frozen sample"):
        label(["y"])
    _prescreen(out, items[:3], sha)
    with pytest.raises(jv.JudgeValidationError, match="no suggestion for 1 items"):
        label(["y"])
    _prescreen(out, items, sha)
    capsys.readouterr()
    keys = iter(["", "x", "y", "n", "y", "n"])  # Enter alone and a wrong key ask again
    asked: list[dict[str, object]] = []

    def ask(prompt: str, **kw: object) -> str:
        asked.append(kw)
        return next(keys)

    labels = jv.run_labeling(out_dir=out, ask=ask, assist=True, labeler="owner")
    assert all("default" not in kw for kw in asked)
    assert [labels[it.item]["human_correct"] for it in items] == [True, False, True, False]
    stored = json.loads((out / jv.LABELS_FILE).read_text(encoding="utf-8"))
    assert stored == labels
    assert all(set(v) == {"human_correct", "labeler", "at"} for v in stored.values())
    shown = capsys.readouterr().out
    assert "pre-screen suggests" in shown and f"why {items[0].qid}" in shown
    assert QUESTIONS[items[0].qid] in shown and "predicted:" in shown and "gold:" in shown
    assert "judge" not in shown.lower()  # no verdict, no rationale
    assert not any(name in shown for name in RUNS)  # nor the run


def test_labeling_resumes_and_the_verdicts_are_joined_only_when_scoring(tmp_path: Path) -> None:
    db, out, items, sha = _frozen(tmp_path)
    _prescreen(out, items, sha)  # every suggestion: "incorrect"
    first = iter(["y", "s", "n", "q"])
    labels = jv.run_labeling(out_dir=out, ask=lambda p, **kw: next(first))
    assert len(labels) == 2  # y, skip, n, then quit
    pending = [it for it in items if it.item not in labels]
    asked: list[str] = []

    def ask(prompt: str, **kw: object) -> str:
        asked.append(prompt)
        return "y"

    labels = jv.run_labeling(out_dir=out, ask=ask)
    assert len(asked) == len(pending) == len(items) - 2 and len(labels) == len(items)
    assert not (tmp_path / "tables").exists()  # nothing is scored while labeling
    report, paths = jv.score(out_dir=out, db_path=db, tables_dir=tmp_path / "tables")
    rows = jv.join_verdicts(items, labels, {}, db)
    o = report["overall"]
    assert o["n"] == len(items) == sum(o["confusion"].values())
    assert o["agree"] == sum(r["human_correct"] == r["judge_correct"] for r in rows)
    assert o["labels"]["judge"]["correct"] == sum(r["judge_correct"] for r in rows)
    assert o["labels"]["author"]["correct"] == sum(r["human_correct"] for r in rows)
    assert o["confusion"]["tp"] + o["confusion"]["fn"] == o["labels"]["author"]["correct"]
    lo, hi = o["agreement_ci95"]
    assert lo <= o["agreement"] <= hi and o["kappa"] is not None
    s = report["suggestions"]
    assert s["n"] == len(items) and s["changed"] == o["labels"]["author"]["correct"]
    fam = report["families"]
    assert list(fam) == list(jv.FAMILIES) and sum(d["n"] for d in fam.values()) == len(items)
    assert all(("agreement" in d) == (d["n"] >= jv.MIN_FAMILY_N) for d in fam.values())
    assert fam["vision arms"]["n"] == sum(it.run_name == "pipeline_B" for it in items)
    md = paths[0].read_text(encoding="utf-8")
    assert "Wilson 95% CI" in md and "Cohen's kappa" in md and "| vision arms |" in md
    # docrag report rebuilds the same tables from the rows stored in the results database
    assert jv.summarize(jv.rows_from_db(db)) == report


def test_wilson_interval_and_too_few_labels() -> None:
    lo, hi = jv.wilson_interval(45, 50) or (0.0, 0.0)
    assert lo == pytest.approx(0.7864, abs=1e-3) and hi == pytest.approx(0.9565, abs=1e-3)
    assert jv.wilson_interval(0, 0) is None
    assert jv.wilson_interval(10, 10) == (pytest.approx(0.7225, abs=1e-3), pytest.approx(1.0))
    one = [{"human_correct": True, "judge_correct": True, "family": "text pipelines",
            "run_name": "base"}]  # fmt: skip
    rep = jv.compute_agreement(one)
    assert rep["kappa"] is None and "not enough labels" in rep["verdict"]
    assert jv.summarize([])["overall"]["n"] == 0


def test_the_command_refuses_to_draw_early_and_to_score_without_a_sample(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from docrag.cli import app
    from docrag.config import get_settings

    assert tmp_path in get_settings().runs_db.parents  # a temp results database
    result = CliRunner().invoke(app, ["judge-validate", "--draw"])
    assert isinstance(result.exception, jv.JudgeValidationError)
    assert "0 runs there, 26 expected" in str(result.exception)
    assert not jv.validation_dir().exists()
    result = CliRunner().invoke(app, ["judge-validate", "--score"])
    assert isinstance(result.exception, jv.JudgeValidationError)
    assert "no frozen sample" in str(result.exception)

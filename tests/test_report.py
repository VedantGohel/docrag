"""`docrag report` over a synthetic results database.

The database is built in a temp directory and covers every arm, all six question categories,
the chart-hallucination table, judge-validation labels and the systems columns. The test then
checks that the report produces every table and figure ``docs/FINDINGS.md`` refers to.
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import (
    DEFAULT_BASE_CONFIG,
    FACTOR_GROUPS,
    REPO_ROOT,
    arm_factor,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.eval import results_db
from docrag.eval.chart_labels import CHART_TYPES
from docrag.eval.judge_validation import compute_agreement
from docrag.eval.report import KEY_METRICS, SYSTEMS_COLUMNS, SYSTEMS_NOTE, build_report
from docrag.eval.significance import holm
from docrag.gate import OPTIONAL_ARMS
from docrag.schemas import CATEGORIES, QuestionScore, RunSummary

FINDINGS = REPO_ROOT / "docs" / "FINDINGS.md"
ANSWER_TYPE = {
    "text_lookup": "string",
    "table_lookup": "numeric",
    "chart_reading": "numeric",
    "multi_hop": "string",
    "numeric_computation": "numeric",
    "unanswerable": "unanswerable",
}


def _metrics(rng: random.Random, n: int) -> dict[str, float]:
    m = {k: round(rng.uniform(0.2, 0.95), 4) for k, _ in KEY_METRICS}
    m.update({k: round(rng.uniform(0.2, 0.95), 4) for k in ("page_recall@1", "page_recall@3")})
    m["n"] = float(n)
    m["latency_p50_ms"], m["latency_p95_ms"] = 900.0 + rng.random() * 400, 2500.0
    m["input_tokens_per_query"] = round(rng.uniform(2500, 5500), 1)
    m["output_tokens_per_query"] = round(rng.uniform(80, 200), 1)
    m["tokens_per_query"] = m["input_tokens_per_query"] + m["output_tokens_per_query"]
    m["judge_tokens_per_query"] = round(rng.uniform(40, 120), 1)
    m["cost_per_query_usd"] = 0.0
    return m


def all_arm_files() -> list[Path]:
    """The sweep's arms plus the optional ones (the vision arm), so the report covers both."""
    return list_ablation_files() + sorted(OPTIONAL_ARMS.glob("*.yaml"))


def build_synthetic_db(db: Path) -> dict[str, Any]:
    """Runs for base + every arm file, per-question rows for the base run, a chart-hallucination
    table over several chart types, and judge-validation labels. Returns what was written."""
    rng = random.Random(7)
    base_cfg = load_config(DEFAULT_BASE_CONFIG, inline={"run.arm_kind": "base"})
    arms = [("base", "base", base_cfg)]
    for f in all_arm_files():
        cfg = load_config(DEFAULT_BASE_CONFIG, [f])
        arms.append((cfg.run.name, arm_factor(DEFAULT_BASE_CONFIG, base_cfg, cfg), cfg))
    per_cat_n = {c: 5 for c in CATEGORIES}
    n = sum(per_cat_n.values())
    base_scores: list[QuestionScore] = []
    for name, factor, cfg in arms:
        scores = []
        for cat in CATEGORIES:
            for i in range(per_cat_n[cat]):
                judged = ANSWER_TYPE[cat] == "string"
                ok = rng.random() < 0.7
                scores.append(
                    QuestionScore(
                        qid=f"{cat}-{i}",
                        category=cat,
                        answer_type=ANSWER_TYPE[cat],
                        difficulty="medium",
                        predicted="predicted",
                        gold="gold",
                        correct=ok,
                        judge_score=(1.0 if ok else 0.0) if judged else None,
                        judge_rationale="synthetic" if judged else None,
                        latency_ms=1000.0,
                        input_tokens=4000,
                        output_tokens=120,
                    )
                )
        if name == "base":
            base_scores = scores
        results_db.upsert_run(
            RunSummary(
                run_hash=cfg.run_hash(),
                run_name=name,
                arm_factor=factor,
                arm_kind=cfg.run.arm_kind,
                config=cfg.model_dump(mode="json"),
                n_questions=n,
                metrics=_metrics(rng, n),
                per_category={c: _metrics(rng, per_cat_n[c]) for c in CATEGORIES},
                latency_p50_ms=1000.0,
                latency_p95_ms=2500.0,
                cost_usd=0.0,
                index_size_mb=round(rng.uniform(300, 900), 1),
                ingest_seconds=round(rng.uniform(600, 9000), 1),
                started_at="2026-11-20T10:00:00+00:00",
                finished_at="2026-11-20T11:00:00+00:00",
                git_commit="abc1234",
                env_profile="cpu_api",
            ),
            scores,
            path=db,
        )
    per_chart = []
    for i, chart_type in enumerate(CHART_TYPES[:6] * 2):
        n_values = 6 + i
        per_chart.append(
            {
                "element_id": f"SYN_2024:p{i + 1}:figure0",
                "doc_id": "SYN_2024",
                "chart_type": chart_type,
                "n_values": n_values,
                "n_within_tol": n_values - (i % 3),
                "n_missing": i % 2,
                "n_fabricated": i % 4 == 0,
                "mean_abs_rel_err": round(0.01 * (i % 3), 4),
                "labeled_by": "tester",
                "notes": "",
            }
        )
    results_db.replace_chart_hallucination(per_chart, 0.02, db)
    judged = [s for s in base_scores if s.judge_score is not None]
    labels = [
        {
            "run_hash": base_cfg.run_hash(),
            "qid": s.qid,
            "item": f"{s.qid}:0",
            "human_correct": bool(s.judge_score) if k != 0 else not bool(s.judge_score),
            "judge_correct": bool(s.judge_score),
            "labeler": "tester",
            "suggested": "correct",
            "n_runs": 1,
            "verdicts_agree": True,
        }
        for k, s in enumerate(judged)
    ]
    results_db.replace_judge_validation(labels, db)
    return {"arms": arms, "n_charts": len(per_chart), "labels": labels, "base": base_cfg}


def findings_references() -> tuple[set[str], set[str]]:
    """Table and figure file names that docs/FINDINGS.md points at (``<factor>`` expanded)."""
    text = FINDINGS.read_text(encoding="utf-8")
    refs = set(re.findall(r"`results/(tables|figures)/([^`]+)`", text))
    tables, figures = set(), set()
    for kind, name in refs:
        names = (
            [name.replace("<factor>", f) for f in FACTOR_GROUPS] if "<factor>" in name else [name]
        )
        (tables if kind == "tables" else figures).update(names)
    return tables, figures


@pytest.fixture
def synthetic(tmp_path: Path) -> dict[str, Any]:
    db = tmp_path / "synthetic" / "runs.duckdb"
    db.parent.mkdir()
    info = build_synthetic_db(db)
    out = tmp_path / "report"
    info.update(db=db, out=out, written=build_report(db_path=db, out_dir=out))
    return info


def test_report_produces_every_table_and_figure_findings_expects(synthetic: dict[str, Any]) -> None:
    out: Path = synthetic["out"]
    tables, figures = findings_references()
    assert {"chart_hallucination.md", "judge_validation.md", "systems.md"} <= tables
    assert any(t.startswith("factor_") for t in tables) and "factor_panels.png" in figures
    assert "chart_hallucination_by_type.png" in figures
    for name in sorted(tables):
        path = out / "tables" / name
        assert path.exists() and path.stat().st_size > 0, f"missing table {name}"
    for name in sorted(figures):
        path = out / "figures" / name
        assert path.exists() and path.stat().st_size > 1000, f"missing figure {name}"
    assert all(p.exists() and p.stat().st_size > 0 for p in synthetic["written"])
    assert len(set(synthetic["written"])) == len(synthetic["written"])


def test_report_file_inventory(synthetic: dict[str, Any]) -> None:
    out: Path = synthetic["out"]
    tables = {p.name for p in (out / "tables").iterdir()}
    expected = {
        "runs_overview.md",
        "runs_overview.csv",
        "ablations_by_factor.md",
        "systems.md",
        "systems.csv",
        "chart_hallucination.md",
        "chart_hallucination.csv",
        "chart_hallucination.json",
        "judge_validation.md",
        "judge_validation.json",
        "runs.json",
        "significance.md",
        "significance.csv",
        "significance_vs_naive.md",
        "significance_vs_naive.csv",
        "scoring_scope.md",
        "scoring_scope.csv",
        "citation_bug_bounds.md",
        "citation_bug_bounds.csv",
    }
    expected |= {f"factor_{f}.csv" for f in FACTOR_GROUPS}
    for metric in ("accuracy", "element_recall_at_5", "page_recall_at_5", "citation_precision"):
        expected |= {f"per_category_{metric}.md", f"per_category_{metric}.csv"}
    assert tables == expected
    stems = {
        "accuracy_by_arm",
        "element_recall5_by_arm",
        "accuracy_by_category_heatmap",
        "element_recall5_by_category_heatmap",
        "factor_panels",
        "retrieval_vs_accuracy",
        "chart_hallucination_by_type",
    }
    assert {p.name for p in (out / "figures").iterdir()} == {
        f"{s}.{ext}" for s in stems for ext in ("png", "svg")
    }


def test_every_arm_and_category_appears(synthetic: dict[str, Any]) -> None:
    out: Path = synthetic["out"]
    arm_names = {name for name, _, _ in synthetic["arms"]}
    assert len(arm_names) == 1 + len(all_arm_files())
    with open(out / "tables" / "runs_overview.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert {r["arm"] for r in rows} == arm_names
    assert {r["factor"] for r in rows} == {"base", "baseline", *FACTOR_GROUPS}
    assert rows[0]["arm"] == "naive_baseline" and rows[1]["arm"] == "base"  # anchors first
    for metric in ("accuracy", "element_recall_at_5"):
        with open(out / "tables" / f"per_category_{metric}.csv", encoding="utf-8", newline="") as f:
            cat_rows = list(csv.DictReader(f))
        assert list(cat_rows[0])[:3] == ["arm", "factor", "overall"]
        assert list(cat_rows[0])[3:] == list(CATEGORIES)  # all six categories, in order
        assert {r["arm"] for r in cat_rows} == arm_names
        assert all(r[c] != "" for r in cat_rows for c in CATEGORIES)
    by_factor = (out / "tables" / "ablations_by_factor.md").read_text(encoding="utf-8")
    for factor, keys in FACTOR_GROUPS.items():
        assert f"## {factor}" in by_factor
        with open(out / "tables" / f"factor_{factor}.csv", encoding="utf-8", newline="") as f:
            frows = list(csv.DictReader(f))
        ref = next(c.run.reference for _, f, c in synthetic["arms"] if f == factor)
        assert frows[0]["arm"] == (ref or "base")  # base (or the reference arm) first
        assert len(frows) >= 2 and all(f"acc:{c}" in frows[0] for c in CATEGORIES)
        del keys


def test_systems_table_has_tokens_next_to_cost(synthetic: dict[str, Any]) -> None:
    with open(synthetic["out"] / "tables" / "systems.csv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
    assert headers == [
        "arm",
        "factor",
        *[label for _, label in SYSTEMS_COLUMNS],
        "index size (MB)",
        "ingest wall-clock (s)",
    ]
    assert len(rows) == len(synthetic["arms"])
    assert all(float(r[headers.index("input tokens / query")]) > 0 for r in rows)
    assert all(float(r[headers.index("cost / query (USD)")]) == 0.0 for r in rows)
    assert all(float(r[headers.index("index size (MB)")]) > 0 for r in rows)
    # the note states that cost is metered spend on paid tiers, not 0 on free tiers (D67)
    md = (synthetic["out"] / "tables" / "systems.md").read_text(encoding="utf-8")
    assert SYSTEMS_NOTE in md and "Cost per query is metered" in md
    assert "free" not in md.lower()


def test_chart_hallucination_and_judge_kappa_come_from_the_db(synthetic: dict[str, Any]) -> None:
    tables: Path = synthetic["out"] / "tables"
    with open(tables / "chart_hallucination.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["chart_type"] for r in rows] == sorted(CHART_TYPES[:6])
    assert sum(int(r["n_charts"]) for r in rows) == synthetic["n_charts"]
    assert all(0.0 <= float(r["hallucination_rate"]) <= 1.0 for r in rows)
    md = (tables / "chart_hallucination.md").read_text(encoding="utf-8")
    assert "Tolerance: 2% relative" in md and f"{synthetic['n_charts']} hand-labeled charts" in md

    expected = compute_agreement(synthetic["labels"])
    report = json.loads((tables / "judge_validation.json").read_text(encoding="utf-8"))
    assert report["overall"] == expected and expected["n"] == len(synthetic["labels"]) == 10
    assert report["per_run"] == {"base": {"n": 10, "agree": 9}}
    assert report["families"]["text pipelines"]["n"] == 10
    assert f"**{expected['kappa']}**" in (tables / "judge_validation.md").read_text("utf-8")
    # the one label that differs from the verdict is listed with its gold answer and prediction
    flipped = synthetic["labels"][0]
    assert report["disagreements"] == [
        {
            "item": flipped["item"],
            "qid": flipped["qid"],
            "run": "base",
            "gold": "gold",
            "predicted": "predicted",
            "judge": "correct" if flipped["judge_correct"] else "incorrect",
            "author": "correct" if flipped["human_correct"] else "incorrect",
        }
    ]
    md = (tables / "judge_validation.md").read_text("utf-8")
    assert f"| {flipped['item']} | {flipped['qid']} | base | gold | predicted |" in md
    assert md.index("the author kept") < md.index("Disagreements")


def test_report_tables_are_deterministic(synthetic: dict[str, Any], tmp_path: Path) -> None:
    again = tmp_path / "again"
    build_report(db_path=synthetic["db"], out_dir=again)
    for p in sorted((synthetic["out"] / "tables").iterdir()):
        assert (again / "tables" / p.name).read_bytes() == p.read_bytes(), p.name
    for p in sorted((synthetic["out"] / "figures").glob("*.png")):
        assert (again / "figures" / p.name).read_bytes() == p.read_bytes(), p.name


def test_docrag_report_command_on_the_synthetic_db(tmp_path: Path) -> None:
    """The CLI reads the configured results database; here that is a temp copy, never the
    repository's results/runs.duckdb."""
    settings = get_settings()
    assert tmp_path in settings.runs_db.parents
    build_synthetic_db(settings.runs_db)
    result = CliRunner().invoke(app, ["report"])
    assert result.exit_code == 0, result.output
    tables, figures = findings_references()
    for name in tables:
        assert (settings.results_dir / "tables" / name).exists(), name
    for name in figures:
        assert (settings.results_dir / "figures" / name).exists(), name


def test_citation_bounds_from_the_counts() -> None:
    """D69: the exact check flagged copied tags; per run, the counts and both bounds."""
    from docrag.eval.report import citation_bounds_md, citation_bounds_rows

    def q(n_cited: int, n_ungrounded: int) -> dict[str, Any]:
        prec = (n_cited - n_ungrounded) / n_cited if n_cited else None
        return {"n_cited": n_cited, "n_ungrounded": n_ungrounded, "citation_precision": prec}

    cfg = {"pipeline": "A", "generation": {"model": "answerer"},
           "models": {"answerer": {"model": "small-1"}}}  # fmt: skip
    runs = [{"run_name": "arm", "run_hash": "h1", "arm_factor": "chunking", "config": cfg}]
    # all flagged, partly flagged, all grounded, no citations
    qs = {"h1": [q(1, 1), q(2, 1), q(2, 0), q(0, 0)]}
    (r,) = citation_bounds_rows(runs, qs)
    assert (r["answers_with_citations"], r["answers_flagged"], r["answers_all_flagged"]) == (
        3,
        2,
        1,
    )
    assert (r["citations"], r["citations_flagged"]) == (5, 2)
    assert r["citprec_official"] == pytest.approx((0 + 0.5 + 1) / 3)
    assert r["citprec_upper"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert r["ungrnd_official"] == pytest.approx(2 / 4) and r["ungrnd_lower"] == pytest.approx(
        1 / 4
    )
    assert r["group"] == "pipeline A, small-1"
    md = citation_bounds_md([r])
    assert "| arm | h1 | 3 | 2 (1) | 2 / 5 | 0.500 | 0.833 | 0.500 | 0.250 |" in md
    assert "| pipeline A, small-1 | arm |" in md and "D69" in md


def test_report_on_an_empty_database_writes_only_what_it_can(tmp_path: Path) -> None:
    written = build_report(db_path=tmp_path / "empty.duckdb", out_dir=tmp_path / "out")
    names = {p.name for p in written}
    assert "runs_overview.md" in names and "systems.md" in names
    assert "chart_hallucination.md" not in names and "judge_validation.md" not in names
    assert not list((tmp_path / "out" / "figures").iterdir())


def test_judge_validation_with_too_few_labels_does_not_crash(tmp_path: Path) -> None:
    from docrag.eval.judge_validation import rows_from_db, write_tables

    db = tmp_path / "runs.duckdb"
    one = {"run_hash": "abc", "qid": "q1", "item": "q1:0", "human_correct": True,
           "judge_correct": True, "labeler": "t", "suggested": None, "n_runs": 1,
           "verdicts_agree": True}  # fmt: skip
    for rows in ([], [one]):
        results_db.replace_judge_validation(rows, db)
        md = write_tables(rows_from_db(db), tmp_path / "tables")[0]
        text = md.read_text(encoding="utf-8")
        if rows:
            assert "not enough labels" in text and "**None**" in text
    (stored,) = rows_from_db(db)
    assert stored["run_name"] == "abc" and stored["family"] == "text pipelines"  # no such run
    assert {k: stored[k] for k in one} == one


def test_an_arm_with_a_reference_is_compared_with_that_arm() -> None:
    from docrag.eval.report import factor_tables

    def run(name: str, factor: str, reference: str | None = None) -> dict[str, Any]:
        return {
            "run_name": name,
            "arm_factor": factor,
            "metrics": {"accuracy": 0.5},
            "per_category": {},
            "config": {"run": {"reference": reference}},
        }

    runs = [
        run("base", "base"),
        run("pipeline_B", "pipeline"),
        run("vision_colqwen", "vision_embedder", reference="pipeline_B"),
    ]
    tables = factor_tables(runs)
    assert [r[0] for r in tables["pipeline"][1]] == ["base", "pipeline_B"]
    assert [r[0] for r in tables["vision_embedder"][1]] == ["pipeline_B", "vision_colqwen"]


def test_significance_compares_every_arm_with_base(synthetic: dict[str, Any]) -> None:
    text = (synthetic["out"] / "tables" / "significance.md").read_text(encoding="utf-8")
    rows = [line.split("|")[1:4] for line in text.splitlines() if line.startswith("| ")][1:]
    pairs = {(r[0].strip(), r[2].strip()) for r in rows}
    arms = {name for name, _, _ in synthetic["arms"] if name != "base"}
    assert {a for a, vs in pairs if vs == "base"} == arms
    assert ("vision_colqwen", "pipeline_B") in pairs  # an arm with a reference: that run too


def test_pipelines_are_compared_with_the_naive_baseline_in_their_own_family(
    synthetic: dict[str, Any],
) -> None:
    tables: Path = synthetic["out"] / "tables"
    text = (tables / "significance_vs_naive.md").read_text(encoding="utf-8")
    assert '"The naive baseline (PyMuPDF text dump, fixed 512-token chunks, dense-only top-5, no ' \
        'reranking) anchors every comparison."' in text  # fmt: skip
    assert "commit 9aa4a26, 2026-09-18" in text
    assert text.index("anchors every comparison") < text.index("| run |")  # quote above table
    with open(tables / "significance_vs_naive.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert not any("element" in k or "ndcg" in k or "mrr" in k for k in rows[0])  # not comparable
    assert {"p_accuracy_holm", "delta_page_recall@5", "p_page_recall@5_holm"} <= set(rows[0])
    pipelines = sorted(n for n, f, _ in synthetic["arms"] if f == "pipeline")
    assert [r["run"] for r in rows] == ["base", *pipelines]
    assert {r["vs"] for r in rows} == {"naive_baseline"}
    assert [r["pipeline"] for r in rows] == ["A", "B", "C"]
    raw = [float(r["p_accuracy"]) for r in rows]
    assert [float(r["p_accuracy_holm"]) for r in rows] == pytest.approx(holm(raw))
    # the vs-base family keeps all its arms, naive_baseline among them
    sig = (tables / "significance.md").read_text(encoding="utf-8")
    assert "| naive_baseline | baseline | base |" in sig


def test_scoring_scope_counts_how_every_answer_was_scored(synthetic: dict[str, Any]) -> None:
    tables: Path = synthetic["out"] / "tables"
    with open(tables / "scoring_scope.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    total = rows[-1]
    assert total["run"] == "all runs" and len(rows) == len(synthetic["arms"]) + 1
    n_cat = len(CATEGORIES) * 5
    string_cats = sum(ANSWER_TYPE[c] == "string" for c in CATEGORIES)
    assert int(total["answers"]) == n_cat * len(synthetic["arms"])
    assert int(total["LLM judge"]) == 5 * string_cats * len(synthetic["arms"])
    parts = ["LLM judge", "numeric", "boolean", "unanswerable", "string, not judged", "no-answers"]
    assert all(sum(int(r[k]) for k in parts) == int(r["answers"]) for r in rows)
    md = (tables / "scoring_scope.md").read_text(encoding="utf-8")
    assert f"The LLM judge scored {int(total['LLM judge']):,} of the " in md
    assert "Judge validation (`judge_validation.md`) covers the judged answers only." in md

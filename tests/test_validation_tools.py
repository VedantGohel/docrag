"""Chart ground-truth scoring (judge validation: tests/test_judge_validation.py)."""

from __future__ import annotations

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
from docrag.schemas import ParsedDocument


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

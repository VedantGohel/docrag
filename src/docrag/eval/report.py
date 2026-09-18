"""Deterministic report generation from ``results/runs.duckdb``.

Writes Markdown + CSV tables to ``results/tables/`` and figures to ``results/figures/``.
Every table is broken out by question category; nothing here is aggregate-only.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from docrag.config import get_settings
from docrag.eval import results_db
from docrag.schemas import CATEGORIES

KEY_METRICS = [
    ("accuracy", "Acc"),
    ("numeric_exact_match", "NumEM"),
    ("judge_accuracy", "Judge"),
    ("refusal_accuracy", "Refusal"),
    ("element_recall@5", "ElRec@5"),
    ("page_recall@5", "PgRec@5"),
    ("ndcg@10", "nDCG@10"),
    ("mrr", "MRR"),
    ("citation_precision", "CitPrec"),
    ("ungrounded_citation_rate", "Ungrnd"),
    ("latency_p50_ms", "p50ms"),
    ("latency_p95_ms", "p95ms"),
    ("cost_per_query_usd", "$/q"),
]

FACTOR_ORDER = [
    "baseline",
    "base",
    "chunking",
    "table_repr",
    "chart_handling",
    "embedder",
    "retrieval_mode",
    "reranker",
    "query_transform",
    "pipeline",
    "top_k",
    "generator",
]


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        if abs(v) >= 100:
            return f"{v:.0f}"
        if abs(v) >= 1:
            return f"{v:.2f}"
        return f"{v:.3f}"
    return str(v)


def _sort_key(run: dict[str, Any]) -> tuple[int, str]:
    f = run.get("arm_factor") or ""
    return (FACTOR_ORDER.index(f) if f in FACTOR_ORDER else 99, run.get("run_name") or "")


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def write_csv(path: Path, headers: list[str], rows: list[list[Any]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


def overview_table(runs: list[dict[str, Any]]) -> tuple[list[str], list[list[Any]]]:
    headers = ["arm", "factor", "run_hash", "n"] + [label for _, label in KEY_METRICS]
    rows = []
    for r in runs:
        m = r["metrics"]
        rows.append(
            [r["run_name"], r["arm_factor"], r["run_hash"], r["n_questions"]]
            + [m.get(k) for k, _ in KEY_METRICS]
        )
    return headers, rows


def per_category_table(
    runs: list[dict[str, Any]], metric: str
) -> tuple[list[str], list[list[Any]]]:
    headers = ["arm", "factor", "overall"] + [c for c in CATEGORIES]
    rows = []
    for r in runs:
        pc = r["per_category"]
        rows.append(
            [r["run_name"], r["arm_factor"], r["metrics"].get(metric)]
            + [pc.get(c, {}).get(metric) for c in CATEGORIES]
        )
    return headers, rows


def factor_tables(runs: list[dict[str, Any]]) -> dict[str, tuple[list[str], list[list[Any]]]]:
    base = next((r for r in runs if r["arm_factor"] == "base"), None)
    out = {}
    for factor in FACTOR_ORDER:
        if factor in ("base", "baseline"):
            continue
        arms = [r for r in runs if r["arm_factor"] == factor]
        if not arms:
            continue
        group = ([base] if base else []) + arms
        headers = (
            ["arm", "accuracy"]
            + [f"acc:{c}" for c in CATEGORIES]
            + ["ElRec@5", "nDCG@10", "CitPrec", "p50ms", "$/q"]
        )
        rows = []
        for r in group:
            m, pc = r["metrics"], r["per_category"]
            rows.append(
                [r["run_name"], m.get("accuracy")]
                + [pc.get(c, {}).get("accuracy") for c in CATEGORIES]
                + [
                    m.get("element_recall@5"),
                    m.get("ndcg@10"),
                    m.get("citation_precision"),
                    m.get("latency_p50_ms"),
                    m.get("cost_per_query_usd"),
                ]
            )
        out[factor] = (headers, rows)
    return out


def build_report(
    db_path: Path | None = None, out_dir: Path | None = None, with_figures: bool = True
) -> list[Path]:
    settings = get_settings()
    out_dir = out_dir or settings.results_dir
    tables = out_dir / "tables"
    figures = out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    runs = sorted(results_db.fetch_runs(db_path), key=_sort_key)
    written: list[Path] = []

    h, rows = overview_table(runs)
    md = "# Runs overview\n\n" + md_table(h, [[_fmt(x) for x in r] for r in rows])
    (tables / "runs_overview.md").write_text(md, encoding="utf-8")
    write_csv(tables / "runs_overview.csv", h, rows)
    written += [tables / "runs_overview.md", tables / "runs_overview.csv"]

    for metric in ("accuracy", "element_recall@5", "page_recall@5", "citation_precision"):
        h, rows = per_category_table(runs, metric)
        name = metric.replace("@", "_at_")
        (tables / f"per_category_{name}.md").write_text(
            f"# {metric} by question category\n\n"
            + md_table(h, [[_fmt(x) for x in r] for r in rows]),
            encoding="utf-8",
        )
        write_csv(tables / f"per_category_{name}.csv", h, rows)
        written += [tables / f"per_category_{name}.md", tables / f"per_category_{name}.csv"]

    ft = factor_tables(runs)
    parts = ["# Ablations by factor (base config first in each block)\n"]
    for factor, (h, rows) in ft.items():
        parts.append(f"\n## {factor}\n\n" + md_table(h, [[_fmt(x) for x in r] for r in rows]))
        write_csv(tables / f"factor_{factor}.csv", h, rows)
        written.append(tables / f"factor_{factor}.csv")
    (tables / "ablations_by_factor.md").write_text("\n".join(parts), encoding="utf-8")
    written.append(tables / "ablations_by_factor.md")

    (tables / "runs.json").write_text(json.dumps(runs, indent=1, default=str), encoding="utf-8")
    written.append(tables / "runs.json")

    if with_figures and runs:
        from docrag.eval.figures import render_all_figures

        written += render_all_figures(runs, figures)
    return written

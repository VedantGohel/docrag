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
    ("tokens_per_query", "tok/q"),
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
    "vision_embedder",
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
    headers = ["arm", "factor", "run_hash", "n", "NoAns"] + [label for _, label in KEY_METRICS]
    rows = []
    for r in runs:
        m = r["metrics"]
        rows.append(
            [r["run_name"], r["arm_factor"], r["run_hash"], r["n_questions"], r.get("no_answers")]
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
        # an arm with run.reference is compared with that arm, not with base
        ref_name = ((arms[0].get("config") or {}).get("run") or {}).get("reference")
        ref = next((r for r in runs if r["run_name"] == ref_name), None) if ref_name else base
        group = ([ref] if ref else []) + arms
        headers = (
            ["arm", "accuracy"]
            + [f"acc:{c}" for c in CATEGORIES]
            + ["ElRec@5", "nDCG@10", "CitPrec", "p50ms", "$/q", "NoAns"]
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
                    r.get("no_answers"),
                ]
            )
        out[factor] = (headers, rows)
    return out


SYSTEMS_COLUMNS = [
    ("latency_p50_ms", "p50 latency (ms)"),
    ("latency_p95_ms", "p95 latency (ms)"),
    ("input_tokens_per_query", "input tokens / query"),
    ("output_tokens_per_query", "output tokens / query"),
    ("judge_tokens_per_query", "judge tokens / query"),
    ("cost_per_query_usd", "cost / query (USD)"),
]
# The note above the systems table (D67). Both providers bill every call (paid tiers, D38, D40),
# so the cost column is metered spend, not 0.
SYSTEMS_NOTE = (
    "Tokens per query cover query transform + answer generation; judge tokens are evaluation "
    "overhead. Latency excludes time spent waiting for rate limits. Cost per query is metered: "
    "every API call of the run (query transform, answer and judge) at its provider's price. Both "
    "providers bill these calls (paid tiers; PROGRESS.md D38, D40). A reply replayed from the "
    "content cache counts with its original cost and latency, so a run's cost is what it costs "
    "from scratch; the spend actually charged is in the spend ledger (`docrag spend`)."
)


def systems_table(runs: list[dict[str, Any]]) -> tuple[list[str], list[list[Any]]]:
    """Latency, tokens and cost per query, index size and ingestion time per arm.

    Tokens per query are the system's own (query transform + answer); the judge's tokens are
    evaluation overhead and get their own column. Cost is metered and includes the judge call
    (``SYSTEMS_NOTE``).
    """
    headers = (
        ["arm", "factor"]
        + [label for _, label in SYSTEMS_COLUMNS]
        + ["index size (MB)", "ingest wall-clock (s)"]
    )
    rows = []
    for r in runs:
        m = r["metrics"]
        rows.append(
            [r["run_name"], r["arm_factor"]]
            + [m.get(k) for k, _ in SYSTEMS_COLUMNS]
            + [r.get("index_size_mb"), r.get("ingest_seconds")]
        )
    return headers, rows


def _fmt_p(p: float | None) -> str:
    if p is None:
        return "-"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _fmt_delta(v: float | None) -> str:
    return "-" if v is None or math.isnan(v) else f"{v:+.3f}"


SIGNIFICANCE_NOTE = (
    "Each run is compared with base on the same verified questions (paired). Accuracy: exact "
    "McNemar test on the questions one run got right and the other wrong (wins / losses), with "
    "a paired bootstrap 95% interval for the difference. Retrieval (answerable questions): "
    "two-sided paired sign-flip permutation test. Holm-adjusted p-values correct for the "
    "number of arms compared with the same run (one family per metric). An arm with a "
    "reference run (`run.reference`) is also compared with that run. A no-answer (unusable "
    "reply, D60) counts as incorrect."
)


def significance_table(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "run", "factor", "vs", "n", "Δacc", "95% CI", "wins/losses", "p", "p Holm",
        "ΔElRec@5", "p Holm", "ΔPgRec@5", "p Holm", "ΔnDCG@10", "p Holm", "ΔMRR", "p Holm",
    ]  # fmt: skip
    out = []
    for r in rows:
        out.append(
            [
                r["run"],
                r["factor"] or "",
                r["vs"],
                str(r["n_pairs"]),
                _fmt_delta(r["delta_accuracy"]),
                f"[{_fmt_delta(r['ci_low'])}, {_fmt_delta(r['ci_high'])}]",
                f"{r['wins']}/{r['losses']}",
                _fmt_p(r["p_accuracy"]),
                _fmt_p(r["p_accuracy_holm"]),
            ]
            + [
                x
                for m in ("element_recall@5", "page_recall@5", "ndcg@10", "mrr")
                for x in (_fmt_delta(r[f"delta_{m}"]), _fmt_p(r[f"p_{m}_holm"]))
            ]
        )
    return headers, out


ANCHOR_QUOTE = (
    '> "The naive baseline (PyMuPDF text dump, fixed 512-token chunks, dense-only top-5, no '
    'reranking) anchors every comparison."\n>\n> FINDINGS.md skeleton, commit 9aa4a26, '
    "2026-09-18, written before any result."
)

ANCHOR_NOTE = (
    "Pipelines A (base), B and C, each compared with the naive baseline on the same verified "
    "questions (paired). Accuracy: exact McNemar test on the questions one run got right and "
    "the other wrong (wins / losses), with a paired bootstrap 95% interval for the difference. "
    "Page recall@5 (answerable questions): two-sided paired sign-flip permutation test. Holm "
    "over these three comparisons only, per metric; no other arm is in this family. The "
    "vs-base family (`significance.md`) is unchanged. A no-answer (D60) counts as incorrect."
)


# Only the family's metrics: the naive baseline's element ids are not comparable, so element
# recall, nDCG and MRR are not part of it (METHODOLOGY section 5).
ANCHOR_CSV_COLUMNS = [
    "run", "pipeline", "vs", "n_pairs", "delta_accuracy", "ci_low", "ci_high", "wins", "losses",
    "p_accuracy", "p_accuracy_holm", "delta_page_recall@5", "p_page_recall@5",
    "p_page_recall@5_holm",
]  # fmt: skip


def anchor_table(rows: list[dict[str, Any]]) -> tuple[list[str], list[list[str]]]:
    headers = [
        "run", "pipeline", "vs", "n", "Δacc", "95% CI", "wins/losses", "p", "p Holm",
        "ΔPgRec@5", "p", "p Holm",
    ]  # fmt: skip
    out = []
    for r in rows:
        out.append(
            [
                r["run"],
                r["pipeline"] or "",
                r["vs"],
                str(r["n_pairs"]),
                _fmt_delta(r["delta_accuracy"]),
                f"[{_fmt_delta(r['ci_low'])}, {_fmt_delta(r['ci_high'])}]",
                f"{r['wins']}/{r['losses']}",
                _fmt_p(r["p_accuracy"]),
                _fmt_p(r["p_accuracy_holm"]),
                _fmt_delta(r["delta_page_recall@5"]),
                _fmt_p(r["p_page_recall@5"]),
                _fmt_p(r["p_page_recall@5_holm"]),
            ]
        )
    return headers, out


SCOPE_COLUMNS = [
    "answers",
    "LLM judge",
    "numeric",
    "boolean",
    "unanswerable",
    "string, not judged",
    "no-answers",
]


def scoring_scope(
    runs: list[dict[str, Any]], questions: dict[str, list[dict[str, Any]]]
) -> tuple[list[str], list[list[Any]]]:
    """How each run's answers were scored: by the LLM judge (a string answer that was neither a
    refusal nor a no-answer) or without it (numeric and boolean by match, unanswerable by the
    refusal check, a refusal to a string question as incorrect), and the no-answers (D60),
    which are never judged. One row per run and a total."""
    headers = ["run", *SCOPE_COLUMNS]
    rows: list[list[Any]] = []
    total = dict.fromkeys(SCOPE_COLUMNS, 0)
    for r in runs:
        c = dict.fromkeys(SCOPE_COLUMNS, 0)
        for q in questions.get(r["run_hash"], []):
            c["answers"] += 1
            if q.get("no_answer"):
                c["no-answers"] += 1
            elif q.get("judge_score") is not None:
                c["LLM judge"] += 1
            elif q.get("answer_type") in ("numeric", "boolean", "unanswerable"):
                c[q["answer_type"]] += 1
            else:
                c["string, not judged"] += 1
        rows.append([r["run_name"], *c.values()])
        for k in SCOPE_COLUMNS:
            total[k] += c[k]
    rows.append(["all runs", *total.values()])
    return headers, rows


def scoring_scope_note(total: dict[str, int]) -> str:
    n, judged, na = total["answers"], total["LLM judge"], total["no-answers"]
    other = n - judged - na
    share = f"{judged / n:.0%}" if n else "-"
    return (
        f"The LLM judge scored {judged:,} of the {n:,} answers ({share}): the string answers "
        f"that were neither a refusal nor a no-answer. The other {other:,} were scored without "
        f"the LLM: numeric answers by tolerance match ({total['numeric']:,}), boolean by match "
        f"({total['boolean']:,}), unanswerable questions by the refusal check "
        f"({total['unanswerable']:,}) and refusals to string questions as incorrect "
        f"({total['string, not judged']:,}). {na:,} were no-answers (D60): incorrect, never "
        "judged. Judge validation (`judge_validation.md`) covers the judged answers only."
    )


CITATION_BOUNDS_NOTE = (
    "The sweep's verifier compared each cited string with the shown element ids exactly. The "
    "answer model often copied the whole context tag (`element_id=AAPL_2024:p38:table0`) into "
    "its citation, so an element it had been shown counted as ungrounded (PROGRESS.md D69, "
    "fixed after the sweep). The results keep only counts per answer, not the cited strings, "
    "so the official values cannot be recomputed. They stay in every table; read them as "
    "bounds:\n\n"
    "* **CitPrec official**: as in `runs_overview.md`. A lower bound: the bug counted grounded "
    "citations as ungrounded.\n"
    "* **CitPrec upper**: the same mean with every answer whose citations were *all* flagged "
    "counted as fully grounded (the bug's pattern: the answer copied the tag for each "
    "citation). Answers with only some citations flagged keep their official value. This is "
    "the upper bound under that pattern; without it the only hard bound is 1.000.\n"
    "* **Ungrnd official**: share of the answers with a flagged citation, as in "
    "`runs_overview.md`. An upper bound.\n"
    "* **Ungrnd lower**: only the answers with some citations grounded and some flagged.\n\n"
    "Accuracy, the retrieval metrics (recall, nDCG, MRR), the significance tests and the judge "
    "do not use citations and are unaffected. The re-measure with the fixed verifier (new "
    "answers, D71, D72) is reported apart, in `citation_remeasure.md`."
)

CITATION_BOUNDS_COLUMNS = [
    "run",
    "run_hash",
    "group",
    "answers_with_citations",
    "answers_flagged",
    "answers_all_flagged",
    "citations",
    "citations_flagged",
    "citprec_official",
    "citprec_upper",
    "ungrnd_official",
    "ungrnd_lower",
]


def _mean_of(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def citation_group(run: dict[str, Any]) -> str:
    """What the answerer read and which model answered: the bug shows by these (D69)."""
    cfg = run.get("config") or {}
    gen = (cfg.get("generation") or {}).get("model")
    model = ((cfg.get("models") or {}).get(gen) or {}).get("model") or gen or "?"
    kind = (
        "naive baseline"
        if run.get("arm_factor") == "baseline"
        else f"pipeline {cfg.get('pipeline', '?')}"
    )
    return f"{kind}, {model}"


def citation_bounds_rows(
    runs: list[dict[str, Any]], questions: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Per run: the answers and citations the sweep's exact check flagged, and the bounds on
    citation precision and the ungrounded rate (D69)."""
    out = []
    for r in runs:
        qs = questions.get(r["run_hash"], [])
        cited = [q for q in qs if (q.get("n_cited") or 0) > 0]
        flagged = [q for q in cited if (q.get("n_ungrounded") or 0) > 0]
        all_flagged = [q for q in flagged if q["n_ungrounded"] == q["n_cited"]]
        upper = [
            1.0 if q in all_flagged else q["citation_precision"]
            for q in qs
            if q in all_flagged or q.get("citation_precision") is not None
        ]
        with_counts = [q for q in qs if q.get("n_ungrounded") is not None]
        out.append(
            {
                "run": r["run_name"],
                "run_hash": r["run_hash"],
                "group": citation_group(r),
                "answers_with_citations": len(cited),
                "answers_flagged": len(flagged),
                "answers_all_flagged": len(all_flagged),
                "citations": sum(q["n_cited"] for q in cited),
                "citations_flagged": sum(q["n_ungrounded"] for q in flagged),
                "citprec_official": _mean_of(
                    [q["citation_precision"] for q in qs if q.get("citation_precision") is not None]
                ),
                "citprec_upper": _mean_of(upper),
                "ungrnd_official": _mean_of([float(q["n_ungrounded"] > 0) for q in with_counts]),
                "ungrnd_lower": _mean_of(
                    [float(0 < q["n_ungrounded"] < (q.get("n_cited") or 0)) for q in with_counts]
                ),
                "answers": len(qs),
            }
        )
    return out


def _span(vals: list[float], fmt: Any) -> str:
    if not vals:
        return "-"
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo} to {hi}"


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%" if x >= 0.095 else f"{100 * x:.1f}%"


def citation_bounds_md(rows: list[dict[str, Any]]) -> str:
    def f3(x: float | None) -> str:
        return "-" if x is None else f"{x:.3f}"

    per_run = [
        [
            r["run"],
            r["run_hash"],
            str(r["answers_with_citations"]),
            f"{r['answers_flagged']} ({r['answers_all_flagged']})",
            f"{r['citations_flagged']} / {r['citations']}",
            f3(r["citprec_official"]),
            f3(r["citprec_upper"]),
            f3(r["ungrnd_official"]),
            f3(r["ungrnd_lower"]),
        ]
        for r in sorted(rows, key=lambda r: (-r["citations_flagged"], r["run"]))
    ]
    per_run.append(
        [
            f"all {len(rows)} runs",
            "",
            str(sum(r["answers_with_citations"] for r in rows)),
            f"{sum(r['answers_flagged'] for r in rows)} "
            f"({sum(r['answers_all_flagged'] for r in rows)})",
            f"{sum(r['citations_flagged'] for r in rows)} / {sum(r['citations'] for r in rows)}",
            "",
            "",
            "",
            "",
        ]
    )
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    by_group = []
    for name, rs in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        prec = [r["citprec_official"] for r in rs if r["citprec_official"] is not None]
        upper = [r["citprec_upper"] for r in rs if r["citprec_upper"] is not None]
        by_group.append(
            [
                name,
                ", ".join(r["run"] for r in rs) if len(rs) <= 3 else f"{len(rs)} runs",
                _span([r["answers_flagged"] / r["answers"] for r in rs if r["answers"]], _pct),
                _span(
                    [r["citations_flagged"] / r["citations"] for r in rs if r["citations"]], _pct
                ),
                f"{sum(r['citations_flagged'] for r in rs)} / {sum(r['citations'] for r in rs)}",
                _span(prec, f3),
                _span(upper, f3),
            ]
        )
    return (
        "# Citation metrics of the sweep: bounds after the D69 parser bug\n\n"
        + CITATION_BOUNDS_NOTE
        + "\n\n## By group (what the answerer read, which model answered)\n\n"
        + md_table(
            [
                "group",
                "runs",
                "answers flagged",
                "citations flagged",
                "citations flagged, all runs",
                "CitPrec official",
                "CitPrec upper",
            ],
            by_group,
        )
        + "\n## Per run (flagged answers: those with a citation the exact check flagged; in "
        "brackets, those with every citation flagged)\n\n"
        + md_table(
            [
                "run",
                "run_hash",
                "answers with citations",
                "answers flagged (all flagged)",
                "citations flagged / cited",
                "CitPrec official",
                "CitPrec upper",
                "Ungrnd official",
                "Ungrnd lower",
            ],
            per_run,
        )
    )


def run_process_table(
    runs: list[dict[str, Any]], meta: dict[str, dict[str, Any]], failed: list[dict[str, Any]]
) -> tuple[list[str], list[list[Any]]]:
    """How each run ran (D63): in its own process or in the sweep's, its peak memory and its
    content-cache hits and misses; failed runs (an OS kill of a page-index run) included."""
    headers = [
        "run",
        "run_hash",
        "status",
        "process",
        "exit",
        "peak RSS MB",
        "cache hits",
        "misses",
    ]
    rows: list[list[Any]] = []
    for r in runs:
        m = meta.get(r["run_hash"]) or {}
        cache = m.get("cache") or {}
        peak = m.get("peak_rss_mb", m.get("sweep_peak_rss_mb_so_far"))
        rows.append(
            [
                r["run_name"],
                r["run_hash"],
                "saved",
                m.get("process", "-"),
                m.get("exit_code", "-"),
                peak if peak is not None else "-",
                cache.get("hits", "-"),
                cache.get("misses", "-"),
            ]
        )
    for f in failed:
        cache = f.get("cache") or {}
        rows.append(
            [
                f.get("run_name"),
                f.get("run_hash"),
                f"FAILED: {f.get('reason', '')}",
                f.get("process", "-"),
                f.get("exit_code", "-"),
                f.get("peak_rss_mb", "-"),
                cache.get("hits", "-"),
                cache.get("misses", "-"),
            ]
        )
    return headers, rows


def build_report(
    db_path: Path | None = None,
    out_dir: Path | None = None,
    with_figures: bool = True,
    include_stub: bool = False,
) -> list[Path]:
    """Tables and figures from the results database. Runs made with the offline stub models
    are plumbing checks and are left out unless ``include_stub`` is set."""
    settings = get_settings()
    out_dir = out_dir or settings.results_dir
    tables = out_dir / "tables"
    figures = out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    runs = sorted(
        (r for r in results_db.fetch_runs(db_path) if include_stub or not r.get("stub")),
        key=_sort_key,
    )
    written: list[Path] = []
    questions = results_db.fetch_question_rows(db_path)
    for r in runs:  # D60; rows written before D60 had none (FALSE by migration)
        r["no_answers"] = sum(bool(q.get("no_answer")) for q in questions.get(r["run_hash"], []))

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

    from docrag.eval.significance import anchor_rows, significance_rows

    sig = significance_rows(runs, questions)
    h, srows = significance_table(sig)
    (tables / "significance.md").write_text(
        "# Paired significance tests vs base\n\n" + SIGNIFICANCE_NOTE + "\n\n" + md_table(h, srows),
        encoding="utf-8",
    )
    write_csv(
        tables / "significance.csv",
        list(sig[0].keys()) if sig else ["run", "vs"],
        [list(r.values()) for r in sig],
    )
    written += [tables / "significance.md", tables / "significance.csv"]

    anchor = anchor_rows(runs, questions)
    if anchor:
        h, arows = anchor_table(anchor)
        (tables / "significance_vs_naive.md").write_text(
            "# Pipelines A, B and C vs the naive baseline\n\n"
            + ANCHOR_QUOTE
            + "\n\n"
            + ANCHOR_NOTE
            + "\n\n"
            + md_table(h, arows),
            encoding="utf-8",
        )
        write_csv(
            tables / "significance_vs_naive.csv",
            ANCHOR_CSV_COLUMNS,
            [[r[k] for k in ANCHOR_CSV_COLUMNS] for r in anchor],
        )
        written += [tables / "significance_vs_naive.md", tables / "significance_vs_naive.csv"]

    h, rows = scoring_scope(runs, questions)
    if runs:
        (tables / "scoring_scope.md").write_text(
            "# How the answers were scored\n\n"
            + scoring_scope_note(dict(zip(h[1:], rows[-1][1:], strict=True)))
            + "\n\n"
            + md_table(h, [[_fmt(x) for x in r] for r in rows]),
            encoding="utf-8",
        )
        write_csv(tables / "scoring_scope.csv", h, rows)
        written += [tables / "scoring_scope.md", tables / "scoring_scope.csv"]

    if runs:  # D69: the sweep's citation metrics are bounds; the per-run counts and both bounds
        bounds = citation_bounds_rows(runs, questions)
        (tables / "citation_bug_bounds.md").write_text(citation_bounds_md(bounds), encoding="utf-8")
        write_csv(
            tables / "citation_bug_bounds.csv",
            CITATION_BOUNDS_COLUMNS,
            [
                [
                    round(v, 4) if isinstance(v, float) else v
                    for v in (r[k] for k in CITATION_BOUNDS_COLUMNS)
                ]
                for r in bounds
            ],
        )
        written += [tables / "citation_bug_bounds.md", tables / "citation_bug_bounds.csv"]

    h, rows = systems_table(runs)
    (tables / "systems.md").write_text(
        "# Systems: latency, tokens and cost per query\n\n"
        + SYSTEMS_NOTE
        + "\n\n"
        + md_table(h, [[_fmt(x) for x in r] for r in rows]),
        encoding="utf-8",
    )
    write_csv(tables / "systems.csv", h, rows)
    written += [tables / "systems.md", tables / "systems.csv"]

    # Chart-hallucination study and judge validation: regenerated from the rows that
    # `docrag chart-label` and `docrag judge-validate` stored in the results database.
    charts = results_db.fetch_chart_hallucination(db_path)
    if charts:
        from docrag.eval.chart_labels import write_tables as write_chart_tables

        tolerance = next((c["tolerance"] for c in charts if c["tolerance"] is not None), None)
        written += write_chart_tables(charts, tolerance, tables, figures if with_figures else None)
    from docrag.eval.judge_validation import rows_from_db
    from docrag.eval.judge_validation import write_tables as write_judge_tables

    judge_rows = rows_from_db(db_path)
    if judge_rows:
        written += write_judge_tables(judge_rows, tables)

    meta = results_db.fetch_run_meta(db_path)
    failed_dir = settings.results_dir / "runs" / "failed"
    failed = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(failed_dir.glob("*.json"))]
    if meta or failed:
        h, rows = run_process_table(runs, meta, failed)
        (tables / "run_processes.md").write_text(
            "# How each run ran\n\nPeak RSS: the run's own process (a page-index run in a "
            "child process) or the sweep process so far; cache hits and misses: content-cache "
            "lookups during the run. Runs saved before D63 have none.\n\n"
            + md_table(h, [[_fmt(x) for x in r] for r in rows]),
            encoding="utf-8",
        )
        write_csv(tables / "run_processes.csv", h, rows)
        written += [tables / "run_processes.md", tables / "run_processes.csv"]

    (tables / "runs.json").write_text(json.dumps(runs, indent=1, default=str), encoding="utf-8")
    written.append(tables / "runs.json")

    if with_figures and runs:
        from docrag.eval.figures import render_all_figures

        written += render_all_figures(runs, figures)
    return written

"""DuckDB results store: one row per run (keyed by run hash) plus per-question rows."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import duckdb

from docrag.config import get_settings
from docrag.schemas import QuestionScore, RunSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_hash VARCHAR PRIMARY KEY,
    run_name VARCHAR,
    arm_factor VARCHAR,
    arm_kind VARCHAR,
    config_json VARCHAR,
    index_signature VARCHAR,
    n_questions INTEGER,
    metrics_json VARCHAR,
    per_category_json VARCHAR,
    latency_p50_ms DOUBLE,
    latency_p95_ms DOUBLE,
    cost_usd DOUBLE,
    index_size_mb DOUBLE,
    ingest_seconds DOUBLE,
    started_at VARCHAR,
    finished_at VARCHAR,
    git_commit VARCHAR,
    env_profile VARCHAR,
    stub BOOLEAN DEFAULT FALSE
);
CREATE TABLE IF NOT EXISTS question_results (
    run_hash VARCHAR,
    qid VARCHAR,
    category VARCHAR,
    answer_type VARCHAR,
    difficulty VARCHAR,
    predicted VARCHAR,
    gold VARCHAR,
    correct BOOLEAN,
    exact_match BOOLEAN,
    judge_score DOUBLE,
    judge_rationale VARCHAR,
    refusal_correct BOOLEAN,
    element_recall_json VARCHAR,
    page_recall_json VARCHAR,
    ndcg10 DOUBLE,
    mrr DOUBLE,
    citation_precision DOUBLE,
    n_ungrounded INTEGER,
    n_cited INTEGER,
    latency_ms DOUBLE,
    cost_usd DOUBLE,
    retrieved_ids_json VARCHAR,
    PRIMARY KEY (run_hash, qid)
);
CREATE TABLE IF NOT EXISTS ingest_runs (
    parse_signature VARCHAR,
    started_at VARCHAR,
    n_docs INTEGER,
    n_pages INTEGER,
    elements_by_type_json VARCHAR,
    cache_hit_rate DOUBLE,
    wall_seconds DOUBLE,
    cost_usd DOUBLE,
    parser VARCHAR
);
CREATE TABLE IF NOT EXISTS chart_hallucination (
    element_id VARCHAR PRIMARY KEY,
    doc_id VARCHAR,
    chart_type VARCHAR,
    n_values INTEGER,
    n_within_tol INTEGER,
    n_missing INTEGER,
    n_fabricated INTEGER,
    mean_abs_rel_err DOUBLE,
    labeled_by VARCHAR,
    notes VARCHAR
);
CREATE TABLE IF NOT EXISTS judge_validation (
    run_hash VARCHAR,
    qid VARCHAR,
    human_correct BOOLEAN,
    judge_correct BOOLEAN,
    labeler VARCHAR,
    PRIMARY KEY (run_hash, qid)
);
"""


# Columns added after the first release; applied to existing databases on connect.
MIGRATIONS = (
    "ALTER TABLE question_results ADD COLUMN IF NOT EXISTS input_tokens BIGINT DEFAULT 0",
    "ALTER TABLE question_results ADD COLUMN IF NOT EXISTS output_tokens BIGINT DEFAULT 0",
    "ALTER TABLE question_results ADD COLUMN IF NOT EXISTS judge_input_tokens BIGINT DEFAULT 0",
    "ALTER TABLE question_results ADD COLUMN IF NOT EXISTS judge_output_tokens BIGINT DEFAULT 0",
    "ALTER TABLE chart_hallucination ADD COLUMN IF NOT EXISTS tolerance DOUBLE",
    # D60: an unusable answer is scored as a no-answer; rows written before D60 had none (any
    # unusable reply failed the whole run then), so FALSE is their true value
    "ALTER TABLE question_results ADD COLUMN IF NOT EXISTS no_answer BOOLEAN DEFAULT FALSE",
    "ALTER TABLE question_results ADD COLUMN IF NOT EXISTS no_answer_reason VARCHAR",
    # D63: the process that ran it (child or sweep), its peak memory, cache hits and misses
    "ALTER TABLE runs ADD COLUMN IF NOT EXISTS run_meta_json VARCHAR",
    # D64: judge validation samples distinct answers from every run (one row per scored item,
    # under the run it was drawn for)
    "ALTER TABLE judge_validation ADD COLUMN IF NOT EXISTS item VARCHAR",
    "ALTER TABLE judge_validation ADD COLUMN IF NOT EXISTS suggested VARCHAR",
    "ALTER TABLE judge_validation ADD COLUMN IF NOT EXISTS n_runs INTEGER",
    "ALTER TABLE judge_validation ADD COLUMN IF NOT EXISTS verdicts_agree BOOLEAN",
)

RUN_COLUMNS = (
    "run_hash, run_name, arm_factor, arm_kind, config_json, index_signature, n_questions, "
    "metrics_json, per_category_json, latency_p50_ms, latency_p95_ms, cost_usd, index_size_mb, "
    "ingest_seconds, started_at, finished_at, git_commit, env_profile, stub"
)
QUESTION_COLUMNS = (
    "run_hash, qid, category, answer_type, difficulty, predicted, gold, correct, exact_match, "
    "judge_score, judge_rationale, refusal_correct, element_recall_json, page_recall_json, "
    "ndcg10, mrr, citation_precision, n_ungrounded, n_cited, latency_ms, cost_usd, "
    "retrieved_ids_json, input_tokens, output_tokens, judge_input_tokens, judge_output_tokens, "
    "no_answer, no_answer_reason"
)


CHART_COLUMNS = (
    "element_id, doc_id, chart_type, n_values, n_within_tol, n_missing, n_fabricated, "
    "mean_abs_rel_err, labeled_by, notes, tolerance"
)


def _placeholders(columns: str) -> str:
    return ", ".join("?" for _ in columns.split(","))


def connect(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    path = path or get_settings().runs_db
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    con.execute(SCHEMA)
    for stmt in MIGRATIONS:
        con.execute(stmt)
    return con


def connect_read_only(path: Path | None = None) -> duckdb.DuckDBPyConnection | None:
    """Read-only connection for ``docrag status``; ``None`` when the database does not exist.

    Never creates or migrates the file (tables or columns may therefore be missing).
    """
    path = path or get_settings().runs_db
    if not path.exists():
        return None
    return duckdb.connect(str(path), read_only=True)


def run_exists(run_hash: str, path: Path | None = None) -> bool:
    con = connect(path)
    try:
        row = con.execute("SELECT 1 FROM runs WHERE run_hash = ?", [run_hash]).fetchone()
        return row is not None
    finally:
        con.close()


def upsert_run(
    summary: RunSummary,
    scores: Sequence[QuestionScore],
    stub: bool = False,
    path: Path | None = None,
) -> None:
    con = connect(path)
    try:
        con.execute("DELETE FROM question_results WHERE run_hash = ?", [summary.run_hash])
        con.execute("DELETE FROM runs WHERE run_hash = ?", [summary.run_hash])
        con.execute(
            f"INSERT INTO runs ({RUN_COLUMNS}) VALUES ({_placeholders(RUN_COLUMNS)})",
            [
                summary.run_hash,
                summary.run_name,
                summary.arm_factor,
                summary.arm_kind,
                json.dumps(summary.config, sort_keys=True),
                summary.config.get("_index_signature", ""),
                summary.n_questions,
                json.dumps(summary.metrics),
                json.dumps(summary.per_category),
                summary.latency_p50_ms,
                summary.latency_p95_ms,
                summary.cost_usd,
                summary.index_size_mb,
                summary.ingest_seconds,
                summary.started_at,
                summary.finished_at,
                summary.git_commit,
                summary.env_profile,
                stub,
            ],
        )
        rows = [
            [
                summary.run_hash,
                s.qid,
                s.category,
                s.answer_type,
                s.difficulty,
                s.predicted,
                s.gold,
                s.correct,
                s.exact_match,
                s.judge_score,
                s.judge_rationale,
                s.refusal_correct,
                json.dumps(s.element_recall),
                json.dumps(s.page_recall),
                s.ndcg10,
                s.mrr,
                s.citation_precision,
                s.n_ungrounded,
                s.n_cited,
                s.latency_ms,
                s.cost_usd,
                json.dumps(s.retrieved_ids),
                s.input_tokens,
                s.output_tokens,
                s.judge_input_tokens,
                s.judge_output_tokens,
                s.no_answer,
                s.no_answer_reason,
            ]
            for s in scores
        ]
        if rows:
            con.executemany(
                f"INSERT INTO question_results ({QUESTION_COLUMNS}) "
                f"VALUES ({_placeholders(QUESTION_COLUMNS)})",
                rows,
            )
    finally:
        con.close()


def insert_ingest_run(row: dict[str, Any], path: Path | None = None) -> None:
    con = connect(path)
    try:
        con.execute(
            "INSERT INTO ingest_runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                row["parse_signature"],
                row["started_at"],
                row["n_docs"],
                row["n_pages"],
                json.dumps(row["elements_by_type"]),
                row["cache_hit_rate"],
                row["wall_seconds"],
                row["cost_usd"],
                row["parser"],
            ],
        )
    finally:
        con.close()


def fetch_runs(path: Path | None = None) -> list[dict[str, Any]]:
    con = connect(path)
    try:
        cur = con.execute("SELECT * FROM runs ORDER BY arm_kind, arm_factor, run_name")
        cols = [d[0] for d in cur.description]
        out = []
        for r in cur.fetchall():
            d = dict(zip(cols, r, strict=True))
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            d["per_category"] = json.loads(d.pop("per_category_json") or "{}")
            d["config"] = json.loads(d.pop("config_json") or "{}")
            out.append(d)
        return out
    finally:
        con.close()


def fetch_question_results(run_hash: str, path: Path | None = None) -> list[dict[str, Any]]:
    con = connect(path)
    try:
        cur = con.execute(
            "SELECT * FROM question_results WHERE run_hash = ? ORDER BY qid", [run_hash]
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
    finally:
        con.close()


def fetch_question_rows(path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    """Every run's per-question rows, by run hash (the paired tests, the no-answer counts, how
    each answer was scored and the citation counts behind the D69 bounds)."""
    con = connect(path)
    try:
        rows = _fetch_dicts(
            con,
            "SELECT run_hash, qid, answer_type, correct, no_answer, judge_score, "
            "element_recall_json, page_recall_json, ndcg10, mrr, citation_precision, "
            "n_ungrounded, n_cited FROM question_results "
            "ORDER BY run_hash, qid",
        )
    finally:
        con.close()
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["run_hash"], []).append(r)
    return out


def set_run_meta(run_hash: str, meta: dict[str, Any], path: Path | None = None) -> None:
    """Attach metadata about how a saved run was executed (D63); the run's results are not
    touched."""
    con = connect(path)
    try:
        con.execute(
            "UPDATE runs SET run_meta_json = ? WHERE run_hash = ?",
            [json.dumps(meta, default=str), run_hash],
        )
    finally:
        con.close()


def fetch_run_meta(path: Path | None = None) -> dict[str, dict[str, Any]]:
    """run hash -> its metadata, for the runs that have it."""
    con = connect(path)
    try:
        rows = con.execute(
            "SELECT run_hash, run_meta_json FROM runs WHERE run_meta_json IS NOT NULL"
        ).fetchall()
    finally:
        con.close()
    return {h: json.loads(m) for h, m in rows}


def _fetch_dicts(con: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, Any]]:
    cur = con.execute(sql)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def replace_chart_hallucination(
    per_chart: Sequence[dict[str, Any]], tolerance: float, path: Path | None = None
) -> None:
    """Store the per-chart comparison of VLM readings against hand labels (replaces all rows)."""
    con = connect(path)
    try:
        con.execute("DELETE FROM chart_hallucination")
        for c in per_chart:
            con.execute(
                f"INSERT INTO chart_hallucination ({CHART_COLUMNS}) "
                f"VALUES ({_placeholders(CHART_COLUMNS)})",
                [
                    c["element_id"],
                    c["doc_id"],
                    c["chart_type"],
                    c["n_values"],
                    c["n_within_tol"],
                    c["n_missing"],
                    c["n_fabricated"],
                    c["mean_abs_rel_err"],
                    c.get("labeled_by", ""),
                    c.get("notes", ""),
                    tolerance,
                ],
            )
    finally:
        con.close()


def fetch_chart_hallucination(path: Path | None = None) -> list[dict[str, Any]]:
    con = connect(path)
    try:
        return _fetch_dicts(
            con, f"SELECT {CHART_COLUMNS} FROM chart_hallucination ORDER BY element_id"
        )
    finally:
        con.close()


def replace_judge_validation(rows: Iterable[Mapping[str, Any]], path: Path | None = None) -> None:
    """Store the scored judge-validation items (replaces every stored row): the author's label,
    the judge's verdict and the suggestion of each item, under the run it was drawn for."""
    con = connect(path)
    try:
        con.execute("DELETE FROM judge_validation")
        for r in rows:
            con.execute(
                "INSERT INTO judge_validation (run_hash, qid, human_correct, judge_correct, "
                "labeler, item, suggested, n_runs, verdicts_agree) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    r["run_hash"],
                    r["qid"],
                    bool(r["human_correct"]),
                    bool(r["judge_correct"]),
                    r.get("labeler", ""),
                    r.get("item"),
                    r.get("suggested"),
                    r.get("n_runs"),
                    r.get("verdicts_agree"),
                ],
            )
    finally:
        con.close()


def fetch_judge_validation(path: Path | None = None) -> list[dict[str, Any]]:
    """The stored judge-validation items with their run's name and config, and the gold answer
    and prediction of the run each item was credited to (to list the disagreements)."""
    con = connect(path)
    try:
        rows = _fetch_dicts(
            con,
            "SELECT j.run_hash, j.qid, j.human_correct, j.judge_correct, j.labeler, j.item, "
            "j.suggested, j.n_runs, j.verdicts_agree, r.run_name, r.config_json, "
            "q.gold, q.predicted "
            "FROM judge_validation j LEFT JOIN runs r ON j.run_hash = r.run_hash "
            "LEFT JOIN question_results q ON j.run_hash = q.run_hash AND j.qid = q.qid "
            "ORDER BY j.item, j.run_hash, j.qid",
        )
    finally:
        con.close()
    out = []
    for r in rows:
        r["human_correct"] = bool(r["human_correct"])
        r["judge_correct"] = bool(r["judge_correct"])
        r["run_name"] = r["run_name"] or r["run_hash"]
        r["config"] = json.loads(r.pop("config_json") or "{}")
        out.append(r)
    return out

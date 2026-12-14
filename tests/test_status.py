"""`docrag status` (read-only overview), the usage ledger, per-query tokens, the spend ceiling."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import DEFAULT_BASE_CONFIG, PAID_BASE_CONFIG, get_settings, load_config
from docrag.eval import results_db
from docrag.eval.report import build_report, systems_table
from docrag.eval.runner import aggregate, run_eval, run_key
from docrag.generate.llm import LLMClient, Message
from docrag.index.store import index_dir
from docrag.ingest.pipeline import ingest_corpus, layout_dir, parsed_dir
from docrag.schemas import QuestionScore, RunSummary
from docrag.status import collect_status, render_status
from docrag.utils.cache import ContentCache
from docrag.utils.cost import SpendCeilingExceeded, SpendTracker
from docrag.utils.logging import get_console
from docrag.utils.usage import RateLimiter, UsageStore, default_store_path
from tests.fakes import FakeOpenAI
from tests.test_integration import _cfg, corpus  # noqa: F401  (fixture re-export)

NOW = time.time()


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    """Every file and directory under ``root`` with size and mtime (read-only check)."""
    out: dict[str, tuple[int, int]] = {}
    for p in sorted(root.rglob("*")):
        st = p.stat()
        out[p.relative_to(root).as_posix()] = (0 if p.is_dir() else st.st_size, st.st_mtime_ns)
    return out


def _write(path: Path, text: str = "{}", mtime: float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def _project(tmp_path: Path) -> Any:
    """A project state on disk: 4 filings, layout for 3, real enrichment for 1, stub for 2,
    a text index, candidates + goldset, one real and one stub run, usage for one model."""
    settings = get_settings()
    docs = [
        {"doc_id": f"CO{i}_2024", "n_pages": 10 * (i + 1), "sector": "technology"} for i in range(4)
    ]
    manifest = _write(settings.raw_dir / "manifest.json", json.dumps({"documents": docs}))
    cfg = load_config(
        DEFAULT_BASE_CONFIG,
        inline={
            "corpus.manifest": manifest.as_posix(),
            "eval.goldset": (settings.eval_dir / "goldset.jsonl").as_posix(),
        },
    )
    # layout files written 100 s, then 90 s, apart: 10 pages -> 20 pages (5 s/page) -> 30 pages (3 s/page)
    start = NOW - 3600
    for doc, t in zip(docs[:3], (start, start + 100, start + 190), strict=True):
        _write(layout_dir(cfg) / f"{doc['doc_id']}.json", mtime=t)
    _write(parsed_dir(cfg) / "CO0_2024.json")
    for doc in docs[:2]:
        _write(parsed_dir(cfg, stub=True) / f"{doc['doc_id']}.json")
    _write(parsed_dir(cfg, stub=True) / "ingest_report.json")
    _write(parsed_dir(cfg).parent / "0123456789abcdef-stub" / "CO0_2024.json")
    _write(parsed_dir(cfg).parent / "0123456789abcdef-stub" / "ingest_report.json")
    _write(
        index_dir(cfg) / "meta.json",
        json.dumps(
            {"n_chunks": 120, "n_embedded": 110, "n_docs": 3, "embedder": "hash:x", "stub": True}
        ),
    )
    _write(settings.eval_dir / "candidates.jsonl", "\n".join(["{}"] * 7) + "\n")
    _write(settings.eval_dir / "goldset.jsonl", "\n".join(["{}"] * 3) + "\n")
    _write(
        settings.eval_dir / "review_progress.json",
        json.dumps(
            {
                "c1": {"status": "accepted"},
                "c2": {"status": "accepted"},
                "c3": {"status": "edited"},
                "c4": {"status": "rejected"},
            }
        ),
    )
    for name, stub in (("base", False), ("smoke", True)):
        results_db.upsert_run(
            RunSummary(
                run_hash=f"hash-{name}",
                run_name=name,
                arm_factor="base",
                arm_kind="base",
                config={},
                n_questions=3,
                metrics={"accuracy": 0.5},
                per_category={},
                latency_p50_ms=1,
                latency_p95_ms=2,
                cost_usd=0,
                index_size_mb=0,
                ingest_seconds=0,
                started_at="2026-11-10T00:00:00",
                finished_at="2026-11-10T01:00:00",
            ),
            [],
            stub=stub,
        )
    judge = cfg.models.llm("judge")
    store = UsageStore(default_store_path())
    limiter = RateLimiter(judge.usage_key, judge.model, judge.limits, store, clock=lambda: NOW)
    for _ in range(3):
        rid, _ = limiter.acquire(100)
        limiter.settle(rid, 500, 40)
    store.close()
    return cfg


def test_status_reports_every_area(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _project(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "secret-value-123")
    get_settings.cache_clear()
    s = collect_status(cfg, now=NOW)

    assert s["corpus"]["filings"] == 4 and s["corpus"]["pages"] == 100
    lay = s["layout"]
    assert (lay["state"], lay["docs_done"], lay["docs_total"]) == ("partial", 3, 4)
    assert (lay["pages_done"], lay["pages_total"]) == (60, 100)
    assert lay["s_per_page"] == 4.0  # median of 100 s / 20 pages and 90 s / 30 pages
    assert lay["eta_seconds"] == 160  # 40 remaining pages at 4 s/page
    assert lay["minutes_since_last_write"] == pytest.approx((3600 - 190) / 60, abs=0.1)

    e = s["enrichment"]
    assert e["real"]["docs_done"] == 1 and not e["real"]["complete"]
    assert e["stub"]["docs_done"] == 2 and e["stub"]["docs_total"] == 4
    assert e["other_signatures"] == [{"name": "0123456789abcdef-stub", "docs": 1}]
    assert e["chart_vlm"] == cfg.models.llm("chart_vlm").model

    assert s["indexes"]["text"]["built"] and s["indexes"]["text"]["meta"]["n_chunks"] == 120
    assert not s["indexes"]["vision"]["built"]
    assert s["eval"]["candidates"] == 7 and s["eval"]["goldset_verified"] == 3
    assert s["eval"]["review_decisions"] == {"accepted": 2, "edited": 1, "rejected": 1}
    runs = {r["run_name"]: r for r in s["runs"]["runs"]}
    assert set(runs) == {"base", "smoke"} and runs["smoke"]["stub"] and not runs["base"]["stub"]
    assert runs["base"]["accuracy"] == 0.5

    usage = {u["model"]: u for u in s["usage"]}
    g = usage[cfg.models.llm("judge").model]
    assert sorted(g["roles"]) == ["judge", "question_generator"]  # chart_vlm: Gemini Flash
    assert (g["requests"], g["input_tokens"], g["output_tokens"]) == (3, 1500, 120)
    assert g["requests_left"] == g["rpd"] - 3
    assert "IST" in g["resets_at"]
    assert g["all_time"] == {"requests": 3, "input_tokens": 1500, "output_tokens": 120}
    m = usage[cfg.models.llm("answerer").model]
    assert m["requests"] == 0 and m["requests_left"] is None  # Mistral: no daily request limit
    assert m["tokens_left_month"] == m["tpmo"]

    assert s["api_keys"] == {"MISTRAL_API_KEY": False, "GEMINI_API_KEY": True}  # yes/no only
    assert "secret-value-123" not in json.dumps(s, default=str)
    assert s["spend"] == {
        "ceiling_usd": 5.0,
        "spent_usd": 0.0,
        "estimated_usd": 0.0,
        "by_family": {},
        "by_origin": {},
        "estimates": [],
    }


def test_status_is_read_only(tmp_path: Path) -> None:
    cfg = _project(tmp_path)
    before = _tree(tmp_path)
    collect_status(cfg, now=NOW)
    result = CliRunner().invoke(app, ["status"])
    assert result.exit_code == 0, result.output
    assert _tree(tmp_path) == before  # nothing created, modified or deleted; no log file


def test_status_on_an_empty_checkout_creates_nothing(tmp_path: Path) -> None:
    before = _tree(tmp_path)
    settings = get_settings()
    cfg = load_config(
        DEFAULT_BASE_CONFIG,
        inline={
            "corpus.manifest": (settings.raw_dir / "manifest.json").as_posix(),
            # the configured path is repo-relative: a goldset committed to the repository
            # (results-draft) must not count as this empty checkout's
            "eval.goldset": (settings.eval_dir / "goldset.jsonl").as_posix(),
        },
    )
    s = collect_status(cfg, now=NOW)
    render_status(s, get_console())
    assert s["corpus"] == {
        "manifest": str(get_settings().raw_dir / "manifest.json"),
        "manifest_exists": False,
        "filings": 0,
        "pages": 0,
    }
    assert s["layout"]["state"] == "not started" and s["layout"]["s_per_page"] is None
    assert s["eval"]["candidates"] is None and s["eval"]["goldset_verified"] is None
    assert not s["runs"]["exists"] and s["runs"]["runs"] == []
    assert all(u["requests"] == 0 for u in s["usage"])
    assert _tree(tmp_path) == before


def test_status_cli_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _project(tmp_path)
    monkeypatch.setenv("MISTRAL_API_KEY", "another-secret-456")
    get_settings.cache_clear()
    result = CliRunner().invoke(app, ["status"], env={"COLUMNS": "200"})
    assert result.exit_code == 0, result.output
    out = result.output
    for expected in (
        "layout parse",
        "enrichment",
        "real (API)",
        "stub (key-free)",
        "verified goldset",
        "results/runs.duckdb",
        "MISTRAL_API_KEY",
        "GEMINI_API_KEY",
        "API usage today and remaining quota",
        "requests today",
    ):
        assert expected in out, expected
    assert "another-secret-456" not in out
    as_json = CliRunner().invoke(app, ["status", "--json"])
    assert as_json.exit_code == 0
    assert "another-secret-456" not in as_json.output


def test_status_shows_a_provider_reported_quota_stop(tmp_path: Path) -> None:
    cfg = _project(tmp_path)
    judge = cfg.models.llm("judge")
    store = UsageStore(default_store_path())
    RateLimiter(
        judge.usage_key, judge.model, judge.limits, store, clock=lambda: NOW
    ).mark_exhausted("daily")
    store.close()
    g = next(u for u in collect_status(cfg, now=NOW)["usage"] if u["model"] == judge.model)
    assert g["provider_reported_exhausted"] and g["requests_left"] == 0


# ---------------------------------------------------------------------------------------
# Usage ledger through the client, tokens per query, spend ceiling
# ---------------------------------------------------------------------------------------


def test_ledger_records_requests_and_tokens_per_model_per_day(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    fake = FakeOpenAI()
    for role in ("answerer", "table_llm", "judge"):
        client = LLMClient(cfg.models.llm(role), cache=ContentCache(directory=tmp_path / "c"))
        monkeypatch.setattr(client, "_get_openai_client", lambda: fake)
        client.complete([Message.user(f"hello from {role}")])
        client.complete([Message.user(f"hello from {role}")])  # cache hit: not a request
        again = client.complete([Message.user(f"again {role}")]).usage.cost_usd
        assert again > 0.0  # both providers are metered (Gemini paid tier, Mistral list prices)
    usage = {u["model"]: u for u in collect_status(cfg)["usage"]}
    small = usage[cfg.models.llm("answerer").model]  # answerer + table_llm share one bucket
    assert (small["requests"], small["input_tokens"], small["output_tokens"]) == (4, 400, 80)
    gemini = usage[cfg.models.llm("judge").model]
    assert (gemini["requests"], gemini["input_tokens"], gemini["output_tokens"]) == (2, 200, 40)
    assert gemini["requests_left"] == gemini["rpd"] - 2
    assert usage[cfg.models.llm("generator_alt").model]["requests"] == 0


def test_tokens_per_query_in_metrics_db_and_systems_table(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    summary = run_eval(cfg, stub=True)
    m = summary.metrics
    assert m["input_tokens_per_query"] > 0 and m["output_tokens_per_query"] > 0
    assert m["tokens_per_query"] == pytest.approx(
        m["input_tokens_per_query"] + m["output_tokens_per_query"], abs=1e-3
    )
    assert m["cost_per_query_usd"] == 0.0
    rows = results_db.fetch_question_results(run_key(cfg, stub=True))
    assert all(r["input_tokens"] > 0 and r["output_tokens"] > 0 for r in rows)
    assert sum(r["input_tokens"] for r in rows) / len(rows) == pytest.approx(
        m["input_tokens_per_query"], abs=1e-3
    )
    headers, table = systems_table(results_db.fetch_runs())
    assert headers[:2] == ["arm", "factor"]
    i_tok, i_cost = headers.index("input tokens / query"), headers.index("cost / query (USD)")
    assert i_cost == i_tok + 3  # tokens (in, out, judge) sit next to cost
    assert table[0][i_tok] == m["input_tokens_per_query"] and table[0][i_cost] == 0.0
    written = build_report(with_figures=False, include_stub=True)
    systems = next(p for p in written if p.name == "systems.md")
    text = systems.read_text(encoding="utf-8")
    assert "input tokens / query" in text and "cost / query (USD)" in text
    assert (systems.parent / "systems.csv").exists()


def test_judge_tokens_are_kept_apart_from_system_tokens() -> None:
    scores = [
        QuestionScore(
            qid="q1",
            category="text_lookup",
            answer_type="string",
            difficulty="easy",
            predicted="a",
            gold="a",
            input_tokens=1000,
            output_tokens=50,
            judge_input_tokens=300,
            judge_output_tokens=20,
        ),
        QuestionScore(
            qid="q2",
            category="table_lookup",
            answer_type="numeric",
            difficulty="easy",
            predicted="1",
            gold="1",
            input_tokens=3000,
            output_tokens=150,
        ),
    ]
    overall, per_cat = aggregate(scores, [1, 5])
    assert overall["input_tokens_per_query"] == 2000 and overall["output_tokens_per_query"] == 100
    assert overall["tokens_per_query"] == 2100 and overall["judge_tokens_per_query"] == 160
    assert per_cat["text_lookup"]["judge_tokens_per_query"] == 320


def test_old_results_db_is_migrated_on_connect(tmp_path: Path) -> None:
    import duckdb

    db = tmp_path / "old.duckdb"
    con = duckdb.connect(str(db))
    con.execute(results_db.SCHEMA)  # the original schema has no token columns
    cols = {r[0] for r in con.execute("DESCRIBE question_results").fetchall()}
    con.close()
    assert "input_tokens" not in cols
    con = results_db.connect(db)
    cols = {r[0] for r in con.execute("DESCRIBE question_results").fetchall()}
    con.close()
    assert {"input_tokens", "output_tokens", "judge_input_tokens", "judge_output_tokens"} <= cols


def test_spend_ceiling_still_stops_the_paid_stack(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(PAID_BASE_CONFIG).models.llm("question_generator")  # gpt-5-mini, priced
    assert cfg.input_price_per_m > 0
    fake = FakeOpenAI()
    probe = LLMClient(cfg, cache=ContentCache(directory=tmp_path / "p"))
    worst = probe._worst_case_usd([Message.user("one")], None, None, cfg.max_tokens)
    # room for one request's worst case, but not for a second one on top of the first's cost
    tracker = SpendTracker(ledger_dir=tmp_path / "spend", ceiling_usd=worst + 0.00003)
    client = LLMClient(cfg, cache=ContentCache(directory=tmp_path / "c"), tracker=tracker)
    monkeypatch.setattr(client, "_get_openai_client", lambda: fake)
    first = client.complete([Message.user("one")])
    assert first.usage.cost_usd == pytest.approx(100 * 0.25e-6 + 20 * 2e-6)  # $0.000065
    with pytest.raises(SpendCeilingExceeded, match="stopping before sending it"):
        client.complete([Message.user("two")])
    # the request that could have crossed the ceiling was never sent: no overshoot
    assert len(fake.requests) == 1 and tracker.total_usd <= tracker.ceiling_usd
    assert tracker.reserved_usd == 0
    # what was paid for stays cached and replays for free
    assert client.complete([Message.user("one")]).cached and len(fake.requests) == 1
    tracker.close()

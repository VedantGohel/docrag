"""Every API stage resumes from the content cache after a daily-quota stop.

A fake provider (``QuotaAfter``) lets the first N provider calls through and then raises the
same ``QuotaExhausted`` the rate limiter raises. For each stage the tests check that

* the stage stops with that error and writes nothing that looks complete,
* re-running the same call continues, and no provider call is ever made twice,
* a further re-run makes no provider calls at all.
"""

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from PIL import Image

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config, load_yaml
from docrag.eval import judge_validation as jv
from docrag.eval import results_db
from docrag.eval.chart_labels import run_labeling as run_chart_labeling
from docrag.eval.generate_candidates import generate_candidates
from docrag.eval.judge import Judge
from docrag.eval.runner import run_ablations, run_eval, run_key
from docrag.generate.llm import LLMClient
from docrag.generate.prompts import get_prompt
from docrag.ingest.pipeline import ingest_corpus, layout_path, parsed_dir
from docrag.ingest.render import page_image_path
from docrag.retrieve.query_transform import QueryTransformer
from docrag.schemas import ParsedDocument, QuestionScore, RunSummary
from docrag.utils.usage import EXIT_CODE_QUOTA_STOP, QuotaExhausted
from tests.fakes import QuotaAfter
from tests.test_integration import GOLD, _cfg, corpus  # noqa: F401  (fixture re-export)

pytestmark = pytest.mark.integration

LATENCY_KEYS = ("latency_p50_ms", "latency_p95_ms")


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> QuotaAfter:
    """Provider with unlimited quota until a test sets ``provider.allowed``."""
    fake = QuotaAfter(None)
    monkeypatch.setattr(LLMClient, "_call", fake.wrap(LLMClient._call))
    return fake


@pytest.fixture
def llm_backed_stages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the judge and the query transform go through ``LLMClient`` (stub provider) instead
    of their offline shortcuts, so every LLM call site of a run is exercised."""
    import docrag.eval.runner as runner
    import docrag.retrieve.router as router

    def judge(cfg: Any, stub: bool = False) -> Judge:
        j = Judge(cfg, stub=True)
        j.stub = False
        return j

    def transformer(cfg: Any, stub: bool = False) -> QueryTransformer:
        t = QueryTransformer(cfg, stub=True)
        t.stub = False
        return t

    monkeypatch.setattr(runner, "Judge", judge)
    monkeypatch.setattr(router, "QueryTransformer", transformer)


def _no_repeats(provider: QuotaAfter) -> None:
    assert len(set(provider.fingerprints)) == len(provider.fingerprints) == provider.calls


def _without_latency(metrics: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in metrics.items() if k not in LATENCY_KEYS}


def _clone(parsed: ParsedDocument, doc_id: str) -> ParsedDocument:
    text = json.dumps(parsed.model_dump(mode="json")).replace(parsed.doc.doc_id, doc_id)
    return ParsedDocument.model_validate_json(text)


# ---------------------------------------------------------------------------------------
# ingest enrichment (figure readings + table summaries)
# ---------------------------------------------------------------------------------------


def _layout_corpus(parsed_doc: ParsedDocument, tmp_path: Path) -> Any:
    """Three documents with a cached layout parse (one figure crop + one table each)."""
    settings = get_settings()
    doc_ids = ["DOCA_2024", "DOCB_2024", "DOCC_2024"]
    manifest = settings.raw_dir / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    docs = [_clone(parsed_doc, d) for d in doc_ids]
    manifest.write_text(
        json.dumps({"documents": [d.doc.model_dump() for d in docs]}), encoding="utf-8"
    )
    cfg = load_config(
        DEFAULT_BASE_CONFIG, inline={"corpus.manifest": manifest.as_posix(), "ingest.dpi": 72}
    )
    for i, d in enumerate(docs):
        crop = tmp_path / "crops" / f"{d.doc.doc_id}.png"
        crop.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (300, 200), (40 * i, 90, 160)).save(crop)  # 60,000 px > the size floor
        for el in d.elements:
            if el.figure is not None:
                el.figure = None
                el.image_path = str(crop)
            if el.table_markdown:
                el.table_summary = None
                el.table_markdown += f"\n| {d.doc.doc_id} | {i} | {i + 1} |"
        d.parser = "docling"
        path = layout_path(cfg, d.doc.doc_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d.model_dump(mode="json")), encoding="utf-8")
    return cfg


def test_enrichment_resumes_after_quota_stop(
    parsed_doc: ParsedDocument, tmp_path: Path, provider: QuotaAfter
) -> None:
    cfg = _layout_corpus(parsed_doc, tmp_path)
    layout_before = {p.name: p.read_bytes() for p in layout_path(cfg, "x").parent.glob("*.json")}
    provider.allowed = 3  # doc A (2 calls), doc B's first call, then the quota is gone
    with pytest.raises(QuotaExhausted, match="daily quota used"):
        ingest_corpus(cfg, stub=True)
    out = parsed_dir(cfg, stub=True)
    assert sorted(p.name for p in out.glob("*.json")) == ["DOCA_2024.json"]
    assert not (out / "ingest_report.json").exists()
    con = results_db.connect()
    assert con.execute("SELECT count(*) FROM ingest_runs").fetchone()[0] == 0
    con.close()

    provider.allowed = None
    report = ingest_corpus(cfg, stub=True)
    assert report["n_docs"] == 3 and report["n_docs_cached"] == 1
    assert provider.calls == 6  # 3 before the stop + 3 after: nothing was repeated
    _no_repeats(provider)
    # doc B's call that finished before the stop was replayed from the cache, not re-sent
    assert report["cache_stats"]["hits"] == 1 and report["cache_stats"]["misses"] == 3
    done = [ParsedDocument.model_validate_json(p.read_text("utf-8")) for p in out.glob("D*.json")]
    assert len(done) == 3
    for d in done:
        assert all(e.figure is not None for e in d.elements if e.image_path)
        assert all(e.table_summary for e in d.elements if e.table_markdown)

    assert ingest_corpus(cfg, stub=True)["n_docs_cached"] == 3
    assert provider.calls == 6
    # the cached layout parse is only ever read
    assert layout_before == {
        p.name: p.read_bytes() for p in layout_path(cfg, "x").parent.glob("*.json")
    }


# ---------------------------------------------------------------------------------------
# eval-candidates
# ---------------------------------------------------------------------------------------


def test_candidate_generation_resumes_after_quota_stop(
    parsed_doc: ParsedDocument, tmp_path: Path, provider: QuotaAfter
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.dpi": 72})
    docs = [parsed_doc, _clone(parsed_doc, "TESTB_2024")]
    for d in docs:
        for pg in d.pages:
            p = page_image_path(d.doc.doc_id, pg.page, 72)
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (340, 440), (255, 255, 255)).save(p)
    out = tmp_path / "candidates.jsonl"

    provider.allowed = 1
    with pytest.raises(QuotaExhausted):
        generate_candidates(cfg, n_candidates=8, out_path=out, stub=True, parsed_docs=docs)
    assert provider.calls == 1
    assert not out.exists() and not out.with_suffix(".summary.json").exists()

    provider.allowed = None
    recs = generate_candidates(cfg, n_candidates=8, out_path=out, stub=True, parsed_docs=docs)
    assert len(recs) >= 3 and out.exists()
    n_calls = provider.calls
    assert n_calls >= 3
    _no_repeats(provider)

    again = generate_candidates(cfg, n_candidates=8, out_path=out, stub=True, parsed_docs=docs)
    assert provider.calls == n_calls  # fully served from the cache
    assert [r.model_dump() for r in again] == [r.model_dump() for r in recs]


# ---------------------------------------------------------------------------------------
# run (query transform + answer + judge), pipelines A and B
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("pipeline", ["A", "B"])
def test_run_resumes_after_quota_stop_and_never_writes_a_partial_run(
    corpus: tuple[Path, Path],  # noqa: F811
    pipeline: str,
    provider: QuotaAfter,
    llm_backed_stages: None,
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold, pipeline=pipeline, **{"retrieval.query_transform": "rewrite"})
    ingest_corpus(cfg, stub=True)
    assert provider.calls == 0  # the naive parser needs no enrichment calls

    provider.allowed = 7  # a few questions in
    with pytest.raises(QuotaExhausted):
        run_eval(cfg, stub=True)
    assert provider.calls == 7 and provider.refused == 1
    assert results_db.fetch_runs() == []  # the half-finished run was not recorded
    assert not results_db.run_exists(run_key(cfg, stub=True))
    con = results_db.connect()
    assert con.execute("SELECT count(*) FROM question_results").fetchone()[0] == 0
    con.close()
    assert list((get_settings().results_dir / "runs").glob("*.json")) == []

    provider.allowed = None
    summary = run_eval(cfg, stub=True)
    assert summary.n_questions == len(GOLD)
    _no_repeats(provider)
    n_calls = provider.calls
    # all three call sites were exercised: query transform, answer, judge
    v = cfg.generation.prompt_version
    for prompt in ("rewrite_system", "answer_system", "judge_system"):
        assert get_prompt(v, prompt) in provider.systems, prompt
    assert provider.systems.count(get_prompt(v, "answer_system")) == len(GOLD)
    assert [r["run_hash"] for r in results_db.fetch_runs()] == [run_key(cfg, stub=True)]
    assert len(results_db.fetch_question_results(run_key(cfg, stub=True))) == len(GOLD)

    replay = run_eval(cfg, stub=True)  # fully cached: same numbers, no provider calls
    assert provider.calls == n_calls
    assert _without_latency(replay.metrics) == _without_latency(summary.metrics)
    assert replay.per_category.keys() == summary.per_category.keys()


def test_resumed_run_reports_the_original_tokens_and_latency(
    corpus: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calls replayed from the cache carry the original call's usage, so per-query numbers do
    not collapse to zero for the part of a run that was finished before a quota stop."""
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    original = LLMClient._call_with_limits

    def slow(self: LLMClient, *args: Any, **kwargs: Any) -> Any:
        resp = original(self, *args, **kwargs)
        resp.usage.latency_ms = 1234.0  # what the provider call "took"
        return resp

    monkeypatch.setattr(LLMClient, "_call_with_limits", slow)
    first = run_eval(cfg, stub=True)
    replay = run_eval(cfg, stub=True)
    assert first.metrics["latency_p50_ms"] > 0
    assert replay.metrics["latency_p50_ms"] >= 1234.0  # replayed, not ~0 ms cache lookups
    rows = results_db.fetch_question_results(run_key(cfg, stub=True))
    assert all(r["latency_ms"] >= 1234.0 for r in rows)


# ---------------------------------------------------------------------------------------
# ablate
# ---------------------------------------------------------------------------------------


def test_ablation_sweep_resumes_after_quota_stop(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    provider: QuotaAfter,
    llm_backed_stages: None,
) -> None:
    manifest, gold = corpus
    data = load_yaml(DEFAULT_BASE_CONFIG)
    data["corpus"]["manifest"] = manifest.as_posix()
    data["eval"]["goldset"] = gold.as_posix()
    data["ingest"].update(parser="pymupdf_text", dpi=72)
    data["chunking"].update(strategy="fixed", chunk_tokens=96, overlap_tokens=16)
    data["vision"]["image_max_side"] = 512
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    base_cfg = load_config(base, inline={"run.arm_kind": "base"})
    ingest_corpus(base_cfg, stub=True)
    arms = ["base", "top_k_3", "reranker_off"]

    first = run_ablations(base, only=["base"], stub=True)
    assert [s.run_name for s in first] == ["base"]
    n_base = provider.calls
    assert n_base >= len(GOLD)

    provider.allowed = n_base + 2  # the quota runs out two calls into the next arm
    with pytest.raises(QuotaExhausted):
        run_ablations(base, only=arms, stub=True)
    assert provider.calls == n_base + 2
    assert [r["run_name"] for r in results_db.fetch_runs()] == ["base"]  # no partial arm

    provider.allowed = None
    done = run_ablations(base, only=arms, stub=True)
    assert sorted(s.run_name for s in done) == ["reranker_off", "top_k_3"]  # base was skipped
    assert sorted(r["run_name"] for r in results_db.fetch_runs()) == sorted(arms)
    assert all(r["n_questions"] == len(GOLD) for r in results_db.fetch_runs())
    _no_repeats(provider)

    n_calls = provider.calls
    assert run_ablations(base, only=arms, stub=True) == []  # everything is done
    assert provider.calls == n_calls


# ---------------------------------------------------------------------------------------
# judge (as a stage of `run`), judge-validate, chart-label
# ---------------------------------------------------------------------------------------


def test_judge_resumes_after_quota_stop(provider: QuotaAfter) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    judge = Judge(cfg, stub=True)
    judge.stub = False  # go through LLMClient (stub provider), not the offline shortcut
    pairs = [(f"question {i}", f"gold {i}", f"predicted {i}") for i in range(4)]
    provider.allowed = 2
    verdicts = []
    with pytest.raises(QuotaExhausted):
        for q, g, p in pairs:
            verdicts.append(judge.judge(q, g, p, None))
    assert len(verdicts) == 2 and provider.calls == 2
    provider.allowed = None
    resumed = [judge.judge(q, g, p, None) for q, g, p in pairs]
    assert provider.calls == 4  # the two finished verdicts were not asked for again
    _no_repeats(provider)
    assert [v[:2] for v in resumed[:2]] == [v[:2] for v in verdicts]
    assert resumed[0][2].cached and not resumed[3][2].cached


def test_judge_validation_makes_no_api_calls_and_resumes_from_its_label_file(
    tmp_path: Path, provider: QuotaAfter
) -> None:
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
        )
        for i in range(8)
    ]
    summary = RunSummary(
        run_hash="abc",
        run_name="base",
        arm_factor="base",
        arm_kind="base",
        config={},
        n_questions=8,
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
    provider.allowed = 0  # any provider call would raise
    out = tmp_path / "judge_validation"
    items, info = jv.draw_sample({"base": "abc"}, {}, n=3, per_run_cap=6, db_path=db)
    jv.freeze_sample(items, info, {"base": "abc"}, out_dir=out, db_path=db)
    first = iter(["y", "q"])
    labels = jv.run_labeling(out_dir=out, ask=lambda p, **kw: next(first))
    assert len(labels) == 1
    asked: list[str] = []

    def ask(prompt: str, **kw: object) -> str:
        asked.append(prompt)
        return "y"

    labels = jv.run_labeling(out_dir=out, ask=ask)
    assert len(labels) == 3 and len(asked) == 2  # only the two unlabeled answers were shown
    jv.score(out_dir=out, db_path=db, tables_dir=tmp_path / "tables")
    assert provider.calls == 0 and provider.refused == 0


def test_chart_labeling_makes_no_api_calls_and_resumes_from_its_label_file(
    parsed_doc: ParsedDocument, tmp_path: Path, provider: QuotaAfter
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    docs = [parsed_doc, _clone(parsed_doc, "TESTB_2024")]
    provider.allowed = 0
    labels_path = tmp_path / "chart_labels.json"
    rows_per_chart = 4
    first = iter([""] * rows_per_chart + [""] + ["q"])  # label chart 1, quit on chart 2
    labels = run_chart_labeling(
        cfg,
        n=5,
        ask=lambda p, **kw: next(first),
        opener=lambda p: None,
        labels_path=labels_path,
        parsed_docs=docs,
    )
    assert len(labels) == 1
    asked: list[str] = []

    def ask(prompt: str, **kw: object) -> str:
        asked.append(prompt)
        return ""

    labels = run_chart_labeling(
        cfg, n=5, ask=ask, opener=lambda p: None, labels_path=labels_path, parsed_docs=docs
    )
    assert len(labels) == 2 and len(asked) == rows_per_chart + 1  # only the second chart
    assert provider.calls == 0 and provider.refused == 0


# ---------------------------------------------------------------------------------------
# CLI: a quota stop is one clear line and a distinct exit code, not a traceback
# ---------------------------------------------------------------------------------------


def test_cli_prints_the_quota_message_and_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import docrag.cli as cli
    import docrag.ingest.pipeline as pipeline

    def out_of_quota(*args: Any, **kwargs: Any) -> None:
        raise QuotaExhausted(
            "gemini-flash-lite-test", "daily", datetime(2026, 11, 12, 8, 0, tzinfo=UTC)
        )

    monkeypatch.setattr(pipeline, "ingest_corpus", out_of_quota)
    monkeypatch.setattr(sys, "argv", ["docrag", "ingest"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == EXIT_CODE_QUOTA_STOP == 3
    message = (
        "gemini-flash-lite-test daily quota used; resets at 2026-11-12 13:30 IST; "
        "rerun the same command to continue"
    )
    captured = capsys.readouterr()
    assert message in captured.out
    assert "Traceback" not in captured.out + captured.err
    (log_file,) = (get_settings().results_dir / "logs").glob("ingest_*.log")
    assert message in log_file.read_text(encoding="utf-8")

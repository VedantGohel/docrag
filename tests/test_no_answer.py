"""D60: what Session B's second run taught (2026-12-15).

* An answerer reply that is billed but unusable (cut off by the token cap, invalid JSON) is a
  no-answer: scored incorrect, never judged, its cost counted, and counted per run in the
  results and the report. It no longer fails the run.
* A run that fails for any other reason no longer ends the sweep: the other runs go on and
  are saved, and the sweep exits with an error at the end. Quota, billing, spend-ceiling and
  time-budget stops still end it at once.
* generator_alt gets its own 4,096-token reasoning reserve in its arm file, so no other run's
  hash changes; the gate does not cost runs that are already finished again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import pytest
import yaml
from typer.testing import CliRunner

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config, load_yaml
from docrag.eval import results_db
from docrag.eval.runner import (
    SweepRunsFailed,
    answer_one,
    run_ablations,
    run_eval,
    run_key,
    score_question,
)
from docrag.generate.answerer import AnswerSchema
from docrag.generate.llm import LLMError, Message, UnusableReply
from docrag.ingest.pipeline import ingest_corpus
from docrag.schemas import (
    Answer,
    CitationReport,
    GoldRecord,
    QueryResult,
    RetrievedItem,
    Usage,
)
from tests.fakes import FakeOpenAI, completion
from tests.test_integration import GOLD, _cfg, corpus  # noqa: F401  (fixture re-export)
from tests.test_provider_fixes import _client

ARM = Path("configs/ablations/generator_alt.yaml")


def _gold(answer_type: str = "numeric", qid: str = "q1") -> GoldRecord:
    return GoldRecord(
        qid=qid,
        question="What was revenue?",
        answer="10" if answer_type != "unanswerable" else "",
        answer_type=answer_type,  # type: ignore[arg-type]
        category="table_lookup" if answer_type != "unanswerable" else "unanswerable",
        gold_doc_id="A_2024",
        gold_pages=[1],
        gold_elements=["A_2024:p1:text0"],
    )


class NoJudge:
    def judge(self, *a: Any, **k: Any) -> Any:
        raise AssertionError("a no-answer is never judged")


# ---------------------------------------------------------------------------------------
# the unusable reply
# ---------------------------------------------------------------------------------------


def test_an_unusable_reply_carries_what_it_was_billed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    large = load_config(DEFAULT_BASE_CONFIG).models.llm("generator_alt")
    fake = FakeOpenAI()
    monkeypatch.setattr(
        fake.chat.completions,
        "create",
        lambda **kw: (fake.requests.append(kw), completion('{"answer": "Revenue ro'))[1],
    )
    client = _client(large, fake, monkeypatch, tmp_path)
    with pytest.raises(UnusableReply) as exc:
        client.complete([Message.user("q")], schema=AnswerSchema, namespace="answer")
    e = exc.value
    assert isinstance(e, LLMError)  # callers that caught LLMError still do
    assert e.namespace == "answer"
    assert e.usage.output_tokens > 0 and e.usage.cost_usd > 0


@pytest.mark.parametrize("answer_type", ["numeric", "boolean", "string", "unanswerable"])
def test_a_no_answer_is_incorrect_and_never_judged(answer_type: str) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    res = QueryResult(
        qid="q1",
        question="What was revenue?",
        retrieved=[],
        answer=Answer(answer="", usage=Usage(cost_usd=0.01)),
        citation_report=CitationReport(),
        latency_ms=5.0,
        cost_usd=0.01,
        no_answer="stop_reason=length, 5120 output tokens",
    )
    s = score_question(_gold(answer_type), res, NoJudge(), cfg)  # type: ignore[arg-type]
    assert s.correct is False and s.no_answer is True
    assert s.no_answer_reason == "stop_reason=length, 5120 output tokens"
    assert s.judge_score is None and s.cost_usd == 0.01
    assert s.exact_match is (False if answer_type in ("numeric", "boolean") else None)


class _Transformer:
    def transform(self, q: str) -> tuple[list[str], Usage]:
        return [q], Usage()


class _Out:
    def __init__(self) -> None:
        self.items = [
            RetrievedItem(
                chunk_id="A_2024:c0",
                doc_id="A_2024",
                kind="text",
                score=1.0,
                rank=1,
                source="dense",
                element_ids=["A_2024:p1:text0"],
                pages=[1],
            )
        ]
        self.usage = Usage()
        self.queries = ["q"]


class _Retriever:
    transformer = _Transformer()

    def search(self, *a: Any) -> _Out:
        return _Out()


class _Answerer:
    def __init__(self, namespace: str) -> None:
        self.namespace = namespace

    def answer(self, *a: Any) -> Any:
        raise UnusableReply(
            "cut off",
            namespace=self.namespace,
            stop_reason="length",
            usage=Usage(input_tokens=3000, output_tokens=5120, cost_usd=0.0129),
        )


def test_answer_one_turns_an_unusable_answer_into_a_no_answer() -> None:
    res = answer_one(_gold(), _Retriever(), _Answerer("answer"))  # type: ignore[arg-type]
    assert res.no_answer == "stop_reason=length, 5120 output tokens"
    assert res.answer.answer == "" and not res.answer.is_refusal
    assert res.cost_usd == pytest.approx(0.0129)  # billed, so counted
    assert res.retrieved  # retrieval happened and is still scored


def test_other_stages_still_fail_on_an_unusable_reply() -> None:
    with pytest.raises(UnusableReply):
        answer_one(_gold(), _Retriever(), _Answerer("judge"))  # type: ignore[arg-type]


# ---------------------------------------------------------------------------------------
# results database
# ---------------------------------------------------------------------------------------


def test_rows_from_before_d60_read_as_answered(tmp_path: Path) -> None:
    db = tmp_path / "runs.duckdb"
    con = duckdb.connect(str(db))
    con.execute(results_db.SCHEMA)  # the tables as they were, without the D60 columns
    con.execute("INSERT INTO question_results (run_hash, qid, correct) VALUES ('h', 'q1', TRUE)")
    con.close()
    rows = results_db.fetch_question_rows(db)
    assert rows["h"][0]["no_answer"] is False


@pytest.mark.integration
def test_a_run_with_a_no_answer_is_saved_and_counts_it(
    corpus: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docrag.generate.answerer import Answerer

    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    original = Answerer.answer
    first = GOLD[0].question

    def answer(self: Answerer, question: str, items: Any) -> Any:
        if question == first:
            raise UnusableReply(
                "cut off", namespace="answer", stop_reason="length", usage=Usage(cost_usd=0.002)
            )
        return original(self, question, items)

    monkeypatch.setattr(Answerer, "answer", answer)
    summary = run_eval(cfg, stub=True)
    assert summary.n_questions == len(GOLD)
    assert summary.metrics["no_answers"] == 1.0
    rows = results_db.fetch_question_results(run_key(cfg, stub=True))
    flagged = [r for r in rows if r["no_answer"]]
    assert len(flagged) == 1 and flagged[0]["correct"] is False
    assert flagged[0]["no_answer_reason"].startswith("stop_reason=length")


# ---------------------------------------------------------------------------------------
# the sweep goes on past a failed run
# ---------------------------------------------------------------------------------------


@pytest.mark.integration
def test_the_sweep_goes_on_past_a_failed_run(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import docrag.eval.runner as runner

    manifest, gold = corpus
    data = load_yaml(DEFAULT_BASE_CONFIG)
    data["corpus"]["manifest"] = manifest.as_posix()
    data["eval"]["goldset"] = gold.as_posix()
    data["ingest"].update(parser="pymupdf_text", dpi=72)
    data["chunking"].update(strategy="fixed", chunk_tokens=96, overlap_tokens=16)
    data["vision"]["image_max_side"] = 512
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    ingest_corpus(load_config(base, inline={"run.arm_kind": "base"}), stub=True)
    original = runner.run_eval

    def run_eval_failing(cfg: Any, **kw: Any) -> Any:
        if cfg.run.name == "reranker_off":
            raise LLMError("something unexpected")
        return original(cfg, **kw)

    monkeypatch.setattr(runner, "run_eval", run_eval_failing)
    arms = ["base", "reranker_off", "top_k_3"]
    with pytest.raises(SweepRunsFailed) as exc:
        run_ablations(base, only=arms, stub=True)
    assert [name for name, _ in exc.value.failed] == ["reranker_off"]
    assert exc.value.finished == 2
    assert sorted(r["run_name"] for r in results_db.fetch_runs()) == ["base", "top_k_3"]

    monkeypatch.setattr(runner, "run_eval", original)  # the rerun does only the failed run
    assert [s.run_name for s in run_ablations(base, only=arms, stub=True)] == ["reranker_off"]


def test_ablate_exits_with_5_and_names_the_failed_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import docrag.eval.runner as runner
    from docrag.cli import app

    def failing(*a: Any, **k: Any) -> None:
        raise SweepRunsFailed([("generator_alt", "LLMError: cut off")], finished=16)

    monkeypatch.setattr(runner, "run_ablations", failing)
    result = CliRunner().invoke(app, ["ablate"])
    assert result.exit_code == 5
    assert "FAILED RUNS" in result.output and "generator_alt" in result.output


# ---------------------------------------------------------------------------------------
# generator_alt's reserve and the gate
# ---------------------------------------------------------------------------------------


def test_generator_alt_gets_its_reserve_in_its_own_arm_file() -> None:
    base = load_config(DEFAULT_BASE_CONFIG, inline={"run.arm_kind": "base"})
    arm = load_config(DEFAULT_BASE_CONFIG, [ARM])
    assert arm.models.llm("generator_alt").reasoning_reserve_tokens == 4096
    assert arm.generation.max_output_tokens == base.generation.max_output_tokens == 1024
    # base.yaml keeps 2,048, so no other run's hash moves
    assert base.models.llm("generator_alt").reasoning_reserve_tokens == 2048
    assert "generator_alt" in yaml.safe_load(ARM.read_text(encoding="utf-8"))["models"]


def test_the_gate_does_not_cost_finished_runs_again() -> None:
    from docrag.eval.quota_plan import arm_cost_by_family
    from docrag.gate import finished_cost_by_family, finished_runs

    base_cfg = load_config(DEFAULT_BASE_CONFIG, inline={"run.arm_kind": "base"})
    assert finished_runs(DEFAULT_BASE_CONFIG) == []
    db = get_settings().data_dir / "kaggle" / "outputs" / "B" / "results" / "runs.duckdb"
    db.parent.mkdir(parents=True)
    con = results_db.connect(db)
    con.execute(
        "INSERT INTO runs (run_hash, run_name, stub) VALUES (?, 'base', FALSE)",
        [base_cfg.run_hash()],
    )
    con.execute("INSERT INTO runs (run_hash, run_name, stub) VALUES ('other', 'x', FALSE)")
    con.close()
    assert finished_runs(DEFAULT_BASE_CONFIG) == ["base"]
    cfg = load_config(DEFAULT_BASE_CONFIG)
    held = finished_cost_by_family(DEFAULT_BASE_CONFIG, cfg, ["base"])
    assert held == arm_cost_by_family(cfg, "base", base_cfg) and held["mistral"] > 0


def test_report_counts_no_answers(tmp_path: Path) -> None:
    from docrag.eval.report import build_report
    from docrag.schemas import QuestionScore, RunSummary

    db = tmp_path / "runs.duckdb"
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"run.arm_kind": "base"})
    scores = [
        QuestionScore(
            qid=f"q{i}",
            category="table_lookup",
            answer_type="numeric",
            difficulty="medium",
            predicted="",
            gold="1",
            correct=i > 0,
            no_answer=i == 0,
        )
        for i in range(3)
    ]
    results_db.upsert_run(
        RunSummary(
            run_hash=cfg.run_hash(),
            run_name="base",
            arm_factor="base",
            arm_kind="base",
            config=cfg.model_dump(mode="json"),
            n_questions=3,
            metrics={"accuracy": 2 / 3},
            per_category={},
            latency_p50_ms=1.0,
            latency_p95_ms=1.0,
            cost_usd=0.0,
            index_size_mb=0.0,
            ingest_seconds=0.0,
            started_at="",
            finished_at="",
        ),
        scores,
        path=db,
    )
    build_report(db_path=db, out_dir=tmp_path / "out", with_figures=False)
    overview = (tmp_path / "out" / "tables" / "runs_overview.md").read_text(encoding="utf-8")
    header, _, row = overview.splitlines()[2:5]
    assert "NoAns" in header
    assert row.split("|")[header.split("|").index(" NoAns ")].strip() == "1"
    runs = json.loads((tmp_path / "out" / "tables" / "runs.json").read_text(encoding="utf-8"))
    assert runs[0]["no_answers"] == 1

"""Evaluation runner: one config -> retrieval + generation over the goldset -> scored rows.

``run_eval`` is the unit of work; ``run_ablations`` validates the one-factor rule for every
arm, projects the spend, and runs base + baseline + arms sequentially, skipping runs whose
hash is already in ``results/runs.duckdb``. A run that fails is recorded as failed and the
sweep goes on with the next one; it raises :class:`SweepRunsFailed` at the end (D60).
"""

from __future__ import annotations

import json
import math
import subprocess
import threading
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rich.table import Table

from docrag.config import (
    REPO_ROOT,
    PipelineConfig,
    arm_factor,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.eval import results_db
from docrag.eval.isolation import (
    ChildRunFailed,
    cache_delta,
    cache_snapshot,
    needs_isolation,
    record_failure,
    record_run_meta,
    run_in_child,
    sweep_order,
)
from docrag.eval.judge import Judge
from docrag.eval.metrics import (
    boolean_match,
    mean,
    mrr,
    ndcg_at_k,
    numeric_match,
    percentile,
    recall_at_k,
    refusal_correct,
)
from docrag.generate.answerer import Answerer
from docrag.generate.citations import verify_citations
from docrag.generate.llm import UnusableReply
from docrag.index.page_file import peak_rss_mb
from docrag.index.store import build_index
from docrag.index.vision_index import build_vision_index
from docrag.ingest.pipeline import load_parsed_corpus
from docrag.retrieve.router import Retriever, build_retriever
from docrag.schemas import (
    CATEGORIES,
    Answer,
    GoldRecord,
    QueryResult,
    QuestionScore,
    RunSummary,
)
from docrag.utils.budget import TimeBudgetStop, check_deadline
from docrag.utils.cost import SpendCeilingExceeded, get_tracker
from docrag.utils.logging import get_console, get_logger, new_request_id
from docrag.utils.parallel import parallel_map
from docrag.utils.usage import QuotaStop

log = get_logger(__name__)
console = get_console()


class SweepRunsFailed(RuntimeError):
    """Raised at the end of a sweep in which some runs failed. The other runs went on and
    were saved; nothing was saved for a failed run, so the rerun tries it again (D60)."""

    def __init__(self, failed: list[tuple[str, str]], finished: int) -> None:
        self.failed = failed
        self.finished = finished
        lines = "; ".join(f"{name}: {why}" for name, why in failed)
        super().__init__(
            f"{len(failed)} run(s) of the sweep failed and were not saved ({lines}); "
            f"{finished} other run(s) finished and were saved this time"
        )


def run_key(cfg: PipelineConfig, stub: bool = False) -> str:
    """Primary key of a run in the results database.

    The run hash for real runs; ``<hash>-stub`` for runs with the offline stub models, so a stub
    run can never overwrite the real run of the same config or make a sweep skip it.
    """
    return f"{cfg.run_hash()}-stub" if stub else cfg.run_hash()


def load_goldset(path: str | Path) -> list[GoldRecord]:
    p = Path(path)
    p = p if p.is_absolute() else REPO_ROOT / p
    if not p.exists():
        raise FileNotFoundError(
            f"goldset not found: {p}. Generate candidates and run the review CLI first."
        )
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(GoldRecord.model_validate_json(line))
    return out


def git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                cwd=REPO_ROOT,
            ).stdout.strip()
            or None
        )
    except FileNotFoundError:
        return None


# ---------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------


def score_question(
    gold: GoldRecord, res: QueryResult, judge: Judge | None, cfg: PipelineConfig
) -> QuestionScore:
    ks = cfg.eval.k_values
    retrieved = res.retrieved
    s = QuestionScore(
        qid=gold.qid,
        category=gold.category,
        answer_type=gold.answer_type,
        difficulty=gold.difficulty,
        predicted=res.answer.answer,
        gold=gold.answer,
        latency_ms=res.latency_ms,
        cost_usd=res.cost_usd,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        retrieved_ids=[it.chunk_id for it in retrieved],
    )
    if gold.answer_type != "unanswerable":
        s.element_recall = {
            str(k): recall_at_k(retrieved, gold.gold_elements, k, "element", gold.gold_doc_id)
            for k in ks
        }
        s.page_recall = {
            str(k): recall_at_k(retrieved, gold.gold_pages, k, "page", gold.gold_doc_id) for k in ks
        }
        s.ndcg10 = ndcg_at_k(retrieved, gold.gold_elements, gold.gold_pages, 10, gold.gold_doc_id)
        s.mrr = mrr(retrieved, gold.gold_elements, gold.gold_pages, gold.gold_doc_id)
    s.refusal_correct = refusal_correct(res.answer.is_refusal, gold.answer_type)
    rep = res.citation_report
    s.citation_precision = rep.precision
    s.n_ungrounded = len(rep.ungrounded)
    s.n_cited = len(rep.cited)

    if res.no_answer is not None:
        # The answerer's reply was unusable (D60): a no-answer is incorrect, whatever the
        # question; nothing to match or judge, so no judge call is made.
        s.no_answer = True
        s.no_answer_reason = res.no_answer
        s.correct = False
        if gold.answer_type in ("numeric", "boolean"):
            s.exact_match = False
    elif gold.answer_type == "unanswerable":
        s.correct = res.answer.is_refusal
    elif res.answer.is_refusal:
        s.correct = False
    elif gold.answer_type == "numeric":
        em = numeric_match(
            res.answer.answer, gold.answer, gold.tolerance, cfg.eval.numeric_default_tolerance
        )
        s.exact_match = em
        s.correct = bool(em)
    elif gold.answer_type == "boolean":
        bm = boolean_match(res.answer.answer, gold.answer)
        s.exact_match = bm
        s.correct = bool(bm)
    else:
        if judge is not None:
            ok, why, judge_usage = judge.judge(
                gold.question, gold.answer, res.answer.answer, gold.tolerance
            )
            s.judge_score = 1.0 if ok else 0.0
            s.judge_rationale = why
            s.cost_usd += judge_usage.cost_usd
            s.judge_input_tokens = judge_usage.input_tokens
            s.judge_output_tokens = judge_usage.output_tokens
            s.correct = ok
        else:
            s.correct = None
    return s


def _agg(scores: Sequence[QuestionScore], ks: Sequence[int]) -> dict[str, float]:
    answerable = [s for s in scores if s.answer_type != "unanswerable"]
    unans = [s for s in scores if s.answer_type == "unanswerable"]
    numeric = [s for s in scores if s.answer_type == "numeric"]
    judged = [s for s in scores if s.judge_score is not None]
    m: dict[str, float] = {"n": float(len(scores))}
    m["accuracy"] = mean([None if s.correct is None else float(s.correct) for s in scores])
    m["accuracy_answerable"] = mean(
        [None if s.correct is None else float(s.correct) for s in answerable]
    )
    m["numeric_exact_match"] = mean(
        [None if s.exact_match is None else float(s.exact_match) for s in numeric]
    )
    m["judge_accuracy"] = mean([s.judge_score for s in judged])
    m["refusal_accuracy"] = mean([float(bool(s.refusal_correct)) for s in unans])
    m["false_refusal_rate"] = mean([float(not s.refusal_correct) for s in answerable])
    for k in ks:
        m[f"element_recall@{k}"] = mean([s.element_recall.get(str(k)) for s in answerable])
        m[f"page_recall@{k}"] = mean([s.page_recall.get(str(k)) for s in answerable])
    m["ndcg@10"] = mean([s.ndcg10 for s in answerable])
    m["mrr"] = mean([s.mrr for s in answerable])
    m["citation_precision"] = mean([s.citation_precision for s in scores])
    m["ungrounded_citation_rate"] = mean([float(s.n_ungrounded > 0) for s in scores])
    m["citations_per_answer"] = mean([float(s.n_cited) for s in scores])
    m["latency_p50_ms"] = percentile([s.latency_ms for s in scores], 0.5)
    m["latency_p95_ms"] = percentile([s.latency_ms for s in scores], 0.95)
    m["cost_per_query_usd"] = mean([s.cost_usd for s in scores])
    m["input_tokens_per_query"] = mean([float(s.input_tokens) for s in scores])
    m["output_tokens_per_query"] = mean([float(s.output_tokens) for s in scores])
    m["tokens_per_query"] = mean([float(s.input_tokens + s.output_tokens) for s in scores])
    m["judge_tokens_per_query"] = mean(
        [float(s.judge_input_tokens + s.judge_output_tokens) for s in scores]
    )
    m["no_answers"] = float(sum(s.no_answer for s in scores))  # D60
    return {
        k: (round(v, 4) if isinstance(v, float) and not math.isnan(v) else v) for k, v in m.items()
    }


def aggregate(
    scores: Sequence[QuestionScore], ks: Sequence[int]
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    overall = _agg(scores, ks)
    per_cat = {}
    for cat in CATEGORIES:
        sub = [s for s in scores if s.category == cat]
        if sub:
            per_cat[cat] = _agg(sub, ks)
    return overall, per_cat


# ---------------------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------------------


def ensure_indexes(
    cfg: PipelineConfig, stub: bool = False
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    parsed = load_parsed_corpus(cfg, stub=stub)
    meta = (
        build_index(cfg, parsed, stub=stub)
        if cfg.pipeline in ("A", "C")
        else {"index_bytes": 0, "build_seconds": 0.0}
    )
    vmeta = build_vision_index(cfg, parsed, stub=stub) if cfg.pipeline in ("B", "C") else None
    return meta, vmeta


def answer_one(
    gold: GoldRecord,
    retriever: Retriever,
    answerer: Answerer,
    local_lock: threading.Lock | None = None,
) -> QueryResult:
    """Retrieve and answer one question.

    ``local_lock`` (parallel runs): the local retrieval (GPU models, indexes) runs under it,
    one question at a time; the API calls before and after it run concurrently.
    """
    new_request_id()
    t0 = time.perf_counter()
    queries, t_usage = retriever.transformer.transform(gold.question)
    lock_wait = 0.0
    if local_lock is None:
        ro = retriever.search(gold.question, queries, t_usage)
    else:
        t1 = time.perf_counter()
        with local_lock:
            lock_wait = time.perf_counter() - t1
            ro = retriever.search(gold.question, queries, t_usage)
    no_answer: str | None = None
    try:
        answer, used = answerer.answer(gold.question, ro.items)
    except UnusableReply as e:
        if e.namespace != "answer":
            raise
        # Billed but unusable (cut off by the token cap, invalid JSON): the question counts
        # as a no-answer, scored incorrect, instead of failing the whole run (D60).
        no_answer = f"stop_reason={e.stop_reason}, {e.usage.output_tokens} output tokens"
        log.warning("%s: no answer (%s)", gold.qid, no_answer)
        answer = Answer(answer="", citations=[], is_refusal=False, raw="", usage=e.usage)
        used = []
    usage = ro.usage + answer.usage
    # End-to-end latency of the pipeline itself: time slept for rate limits, provider slots
    # and (parallel runs) the local-retrieval lock is excluded, and a call replayed from the
    # content cache counts with its original duration, so a resumed or parallel run reports
    # the same kind of latencies as an uninterrupted sequential one.
    latency = (
        (time.perf_counter() - t0 - lock_wait) * 1000.0 - usage.wait_ms + usage.replayed_latency_ms
    )
    rep = verify_citations(answer, used, gold.gold_elements)
    return QueryResult(
        qid=gold.qid,
        question=gold.question,
        retrieved=ro.items,
        answer=answer,
        citation_report=rep,
        latency_ms=latency,
        cost_usd=usage.cost_usd,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        transformed_queries=ro.queries,
        no_answer=no_answer,
    )


def run_eval(
    cfg: PipelineConfig,
    max_questions: int | None = None,
    stub: bool = False,
    goldset: Sequence[GoldRecord] | None = None,
    arm_factor: str | None = None,
    db_path: Path | None = None,
    workers: int | None = None,
) -> RunSummary:
    """Evaluate one config over the goldset; ``workers`` overrides ``eval.workers``."""
    cfg.assert_eval_families()
    gold = list(goldset) if goldset is not None else load_goldset(cfg.eval.goldset)
    if max_questions:
        gold = gold[:max_questions]
    if cfg.corpus.limit:
        doc_ids = {d.doc.doc_id for d in load_parsed_corpus(cfg, stub=stub)}
        gold = [g for g in gold if g.gold_doc_id in doc_ids]
    if cfg.pipeline in ("B", "C") and (cfg.vision.doc_ids or cfg.vision.max_docs):
        from docrag.index.vision_index import vision_subset

        vision_ids = {d.doc.doc_id for d in vision_subset(cfg, load_parsed_corpus(cfg, stub=stub))}
        gold = [g for g in gold if g.gold_doc_id in vision_ids]
        log.info(
            "pipeline %s restricted to vision subset: %d docs, %d questions",
            cfg.pipeline,
            len(vision_ids),
            len(gold),
        )
    started = datetime.now(UTC).isoformat()
    t0 = time.time()
    meta, vmeta = ensure_indexes(cfg, stub=stub)
    retriever = build_retriever(cfg, stub=stub)
    answerer = Answerer(cfg, retriever, stub=stub)
    judge = Judge(cfg, stub=stub)
    n_workers = workers if workers is not None else cfg.eval.workers
    log.info(
        "run %s (%s): %d questions, pipeline %s, %d worker(s)",
        cfg.run.name,
        cfg.run_hash(),
        len(gold),
        cfg.pipeline,
        n_workers,
    )
    local_lock = threading.Lock() if n_workers > 1 else None
    finished: list[QuestionScore] = []
    progress = threading.Lock()

    def one(g: GoldRecord) -> QuestionScore:
        # A stop here loses nothing that cost money: every finished call is in the content
        # cache and the rerun replays it.
        check_deadline(f"run {cfg.run.name}")
        res = answer_one(g, retriever, answerer, local_lock)
        s = score_question(g, res, judge, cfg)
        with progress:
            finished.append(s)
            n = len(finished)
            if n % 25 == 0 or n == len(gold):
                log.info(
                    "  %d/%d  acc so far=%.3f  spent=$%.3f",
                    n,
                    len(gold),
                    mean([None if x.correct is None else float(x.correct) for x in finished]),
                    get_tracker().total_usd,
                )
        return s

    try:
        # Scores come back in goldset order, whatever order the questions finished in.
        scores = parallel_map(one, gold, n_workers)
    except QuotaStop:
        # Nothing is written for a half-finished run; finished calls are in the content
        # cache, so the rerun replays them and continues where this one stopped.
        log.warning(
            "run %s stopped after %d/%d questions (quota); no row written to the results DB",
            cfg.run.name,
            len(finished),
            len(gold),
        )
        raise
    metrics, per_cat = aggregate(scores, cfg.eval.k_values)
    index_bytes = int(meta.get("index_bytes", 0)) + int((vmeta or {}).get("index_bytes", 0))
    ingest_s = float(meta.get("build_seconds", 0.0)) + float(
        (vmeta or {}).get("build_seconds", 0.0)
    )
    config = cfg.model_dump(mode="json")
    config["_index_signature"] = cfg.index_signature()
    config["_parse_signature"] = cfg.parse_signature()
    summary = RunSummary(
        run_hash=run_key(cfg, stub),
        run_name=cfg.run.name,
        arm_factor=arm_factor or ("base" if cfg.run.arm_kind == "base" else cfg.run.arm_kind),
        arm_kind=cfg.run.arm_kind,
        config=config,
        n_questions=len(scores),
        metrics=metrics,
        per_category=per_cat,
        latency_p50_ms=metrics.get("latency_p50_ms", float("nan")),
        latency_p95_ms=metrics.get("latency_p95_ms", float("nan")),
        cost_usd=round(sum(s.cost_usd for s in scores), 4),
        index_size_mb=round(index_bytes / 1024**2, 2),
        ingest_seconds=round(ingest_s, 1),
        started_at=started,
        finished_at=datetime.now(UTC).isoformat(),
        git_commit=git_commit(),
        env_profile=_env_profile(),
    )
    results_db.upsert_run(summary, scores, stub=stub, path=db_path)
    _dump_run_json(summary, scores)
    log.info(
        "run %s done in %.0fs: accuracy=%.3f cost=$%.3f",
        cfg.run.name,
        time.time() - t0,
        metrics.get("accuracy", float("nan")),
        summary.cost_usd,
    )
    return summary


def _env_profile() -> str:
    p = REPO_ROOT / "results" / "env.json"
    if p.exists():
        try:
            return str(json.loads(p.read_text(encoding="utf-8")).get("profile", ""))
        except json.JSONDecodeError:
            return ""
    return ""


def _dump_run_json(summary: RunSummary, scores: Sequence[QuestionScore]) -> None:
    out = get_settings().results_dir / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{summary.run_hash}_{summary.run_name}.json").write_text(
        json.dumps(
            {
                "summary": summary.model_dump(mode="json"),
                "questions": [s.model_dump(mode="json") for s in scores],
            },
            indent=1,
        ),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------------------
# Ablation sweep
# ---------------------------------------------------------------------------------------


def project_run_cost(cfg: PipelineConfig, n_questions: int) -> float:
    """Rough upper bound: answer + judge (+ transform) per question at configured prices."""
    ans = cfg.answerer_model
    judge = cfg.models.llm(cfg.eval.judge)
    ctx_tokens = cfg.generation.max_context_tokens + 400
    per_q = ans.input_price_per_m * ctx_tokens / 1e6 + ans.output_price_per_m * 200 / 1e6
    per_q += judge.input_price_per_m * 500 / 1e6 + judge.output_price_per_m * 60 / 1e6
    if cfg.retrieval.query_transform != "none":
        t = cfg.models.llm(cfg.retrieval.transform_model)
        per_q += t.input_price_per_m * 250 / 1e6 + t.output_price_per_m * 150 / 1e6
    if cfg.pipeline in ("B", "C") and ans.supports_images:
        per_q += ans.input_price_per_m * 1500 * cfg.generation.max_crops / 1e6
    return per_q * n_questions


def _sweep_one(
    base: Path,
    cfg: PipelineConfig,
    factor: str,
    arm_file: Path | None,
    inline: dict[str, Any],
    gold: Sequence[GoldRecord],
    *,
    max_questions: int | None,
    stub: bool,
    workers: int | None,
) -> RunSummary:
    """One run of the sweep: a page-index run in a child process of its own (D63), any other in
    this process. Either way its metadata records the process's peak memory and the run's cache
    hits and misses."""
    if needs_isolation(cfg, stub):
        child = run_in_child(
            base,
            arm_file,
            inline,
            factor=factor,
            max_questions=max_questions,
            stub=stub,
            workers=workers,
        )
        if child.status == "stop":
            stop = {"SpendCeilingExceeded": SpendCeilingExceeded, "QuotaStop": QuotaStop}
            raise stop.get(child.stop_kind or "", TimeBudgetStop)(child.message)
        if child.status != "ok" or child.summary is None:
            path = record_failure(cfg, child, run_key(cfg, stub))
            raise ChildRunFailed(f"{child.message} (recorded in {path})", child)
        summary = RunSummary.model_validate(child.summary)
        meta = child.meta()
    else:
        before = cache_snapshot()
        summary = run_eval(
            cfg,
            max_questions=max_questions,
            stub=stub,
            goldset=gold,
            arm_factor=factor,
            workers=workers,
        )
        # one process runs all of these: its peak so far, not this run's alone
        meta = {
            "process": "sweep",
            "sweep_peak_rss_mb_so_far": peak_rss_mb(),
            "cache": cache_delta(before),
        }
    record_run_meta(summary, meta)
    return summary


def run_ablations(
    base: Path,
    only: Sequence[str] | None = None,
    limit: int | None = None,
    max_questions: int | None = None,
    stub: bool = False,
    dry_run: bool = False,
    force: bool = False,
    workers: int | None = None,
) -> list[RunSummary]:
    inline: dict[str, Any] = {"corpus.limit": limit} if limit else {}
    base_cfg = load_config(base, inline={**inline, "run.arm_kind": "base"})
    arms: list[tuple[PipelineConfig, str]] = [(base_cfg, "base")]
    arm_files: dict[str, Path] = {}  # run name -> its arm file (for a child process, D63)
    for f in list_ablation_files():
        cfg = load_config(base, [f], inline)
        if only and cfg.run.name not in only and f.stem not in only:
            continue
        factor = arm_factor(base, base_cfg, cfg, inline)
        arms.append((cfg, factor))
        arm_files[cfg.run.name] = f
    if only and "base" not in only:
        arms = [a for a in arms if a[1] != "base"]
    for cfg, _ in arms:  # family rules for every arm, before anything is spent
        cfg.assert_eval_families()
    gold = load_goldset(base_cfg.eval.goldset)
    n_q = min(len(gold), max_questions) if max_questions else len(gold)
    t = Table(title="Ablation plan")
    for c in ("arm", "factor", "run_hash", "status", "projected $"):
        t.add_column(c)
    todo: list[tuple[PipelineConfig, str]] = []
    projected = 0.0
    for cfg, factor in arms:
        done = results_db.run_exists(run_key(cfg, stub)) and not force
        cost = 0.0 if (done or stub) else project_run_cost(cfg, n_q)
        projected += cost
        t.add_row(
            cfg.run.name, factor, cfg.run_hash(), "done" if done else "pending", f"{cost:.2f}"
        )
        if not done:
            todo.append((cfg, factor))
    console.print(t)
    tracker = get_tracker()
    console.print(
        f"projected spend ${projected:.2f}; spent so far ${tracker.total_usd:.2f}; ceiling ${tracker.ceiling_usd:.2f}"
    )
    if not stub:
        tracker.check_projection(projected, what="ablation sweep")
    if dry_run:
        return []
    out: list[RunSummary] = []
    failed: list[tuple[str, str]] = []
    # Page-index runs (pipelines B and C) first, each in a child process of its own, then the
    # text-only runs in this process (D63): an OS kill of a child is one failed run, not the
    # end of the sweep.
    for cfg, factor in sweep_order(todo):
        # between runs only: a finished run is saved, a cut-off one would be lost
        check_deadline(f"the ablation sweep (before {cfg.run.name})")
        try:
            out.append(
                _sweep_one(
                    base,
                    cfg,
                    factor,
                    arm_files.get(cfg.run.name),
                    inline,
                    gold,
                    max_questions=max_questions,
                    stub=stub,
                    workers=workers,
                )
            )
        except SpendCeilingExceeded:
            log.error("spend ceiling hit during %s; stopping sweep", cfg.run.name)
            raise
        except QuotaStop:
            log.warning(
                "sweep stopped during %s: %d of %d pending arms finished and saved this session; "
                "finished arms are skipped on the rerun",
                cfg.run.name,
                len(out),
                len(todo),
            )
            raise
        except TimeBudgetStop:
            raise
        except Exception as e:
            # One failed run must not cost the others (D60): nothing is saved for it, its
            # paid replies are in the content cache, and the rerun tries it again.
            why = f"{type(e).__name__}: {str(e)[:300]}"
            failed.append((cfg.run.name, why))
            log.exception("run %s FAILED (%s); the sweep goes on", cfg.run.name, why)
    if failed:
        raise SweepRunsFailed(failed, finished=len(out))
    return out

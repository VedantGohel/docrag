"""Session B's pre-flight (PROGRESS.md D63): the checks run 4 makes before its first API call.

``docrag preflight`` runs after the index step and before the sweep, with no API key in its
environment (the Kaggle runner strips them), and asserts that the spend ledger did not move:

- restored state: the runs in ``results/runs.duckdb`` (the runner already stopped the session
  unless they are exactly the session's ``resume_runs``; checked again here when it passes them
  in ``DOCRAG_RESUME_RUNS``) and the content cache's entries per namespace (no LLM reply of
  an earlier session is carried over: run 3's cache lived on its scratch disk);
- page-search parity on real data (3b): for each page embedder, a small embedded-Qdrant
  collection from the cached (un-normalized) page vectors of the goldset's two most-asked
  filings, the way pipeline B searched before D63, against the page file restricted to the
  same pages, for 20 real goldset questions: same top-10 page ids in the same order, scores
  within 1e-4. The page file's stored vectors of those pages must also equal the cached
  vectors, normalized, bit for bit;
- base retrieval parity (3c): base's retrieval for every goldset question, recomputed at this
  commit (no generation), must equal the retrieved ids saved in the official base run;
- memory smoke (3d): each page file opened in a fresh process, 5 queries, peak RSS printed
  (the page search's own share must stay within 8 GB).

Everything goes to ``results/parity/``; nothing touches ``results/runs`` or ``runs.duckdb``.
Any failed check exits with ``PREFLIGHT_FAIL_CODE``, which stops the session before the sweep.
"""

from __future__ import annotations

import functools
import gc
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from docrag.config import PipelineConfig, get_settings, list_ablation_files, load_config
from docrag.index.page_file import PageFile, normalize_rows32, peak_rss_mb
from docrag.schemas import Chunk, GoldRecord
from docrag.utils.logging import get_logger

log = get_logger(__name__)

PREFLIGHT_FAIL_CODE = 6  # the Kaggle runner reports it as "stopped: pre-flight check failed"
RESUME_RUNS_ENV = "DOCRAG_RESUME_RUNS"  # comma-separated run IDs (set by the Kaggle runner)
PAGE_ARMS = ("pipeline_B", "vision_colqwen")  # one per page embedder: ColSmol, ColQwen2.5
SWEEP_LLM_NAMESPACES = ("answer", "judge", "qt")  # replies the sweep itself would reuse
SCORE_TOL = 1e-4
TOP_K = 10
SEARCH_PEAK_LIMIT_MB = 8 * 1024  # the page search's own share of the RSS (D63 target)


def parity_dir() -> Path:
    return get_settings().results_dir / "parity"


def _write(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")


def say(text: str) -> None:
    print(text, flush=True)


def arm_config(base: Path, name: str) -> PipelineConfig:
    if name == "base":
        return load_config(base, inline={"run.arm_kind": "base"})
    for f in list_ablation_files():
        cfg = load_config(base, [f], {})
        if cfg.run.name == name or f.stem == name:
            return cfg
    raise KeyError(f"no arm file for run {name!r}")


# ---------------------------------------------------------------------------------------
# Restored state
# ---------------------------------------------------------------------------------------


def restored_runs(db: Path) -> list[str]:
    """The run IDs in a results database, read-only."""
    if not db.is_file():
        return []
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    try:
        return sorted(str(r[0]) for r in con.execute("SELECT run_hash FROM runs").fetchall())
    finally:
        con.close()


def cache_namespaces(keys: Iterable[str]) -> dict[str, int]:
    """Entries per namespace; a key is ``<namespace>:<digest>`` and namespaces contain colons."""
    counts: Counter[str] = Counter()
    for k in keys:
        counts[str(k).rsplit(":", 1)[0] if ":" in str(k) else "(none)"] += 1
    return dict(sorted(counts.items()))


def restored_state(base_cfg: PipelineConfig) -> dict[str, Any]:
    from docrag.utils.cache import get_cache

    runs = restored_runs(get_settings().results_dir / "runs.duckdb")
    expected = sorted(r for r in os.environ.get(RESUME_RUNS_ENV, "").split(",") if r)
    say(f"restored {len(runs)} runs: {', '.join(runs) or '-'}")
    # the content cache's own diskcache, iterated read-only (keys only)
    ns = cache_namespaces(get_cache()._cache.iterkeys())
    llm = {n: ns.get(n, 0) for n in SWEEP_LLM_NAMESPACES}
    say(f"restored cache entries: {sum(ns.values())} in all; by namespace: {ns}")
    say(f"restored LLM replies the sweep would reuse ({', '.join(llm)}): {sum(llm.values())}")
    problems = []
    if expected and runs != expected:
        problems.append(f"restored runs {runs} differ from the expected {expected}")
    if base_cfg.run_hash() not in runs:
        problems.append(f"the official base run {base_cfg.run_hash()} is not restored")
    return {
        "ok": not problems,
        "problems": problems,
        "runs": runs,
        "expected": expected or None,
        "cache_entries": ns,
        "cache_entries_total": sum(ns.values()),
        "sweep_llm_replies": llm,
    }


# ---------------------------------------------------------------------------------------
# 3b: page search vs embedded Qdrant on real page vectors
# ---------------------------------------------------------------------------------------


def pick_docs(gold: Sequence[GoldRecord], available: Iterable[str], n: int = 2) -> list[str]:
    """The ``n`` filings with the most goldset questions (ties by doc id)."""
    have = set(available)
    counts = Counter(g.gold_doc_id for g in gold if g.gold_doc_id in have)
    return [d for d, _ in sorted(counts.items(), key=lambda t: (-t[1], t[0]))[:n]]


def pick_questions(
    gold: Sequence[GoldRecord], docs: Sequence[str], n: int = 20
) -> list[GoldRecord]:
    """``n`` goldset questions by qid, those about ``docs`` first."""
    ordered = sorted(gold, key=lambda g: (g.gold_doc_id not in docs, g.qid))
    return ordered[:n]


def compare_page_search(
    items: Iterable[tuple[str, str, int, np.ndarray]],
    page_file: PageFile,
    positions: Sequence[int],
    chunk_ids: Sequence[str],
    queries: Sequence[np.ndarray],
    workdir: Path,
    k: int = TOP_K,
    tol: float = SCORE_TOL,
) -> dict[str, Any]:
    """Embedded Qdrant (the pre-D63 page search) over ``items`` (chunk id, doc id, page, raw
    vectors) against the page file restricted to ``positions``; ``chunk_ids[i]`` names page
    position ``i``. Qdrant scores every page of the subset and its ranking is put in the
    canonical order (score, then page position) before the top ``k`` are compared."""
    from qdrant_client import QdrantClient

    from docrag.index.store import MultiVectorStore

    pos_of = {chunk_ids[i]: i for i in positions}
    client = QdrantClient(path=str(workdir / "qdrant"))
    try:
        store = MultiVectorStore("parity", page_file.dim, client=client)
        store.recreate()
        store.upsert_pages(items)
        if store.count() != len(positions):
            raise RuntimeError(f"Qdrant holds {store.count()} pages, expected {len(positions)}")
        rows: list[dict[str, Any]] = []
        diffs: list[float] = []
        for qi, qv in enumerate(queries):
            hits = store.search(qv, k=len(positions))
            qd = sorted(((pos_of[c], s) for c, s in hits), key=lambda t: (-t[1], t[0]))[:k]
            ours = page_file.search(qv, k, pages=positions)
            ids_q = [chunk_ids[i] for i, _ in qd]
            ids_o = [chunk_ids[i] for i, _ in ours]
            diff = max((abs(a[1] - b[1]) for a, b in zip(qd, ours, strict=False)), default=0.0)
            diffs.append(diff)
            rows.append(
                {
                    "query": qi,
                    "same_ids": ids_q == ids_o,
                    "same_id_set": set(ids_q) == set(ids_o),
                    "max_score_diff": diff,
                    "qdrant_top": [[c, s] for c, (_, s) in zip(ids_q, qd, strict=True)],
                    "page_file_top": [[c, s] for c, (_, s) in zip(ids_o, ours, strict=True)],
                }
            )
    finally:
        client.close()
    worst = max(diffs, default=0.0)
    ok = all(r["same_ids"] for r in rows) and worst <= tol
    return {
        "ok": ok,
        "queries": len(rows),
        "same_top_k_ids": sum(r["same_ids"] for r in rows),
        "max_score_diff": worst,
        "tolerance": tol,
        "k": k,
        "rows": rows,
    }


def page_search_parity(
    base: Path,
    arm: str,
    gold: Sequence[GoldRecord],
    n_docs: int = 2,
    n_queries: int = 20,
) -> dict[str, Any]:
    from docrag.index.store import read_jsonl
    from docrag.index.vision_index import (
        embedder_namespace,
        get_vision_embedder,
        multivector_from_cache,
        page_key,
        vision_dir,
    )
    from docrag.ingest.render import page_image_path
    from docrag.utils.cache import get_cache

    cfg = arm_config(base, arm)
    out = vision_dir(cfg)
    pages = [Chunk.model_validate(c) for c in read_jsonl(out / "pages.jsonl")]
    pf = PageFile(out)
    docs = pick_docs(gold, {c.doc_id for c in pages}, n_docs)
    positions = [i for i, c in enumerate(pages) if c.doc_id in docs]
    questions = pick_questions(gold, docs, n_queries)
    embedder = get_vision_embedder(cfg)
    namespace = embedder_namespace(embedder)
    cache = get_cache()
    say(
        f"3b {arm} ({cfg.vision.embedder}): {len(positions)} pages of {', '.join(docs)}, "
        f"{len(questions)} questions"
    )
    raw: dict[int, np.ndarray] = {}
    for i in positions:
        c = pages[i]
        path = page_image_path(c.doc_id, c.pages[0], cfg.ingest.dpi)
        hit = cache.get(namespace, page_key(embedder.model_id, path.read_bytes()), count=False)
        if hit is None:
            raise RuntimeError(f"{c.chunk_id}: no cached vectors in {namespace}")
        raw[i] = multivector_from_cache(hit)
    stored_differ = [
        pages[i].chunk_id
        for i in positions
        if not np.array_equal(pf.page_vectors(i), normalize_rows32(raw[i]))
    ]

    def items() -> Iterator[tuple[str, str, int, np.ndarray]]:
        for i in positions:
            yield pages[i].chunk_id, pages[i].doc_id, pages[i].pages[0], raw[i]

    queries = embedder.embed_queries([g.question for g in questions])
    with tempfile.TemporaryDirectory(dir=get_settings().data_dir) as tmp:
        res = compare_page_search(
            items(), pf, positions, [c.chunk_id for c in pages], queries, Path(tmp)
        )
    raw.clear()
    del embedder, queries
    _free_gpu()
    res |= {
        "arm": arm,
        "embedder": cfg.vision.embedder,
        "namespace": namespace,
        "docs": docs,
        "pages": len(positions),
        "qids": [g.qid for g in questions],
        "stored_vectors_differ": stored_differ,
    }
    res["ok"] = bool(res["ok"]) and not stored_differ
    say(
        f"3b {arm}: same top-{res['k']} ids {res['same_top_k_ids']}/{res['queries']}, max score "
        f"diff {res['max_score_diff']:.2e} (tolerance {SCORE_TOL:g}); stored vectors equal "
        f"the cache's: {len(positions) - len(stored_differ)}/{len(positions)} -> "
        f"{'OK' if res['ok'] else 'MISMATCH'}"
    )
    return res


def _free_gpu() -> None:
    gc.collect()
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------
# 3c: base retrieval recomputed vs the official base run
# ---------------------------------------------------------------------------------------


def compare_retrieval(saved: dict[str, list[str]], got: dict[str, list[str]]) -> dict[str, Any]:
    differ = sorted(q for q in saved.keys() & got.keys() if saved[q] != got[q])
    missing = sorted(saved.keys() - got.keys())
    extra = sorted(got.keys() - saved.keys())
    return {
        "ok": not differ and not missing and not extra and bool(saved),
        "questions": len(saved),
        "identical": len(saved.keys() & got.keys()) - len(differ),
        "differ": differ,
        "missing": missing,
        "extra": extra,
    }


def base_retrieval_parity(base: Path, gold: Sequence[GoldRecord]) -> dict[str, Any]:
    from docrag.retrieve.router import build_retriever

    cfg = arm_config(base, "base")
    run_file = get_settings().results_dir / "runs" / f"{cfg.run_hash()}_{cfg.run.name}.json"
    if not run_file.is_file():
        raise FileNotFoundError(f"{run_file}: the official base run is not restored")
    rec = json.loads(run_file.read_text(encoding="utf-8"))
    saved = {q["qid"]: list(q["retrieved_ids"]) for q in rec["questions"]}
    retriever = build_retriever(cfg)
    got: dict[str, list[str]] = {}
    t0 = time.time()
    for g in gold:
        queries, t_usage = retriever.transformer.transform(g.question)
        ro = retriever.search(g.question, queries, t_usage)
        got[g.qid] = [it.chunk_id for it in ro.items]
    res = compare_retrieval(saved, got)
    res |= {
        "run_hash": cfg.run_hash(),
        "saved_from": run_file.name,
        "seconds": round(time.time() - t0, 1),
        "retrieved": got,
    }
    say(
        f"3c base retrieval at this commit vs the official base run: identical "
        f"{res['identical']}/{res['questions']} (differ {len(res['differ'])}, missing "
        f"{len(res['missing'])}, extra {len(res['extra'])}) -> {'OK' if res['ok'] else 'MISMATCH'}"
    )
    del retriever
    _free_gpu()
    return res


# ---------------------------------------------------------------------------------------
# 3d: memory smoke, each page file in a fresh process
# ---------------------------------------------------------------------------------------


def _status_mb(field: str) -> float | None:
    """A memory line of /proc/self/status (Linux) in MB."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(field + ":"):
                return round(int(line.split()[1]) / 1024, 1)
    except (OSError, ValueError):
        return None
    return None


def _reset_peak() -> bool:
    """Reset this process's peak RSS (VmHWM) to its current RSS (Linux)."""
    try:
        Path("/proc/self/clear_refs").write_text("5", encoding="utf-8")
    except OSError:
        return False
    return True


def smoke_child(base: Path, arm: str, out: Path, n_queries: int = 5, stub: bool = False) -> int:
    from docrag.eval.runner import load_goldset
    from docrag.index.vision_index import get_vision_embedder, vision_dir

    cfg = arm_config(base, arm)
    questions = [g.question for g in load_goldset(cfg.eval.goldset)[:n_queries]]
    embedder = get_vision_embedder(cfg, stub=stub)
    qvs = embedder.embed_queries(questions)
    rss_before = _status_mb("VmRSS")
    reset = _reset_peak()
    pf = PageFile(vision_dir(cfg, stub))
    secs = []
    for qv in qvs:
        t = time.perf_counter()
        pf.search(qv, TOP_K)
        secs.append(round(time.perf_counter() - t, 3))
    search_peak = _status_mb("VmHWM") if reset else None
    rec = {
        "arm": arm,
        "embedder": cfg.vision.embedder,
        "pages": pf.n_pages,
        "patches": pf.n_patches,
        "file_mb": round(pf.path.stat().st_size / 2**20, 1),
        "queries": len(qvs),
        "seconds_per_query": secs,
        "rss_before_search_mb": rss_before,
        "search_peak_mb": search_peak,
        "search_added_mb": (
            round(search_peak - rss_before, 1)
            if search_peak is not None and rss_before is not None
            else None
        ),
        "process_peak_mb": peak_rss_mb(),
    }
    _write(out, rec)
    return 0


def smoke_command(base: Path, arm: str, out: Path, stub: bool) -> list[str]:
    """The child's command (a seam for tests)."""
    cmd = [sys.executable, "-m", "docrag.eval.preflight", "smoke", str(base), arm, str(out)]
    return [*cmd, "--stub"] if stub else cmd


def memory_smoke(base: Path, arms: Sequence[str] = PAGE_ARMS, stub: bool = False) -> dict[str, Any]:
    from docrag.eval.isolation import wait_child

    out_dir = parity_dir()
    per_arm: dict[str, Any] = {}
    ok = True
    for arm in arms:
        out = out_dir / f"memory_smoke_{arm}.json"
        out.unlink(missing_ok=True)
        proc = subprocess.Popen(smoke_command(base, arm, out, stub))
        code, child_peak = wait_child(proc)
        if code != 0 or not out.is_file():
            ok = False
            per_arm[arm] = {"ok": False, "exit_code": code, "child_peak_rss_mb": child_peak}
            say(f"3d {arm}: the smoke process ended with {code} (peak RSS {child_peak} MB)")
            continue
        rec = json.loads(out.read_text(encoding="utf-8"))
        added = rec.get("search_added_mb")
        rec["ok"] = added is None or added <= SEARCH_PEAK_LIMIT_MB
        rec["child_peak_rss_mb"] = child_peak
        ok = ok and rec["ok"]
        per_arm[arm] = rec
        say(
            f"3d {arm} ({rec['embedder']}, {rec['pages']} pages, {rec['file_mb']} MB file): "
            f"peak RSS {child_peak} MB for the whole process; page search {added} MB on top of "
            f"{rec['rss_before_search_mb']} MB; {rec['seconds_per_query']} s per query"
        )
    return {"ok": ok, "limit_mb": SEARCH_PEAK_LIMIT_MB, "arms": per_arm}


# ---------------------------------------------------------------------------------------
# All checks
# ---------------------------------------------------------------------------------------


def run_preflight(
    base: Path, n_docs: int = 2, n_queries: int = 20, arms: Sequence[str] = PAGE_ARMS
) -> dict[str, Any]:
    """Every check, each recorded even when an earlier one failed; ``ok`` only if all pass
    and nothing was spent."""
    from docrag.eval.runner import load_goldset
    from docrag.utils.cost import get_tracker

    out_dir = parity_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = arm_config(base, "base")
    gold = load_goldset(base_cfg.eval.goldset)
    spent_before = get_tracker().total_usd
    checks: dict[str, dict[str, Any]] = {}

    def attempt(name: str, fn: Callable[[], dict[str, Any]]) -> None:
        t0 = time.time()
        try:
            rec = fn()
        except Exception as e:
            traceback.print_exc()
            rec = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            say(f"{name}: FAILED ({rec['error']})")
        rec["seconds"] = rec.get("seconds", round(time.time() - t0, 1))
        checks[name] = rec
        _write(out_dir / f"{name}.json", rec)

    attempt("restored_state", lambda: restored_state(base_cfg))
    for arm in arms:
        attempt(
            f"page_search_parity_{arm}",
            functools.partial(page_search_parity, base, arm, gold, n_docs, n_queries),
        )
    attempt("base_retrieval_parity", lambda: base_retrieval_parity(base, gold))
    attempt("memory_smoke", lambda: memory_smoke(base, arms))
    spent_after = get_tracker().total_usd
    ok = all(bool(c.get("ok")) for c in checks.values()) and spent_after == spent_before
    passed = {k: bool(v.get("ok")) for k, v in checks.items()}
    summary: dict[str, Any] = {
        "ok": ok,
        "checks": passed,
        "spent_before_usd": spent_before,
        "spent_after_usd": spent_after,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _write(out_dir / "preflight.json", summary)
    say(
        "pre-flight: "
        + ", ".join(f"{k} {'ok' if v else 'FAILED'}" for k, v in passed.items())
        + f"; spend ${spent_before:.4f} -> ${spent_after:.4f}"
    )
    return summary


if __name__ == "__main__":
    # python -m docrag.eval.preflight smoke <base.yaml> <arm> <out.json> [--stub]
    if len(sys.argv) >= 5 and sys.argv[1] == "smoke":
        raise SystemExit(
            smoke_child(
                Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), stub="--stub" in sys.argv
            )
        )
    raise SystemExit("usage: python -m docrag.eval.preflight smoke <base.yaml> <arm> <out.json>")

"""Runs that open a page index (pipelines B and C) run in a child process of their own (D63).

Session B's third sweep was killed by the OS (exit -9) when pipeline_B opened its page index,
and the kill took the whole sweep with it: the runs after it never started and nothing recorded
why. A page-index run therefore runs as ``python -m docrag.eval.isolation <payload>``:

* the child evaluates the one run (``run_eval``: same config, goldset, workers and ledger as in
  the sweep process, so the same run ID and the same spend ceilings) and writes its outcome;
* the sweep waits for it with ``os.wait4``, which gives that child's own peak resident memory
  (``ru_maxrss``); ``RUSAGE_CHILDREN`` (the largest of all children so far) is kept as well;
* a child the OS kills, or one that fails, is a FAILED run: recorded under
  ``results/runs/failed/`` and in the sweep's failure list, and the sweep goes on (the report and
  the demo still run, D60). A spend-ceiling, quota/billing or time-budget stop in the child
  stops the sweep exactly as it would in-process.

The spend ledger and the content cache are process-safe SQLite stores, so the child's spend
counts against the same ceilings and its paid replies stay cached for the runs after it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docrag.config import PipelineConfig, get_settings, load_config
from docrag.utils.cache import get_cache
from docrag.utils.logging import get_logger

log = get_logger(__name__)

PAGE_INDEX_PIPELINES = ("B", "C")
# "1": isolate page-index runs in stub mode too (tests); "0": never isolate
ISOLATE_ENV = "DOCRAG_ISOLATE_PAGE_RUNS"
STOP_KINDS = ("SpendCeilingExceeded", "QuotaStop", "TimeBudgetStop")


def needs_isolation(cfg: PipelineConfig, stub: bool = False) -> bool:
    flag = os.environ.get(ISOLATE_ENV, "")
    if flag == "0" or cfg.pipeline not in PAGE_INDEX_PIPELINES:
        return False
    return not stub or flag == "1"


def sweep_order(todo: list[tuple[PipelineConfig, str]]) -> list[tuple[PipelineConfig, str]]:
    """Page-index runs first, then the text-only runs, each group in its planned order."""
    return sorted(todo, key=lambda a: 0 if a[0].pipeline in PAGE_INDEX_PIPELINES else 1)


class ChildRunFailed(RuntimeError):
    """A page-index run's child process failed or was killed; the sweep goes on."""

    def __init__(self, message: str, outcome: ChildOutcome) -> None:
        super().__init__(message)
        self.outcome = outcome


@dataclass
class ChildOutcome:
    status: str  # ok | failed | stop
    exit_code: int | None = None
    signal: int | None = None
    message: str = ""
    stop_kind: str | None = None
    peak_rss_mb: float | None = None  # this child's own ru_maxrss (os.wait4)
    children_max_rss_mb: float | None = None  # RUSAGE_CHILDREN after it: largest child so far
    seconds: float = 0.0
    summary: dict[str, Any] | None = None
    cache: dict[str, Any] = field(default_factory=dict)

    def meta(self) -> dict[str, Any]:
        """What the run's metadata records about the process that ran it."""
        return {
            "process": "child",
            "exit_code": self.exit_code,
            "signal": self.signal,
            "peak_rss_mb": self.peak_rss_mb,
            "children_max_rss_mb": self.children_max_rss_mb,
            "seconds": round(self.seconds, 1),
            "cache": self.cache,
        }


# ---------------------------------------------------------------------------------------
# Cache statistics of one run
# ---------------------------------------------------------------------------------------


def cache_snapshot() -> dict[str, dict[str, int]]:
    stats = get_cache().stats
    return {ns: dict(v) for ns, v in stats.by_namespace.items()}


def cache_delta(before: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Hits and misses since ``before``, per namespace and in total."""
    now = cache_snapshot()
    by_ns: dict[str, dict[str, int]] = {}
    for ns, v in now.items():
        b = before.get(ns, {})
        d = {k: int(v.get(k, 0)) - int(b.get(k, 0)) for k in ("hits", "misses")}
        if d["hits"] or d["misses"]:
            by_ns[ns] = d
    return {
        "hits": sum(d["hits"] for d in by_ns.values()),
        "misses": sum(d["misses"] for d in by_ns.values()),
        "by_namespace": by_ns,
    }


# ---------------------------------------------------------------------------------------
# Parent side
# ---------------------------------------------------------------------------------------


def child_command(payload: Path) -> list[str]:
    """The child's command line (a seam for tests)."""
    return [sys.executable, "-m", "docrag.eval.isolation", str(payload)]


def _mb(ru_maxrss: int) -> float:
    return round(ru_maxrss / (2**20 if sys.platform == "darwin" else 1024), 1)


def _children_max_rss_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    return _mb(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def wait_child(proc: subprocess.Popen[bytes]) -> tuple[int, float | None]:
    """The child's exit code (negative: killed by that signal) and its own peak RSS in MB."""
    if hasattr(os, "wait4"):
        _, status, ru = os.wait4(proc.pid, 0)
        code = os.waitstatus_to_exitcode(status)
        proc.returncode = code
        return code, _mb(ru.ru_maxrss)
    return proc.wait(), None


def run_in_child(
    base: Path,
    arm_file: Path | None,
    inline: dict[str, Any],
    *,
    factor: str,
    max_questions: int | None,
    stub: bool,
    workers: int | None,
) -> ChildOutcome:
    """Evaluate one run in a child process and return what happened to it."""
    from docrag.index.store import reset_qdrant

    reset_qdrant()  # the child opens the embedded Qdrant folders it needs itself
    with tempfile.TemporaryDirectory(prefix="docrag-child-") as tmp:
        payload = Path(tmp) / "payload.json"
        result = Path(tmp) / "result.json"
        payload.write_text(
            json.dumps(
                {
                    "base": str(base),
                    "arm_file": str(arm_file) if arm_file is not None else None,
                    "inline": inline,
                    "factor": factor,
                    "max_questions": max_questions,
                    "stub": stub,
                    "workers": workers,
                    "result": str(result),
                }
            ),
            encoding="utf-8",
        )
        t0 = time.time()
        proc = subprocess.Popen(child_command(payload))
        try:
            code, peak = wait_child(proc)
        except BaseException:  # the sweep itself is being stopped: take the child with it
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
            raise
        seconds = time.time() - t0
        res = json.loads(result.read_text(encoding="utf-8")) if result.exists() else None
    out = ChildOutcome(
        status="failed",
        exit_code=code,
        signal=-code if code < 0 else None,
        peak_rss_mb=peak,
        children_max_rss_mb=_children_max_rss_mb(),
        seconds=seconds,
    )
    if res is not None:
        out.status = res["status"]
        out.message = res.get("message", "")
        out.stop_kind = res.get("stop_kind")
        out.summary = res.get("summary")
        out.cache = res.get("cache") or {}
    if code < 0:
        out.status = "failed"
        out.message = (
            f"the child process was killed by signal {-code}"
            + (" (SIGKILL: the OS out-of-memory killer, as in run 3)" if code == -9 else "")
            + (f"; peak RSS {peak} MB" if peak is not None else "")
        )
    elif code != 0 and res is None:
        out.message = f"the child process exited with code {code} without a result"
    elif out.status == "ok" and code != 0:
        out.status = "failed"
        out.message = f"the child process exited with code {code} after finishing"
    return out


def record_failure(cfg: PipelineConfig, outcome: ChildOutcome, run_hash: str) -> Path:
    """The failed run's record: results/runs/failed/<run hash>_<name>.json."""
    out = get_settings().results_dir / "runs" / "failed"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{run_hash}_{cfg.run.name}.json"
    rec = {
        "run_hash": run_hash,
        "run_name": cfg.run.name,
        "status": "FAILED",
        "reason": outcome.message,
        "failed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **outcome.meta(),
    }
    path.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return path


def record_run_meta(summary: Any, meta: dict[str, Any]) -> None:
    """Save the run's metadata (process, peak memory, cache hits and misses): in the results
    database (``runs.run_meta_json``) and in the run's JSON file (``summary.run_meta``)."""
    from docrag.eval import results_db

    results_db.set_run_meta(summary.run_hash, meta)
    path = get_settings().results_dir / "runs" / f"{summary.run_hash}_{summary.run_name}.json"
    if path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
        doc.setdefault("summary", {})["run_meta"] = meta
        path.write_text(json.dumps(doc, indent=1), encoding="utf-8")


# ---------------------------------------------------------------------------------------
# Child side
# ---------------------------------------------------------------------------------------


def _write(path: Path, rec: dict[str, Any]) -> None:
    path.write_text(json.dumps(rec, default=str), encoding="utf-8")


def child_main(payload_path: str) -> int:
    from docrag.eval.runner import load_goldset, run_eval
    from docrag.index.page_file import peak_rss_mb
    from docrag.utils.budget import TimeBudgetStop
    from docrag.utils.cost import SpendCeilingExceeded
    from docrag.utils.usage import QuotaStop

    p = json.loads(Path(payload_path).read_text(encoding="utf-8"))
    result = Path(p["result"])
    base, inline = Path(p["base"]), dict(p["inline"])
    cfg = (
        load_config(base, [Path(p["arm_file"])], inline)
        if p["arm_file"]
        else load_config(base, inline={**inline, "run.arm_kind": "base"})
    )
    before = cache_snapshot()
    try:
        summary = run_eval(
            cfg,
            max_questions=p["max_questions"],
            stub=p["stub"],
            goldset=load_goldset(cfg.eval.goldset),
            arm_factor=p["factor"],
            workers=p["workers"],
        )
    except (SpendCeilingExceeded, QuotaStop, TimeBudgetStop) as e:
        kind = next(k for k in STOP_KINDS if any(c.__name__ == k for c in type(e).__mro__))
        _write(
            result,
            {"status": "stop", "stop_kind": kind, "message": str(e), "cache": cache_delta(before)},
        )
        return 2
    except Exception as e:
        traceback.print_exc()
        _write(
            result,
            {
                "status": "failed",
                "message": f"{type(e).__name__}: {str(e)[:300]}",
                "cache": cache_delta(before),
            },
        )
        return 1
    _write(
        result,
        {
            "status": "ok",
            "summary": summary.model_dump(mode="json"),
            "cache": cache_delta(before),
            "self_peak_rss_mb": peak_rss_mb(),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(child_main(sys.argv[1]))

"""Runs inside a Kaggle session (``python -m docrag.remote.runner <session>``).

1. Environment: data, results and the content cache under /kaggle/working (the session's
   output), models in /tmp, a ledger origin unique to this run, the spend ceilings from the
   laptop (``session_env.json`` in the state dataset). API keys arrive in the environment from
   the bootstrap (Kaggle Secrets) and are never written anywhere.
2. Inputs: the raw PDFs go where the manifest at this commit expects them; earlier sessions'
   outputs (``sources``) are copied in, except their ledgers, which are merged from their
   ``ledgers.json`` together with the laptop's, so spend and usage stay global.
3. Steps: ``docrag <args>`` in order; the first failure stops (a spend-ceiling or quota stop is
   reported as "stopped", the work done so far is kept).
4. Output: ``summary.json`` / ``summary.md`` (steps, counts, spend in total and per family,
   this session's spend, disk use) and ``ledgers.json``.

A ``scratch`` session (Session B) keeps data, indexes and the content cache on the scratch disk
(``/tmp/docrag-work``) and only results/, the summary and the ledgers in the output. It also
places the eval set (goldset, chart labels) where the config expects it, and restores the
results of an earlier run from the optional resume dataset, so a rerun skips finished runs.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from docrag.remote.sessions import RemoteConfig, SessionConfig, load_remote_config

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
MODELS = Path("/tmp/docrag-models")
SCRATCH = Path("/tmp/docrag-work")  # data of a scratch session; not part of the output
# Exit codes of `docrag` (cli.main): 3 = quota or billing stop; 2 = spend ceiling, but click
# also exits 2 on a usage error, so 2 counts as a ceiling stop only with its "STOPPED:" line
QUOTA_STOP_CODE = 3
CEILING_STOP_CODE = 2
TIME_STOP_CODE = 4  # the session's time budget (DOCRAG_DEADLINE_TS) is used up
# `docrag ablate`: some runs failed, the others were saved (D60). Not a stop: the later steps
# (the report) still run, and the session is reported as not complete.
RUNS_FAILED_CODE = 5
# `docrag preflight` (D63): a check before the sweep's first API call failed; nothing was spent
PREFLIGHT_FAIL_CODE = 6
# Steps that must not spend: run without any API key in their environment (D63), so a call
# they should not make fails instead of being paid for
KEYLESS_COMMANDS = frozenset({"index", "preflight", "thumbs"})
# Where the page-index build reads the declared page sources (index/vision_index.py)
PAGE_SOURCES_ENV = "DOCRAG_PAGE_SOURCES"
RESUME_RUNS_ENV = "DOCRAG_RESUME_RUNS"  # eval/preflight.py checks the restored runs again
LEDGER_DIRS = {"spend", "usage"}  # under the cache dir; merged via ledgers.json, never copied
EVAL_FILES = ("goldset.jsonl", "chart_labels.json")  # the eval dataset; goldset is required
RESUME_FILES = ("runs.duckdb", "runs")  # under results/: what a rerun needs to skip done runs


def find_dir(root: Path, name: str, must_contain: str | None = None) -> Path | None:
    """A mounted dataset or notebook output: /kaggle/input/<name>, or deeper on newer mounts."""
    if not root.exists():
        return None
    candidates = [root / name, *sorted(root.glob(f"*/{name}")), *sorted(root.glob(f"*/*/{name}"))]
    for c in candidates:
        if c.is_dir() and (must_contain is None or (c / must_contain).exists()):
            return c
    return None


def session_environment(
    s: SessionConfig,
    session: str,
    work: Path,
    origin: str,
    state_dir: Path | None,
    started: float | None = None,
    data_root: Path | None = None,
) -> dict[str, str]:
    data = (data_root or work) / "data"
    env = {
        "DOCRAG_DATA_DIR": str(data),
        "DOCRAG_RESULTS_DIR": str(work / "results"),
        "DOCRAG_CACHE_DIR": str(data / "cache"),
        "DOCRAG_MODELS_DIR": str(MODELS),
        "DOCRAG_LEDGER_ORIGIN": origin,
        "DOCRAG_DEVICE": "cuda" if s.gpu else "cpu",
        "HF_HOME": str(MODELS / "hf-home"),
    }
    if s.time_budget_hours is not None:
        start = started if started is not None else time.time()
        env["DOCRAG_DEADLINE_TS"] = str(round(start + s.time_budget_hours * 3600))
    if state_dir is not None and (state_dir / "session_env.json").exists():
        laptop = json.loads((state_dir / "session_env.json").read_text(encoding="utf-8"))
        env.update({k: str(v) for k, v in laptop.items() if k.startswith("DOCRAG_")})
    return env


def place_raw(raw: Path, repo: Path) -> int:
    """Copy the dataset's PDFs to the paths the manifest at this commit names."""
    manifest = json.loads((repo / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    uploaded = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    pages = {d["doc_id"]: d["n_pages"] for d in manifest["documents"]}
    if pages != {d["doc_id"]: d["n_pages"] for d in uploaded["documents"]}:
        raise RuntimeError(
            "the docrag-raw dataset does not match data/raw/manifest.json at this commit: "
            "upload it again (docrag kaggle upload-raw)"
        )
    n = 0
    for d in manifest["documents"]:
        src = raw / f"{d['doc_id']}.pdf"
        if not src.exists():
            raise FileNotFoundError(f"{src.name} is missing from the docrag-raw dataset")
        dst = repo / d["pdf_path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        n += 1
    return n


def mount_source(src: Path, work: Path, data_root: Path | None = None) -> list[str]:
    """Copy an earlier session's data/ (to ``data_root``, default ``work``) and results/ in
    (not its ledgers)."""
    copied = []
    for part in ("data", "results"):
        if not (src / part).exists():
            continue

        def ignore(directory: str, names: list[str]) -> set[str]:
            return LEDGER_DIRS & set(names) if Path(directory).name == "cache" else set()

        dest = (data_root or work) if part == "data" else work
        shutil.copytree(src / part, dest / part, dirs_exist_ok=True, ignore=ignore)
        copied.append(part)
    return copied


def carried_sources(cfg: RemoteConfig, s: SessionConfig) -> dict[str, str]:
    """Sources whose data is already inside a later source's output (A inside A2, which copied
    A in and kept it): each is mounted, its ledgers merged, but its data is not copied twice."""
    return {
        earlier: later
        for later in s.sources
        if not cfg.sessions[later].scratch  # a scratch session's output holds results/ only
        for earlier in cfg.sessions[later].sources
        if earlier in s.sources and earlier != later
    }


def tree_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def ensure_space(needed: int, root: Path, margin: float = 1.2) -> None:
    """Fail before copying (not halfway) when the disk under ``root`` is too small."""
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if needed * margin > free:
        raise RuntimeError(
            f"not enough disk under {root}: need ~{needed * margin / 1e9:.1f} GB, "
            f"free {free / 1e9:.1f} GB"
        )


def disk_use(paths: dict[str, Path]) -> dict[str, dict[str, float]]:
    out = {}
    for name, path in paths.items():
        if path.exists():
            u = shutil.disk_usage(path)
            out[name] = {
                "path_gb": round(tree_bytes(path) / 1e9, 2),
                "free_gb": round(u.free / 1e9, 1),
                "total_gb": round(u.total / 1e9, 1),
            }
    return out


def place_eval(src: Path, repo: Path, data_dir: Path, goldset: str) -> dict[str, int]:
    """The eval dataset's files: the goldset where ``eval.goldset`` points (relative to the
    repo) and both files in the data directory's eval/ (chart labels are read there)."""
    if not (src / "goldset.jsonl").exists():
        raise FileNotFoundError(f"goldset.jsonl is missing from the eval dataset ({src})")
    placed = {}
    for name in EVAL_FILES:
        f = src / name
        if not f.exists():
            continue
        targets = [data_dir / "eval" / name]
        if name == "goldset.jsonl":
            targets.append(Path(goldset) if Path(goldset).is_absolute() else repo / goldset)
        for t in targets:
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, t)
        placed[name] = (
            sum(1 for line in f.read_text(encoding="utf-8").splitlines() if line.strip())
            if name.endswith(".jsonl")
            else len(json.loads(f.read_text(encoding="utf-8")))
        )
    return placed


def resume_results_dir(res: Path) -> Path | None:
    """The folder of the resume dataset that holds ``runs.duckdb``: ``results/`` as staged, or
    the dataset's top level. The upload sends ``results/`` as a zip archive, and Kaggle unpacked
    it into the top level (Session B run 3, 2026-12-15, PROGRESS.md D61), so both are read."""
    for d in (res / "results", res):
        if (d / "runs.duckdb").is_file():
            return d
    return None


def restore_results(src: Path, work: Path) -> list[str]:
    """An earlier run's runs.duckdb and per-run files from ``src`` (the folder
    :func:`resume_results_dir` found), so the sweep skips the runs that are already done."""
    restored = []
    for name in RESUME_FILES:
        f = src / name
        if f.is_dir():
            shutil.copytree(f, work / "results" / name, dirs_exist_ok=True)
        elif f.exists():
            (work / "results").mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, work / "results" / name)
        else:
            continue
        restored.append(name)
    return restored


def restored_run_ids(results_dir: Path) -> list[str]:
    """The run IDs in ``results_dir/runs.duckdb``, read-only (none if it is missing)."""
    db = results_dir / "runs.duckdb"
    if not db.is_file():
        return []
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    try:
        return sorted(str(r[0]) for r in con.execute("SELECT run_hash FROM runs").fetchall())
    finally:
        con.close()


def check_restored_runs(results_dir: Path, expected: list[str]) -> list[str]:
    """The restored runs must be exactly ``expected``, each with its per-run file (D63: run 4
    resumes from run 3's 11 runs): anything else would redo, or double-count, official runs."""
    got = restored_run_ids(results_dir)
    echo(f"restored {len(got)} runs: {', '.join(got) or '-'}")
    files = {p.name.split("_", 1)[0] for p in (results_dir / "runs").glob("*_*.json")}
    problems = []
    if got != sorted(expected):
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        problems.append(f"expected {len(expected)} runs; missing {missing}, unexpected {extra}")
    if no_file := sorted(set(got) - files):
        problems.append(f"no per-run file in runs/ for {no_file}")
    if problems:
        raise RuntimeError("the restored runs are not the expected ones: " + "; ".join(problems))
    return got


PAGE_REPORT = "results/tables/embed_pages_{embedder}.json"


def declare_page_sources(
    s: SessionConfig, sources: dict[str, Path], data_dir: Path
) -> tuple[Path, dict[str, Any]]:
    """Write ``page_sources.json``: for each page embedder, the session whose output holds its
    page vectors, with that session's own report of them (D63). Stops before any step unless
    every report is float32, without a CPU fallback, under a full-precision namespace; the
    page-index build then checks the cached vectors against it and computes none itself."""
    import hashlib

    out: dict[str, Any] = {}
    for emb, src in sorted(s.page_sources.items()):
        root = sources.get(src)
        if root is None:
            raise FileNotFoundError(f"page vectors of {emb}: session {src}'s output is not mounted")
        report = root / PAGE_REPORT.format(embedder=emb)
        if not report.is_file():
            raise FileNotFoundError(f"page vectors of {emb}: {report} is missing")
        raw = report.read_bytes()
        rep = json.loads(raw)
        problems = []
        if rep.get("embedder") != emb:
            problems.append(f"the report is for {rep.get('embedder')!r}")
        if rep.get("dtype") != "float32":
            problems.append(f"dtype {rep.get('dtype')!r}, not float32")
        if "@" in str(rep.get("namespace")):
            problems.append(f"half-precision namespace {rep.get('namespace')!r}")
        if (rep.get("cpu_float32_fallback") or {}).get("pages", 0):
            problems.append("pages recomputed on the CPU after a half-precision failure")
        if not int(rep.get("pages") or 0):
            problems.append("no pages")
        if problems:
            raise RuntimeError(f"page vectors of {emb} from session {src}: " + "; ".join(problems))
        summ_path = root / "summary.json"
        summ = json.loads(summ_path.read_text(encoding="utf-8")) if summ_path.exists() else {}
        out[emb] = {
            "session": src,
            "slug": summ.get("slug"),
            "origin": summ.get("origin"),
            "commit": summ.get("commit"),
            "started_at": summ.get("started_at"),
            "report_path": PAGE_REPORT.format(embedder=emb),
            "report_sha256": hashlib.sha256(raw).hexdigest(),
            "report": rep,
        }
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / "page_sources.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return path, out


class Echo:
    """The session's console (the notebook's stdout), never waited for.

    Lines go through a bounded queue to a daemon thread that writes them. When nothing reads
    the console any more, the thread blocks and lines are dropped (and counted) instead of
    blocking the runner: in Session E's first run (2026-12-10) the reader stopped after 14
    minutes, the 64 KiB pipe filled and the runner hung inside print() for 9.6 hours, past
    every deadline. The step logs in the output always get every line.
    """

    def __init__(self, stream: Any = None, maxsize: int = 10_000) -> None:
        self._queue: queue.Queue[str] = queue.Queue(maxsize)
        self._stream = stream
        self.dropped = 0
        threading.Thread(target=self._write, name="docrag-echo", daemon=True).start()

    def _write(self) -> None:
        while True:
            line = self._queue.get()
            try:
                stream = self._stream or sys.stdout
                stream.write(line)
                stream.flush()
            except Exception:  # a closed console must not end the session
                pass
            finally:
                self._queue.task_done()

    def __call__(self, text: str) -> None:
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            self.dropped += 1

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait up to ``timeout`` s for the queued lines to be written (True if they were)."""
        end = time.time() + timeout
        while self._queue.unfinished_tasks and time.time() < end:
            time.sleep(0.05)
        return not self._queue.unfinished_tasks


_echo: Echo | None = None


def echo(text: str = "", end: str = "\n") -> None:
    """``print`` for the runner: to the console without ever blocking (see :class:`Echo`)."""
    global _echo
    if _echo is None:
        _echo = Echo()
    _echo(text + end)


def _writable(root: Path) -> None:
    """Copies from /kaggle/input keep its file modes; the cache must be writable."""
    for p in [root, *root.rglob("*")]:
        p.chmod(p.stat().st_mode | 0o200)


def restore_cache(src: Path, data_dir: Path) -> dict[str, int]:
    """What a stopped Session E left (the e_resume dataset): its content cache replaces the
    copy from the sources (it started from that copy, so it holds all of it) and the filings
    it finished parsing are put back, so the rerun replays instead of paying again."""
    restored: dict[str, int] = {}
    content = src / "cache" / "content"
    if content.is_dir():
        dest = data_dir / "cache" / "content"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(content, dest)
        _writable(dest)
        restored["cache_files"] = sum(1 for p in dest.rglob("*") if p.is_file())
    parsed = src / "processed" / "parsed"
    if parsed.is_dir():
        shutil.copytree(parsed, data_dir / "processed" / "parsed", dirs_exist_ok=True)
        _writable(data_dir / "processed" / "parsed")
        restored["parsed_files"] = sum(1 for _ in parsed.glob("*/*.json"))
    return restored


def step_status(code: int, ceiling_line: bool) -> str:
    if code == 0:
        return "ok"
    if code == PREFLIGHT_FAIL_CODE:
        return "stopped: pre-flight check failed"
    if code == QUOTA_STOP_CODE:
        return "stopped: quota or billing"
    if code == TIME_STOP_CODE:
        return "stopped: time budget"
    if code == CEILING_STOP_CODE and ceiling_line:
        return "stopped: spend ceiling"
    if code == RUNS_FAILED_CODE:
        return "finished: some runs failed"
    return "failed"


STOP_GRACE_S = 120.0  # after the interrupt, before the step is terminated (then killed)


def step_command(args: list[str]) -> list[str]:
    """The command of one step (a seam for tests)."""
    return [sys.executable, "-m", "docrag", *args]


def step_env(args: list[str], env: dict[str, str]) -> dict[str, str]:
    """The environment of one step: without any API key for a step that must not spend."""
    if args and args[0] in KEYLESS_COMMANDS:
        return {k: v for k, v in env.items() if not k.endswith("_API_KEY")}
    return env


def _stop_at_deadline(proc: subprocess.Popen[str], stopped: threading.Event) -> None:
    """The time budget is used up: interrupt the step (KeyboardInterrupt in the child, so
    files being written are closed), then terminate and kill it if it does not exit. Paid
    API replies are cached as they arrive, so stopping a step mid-way loses no money."""
    if proc.poll() is not None:
        return
    stopped.set()
    echo("=== time budget used up: stopping the step")
    try:
        if os.name == "posix":
            proc.send_signal(signal.SIGINT)
        else:
            proc.terminate()
        proc.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
    except OSError:
        pass  # it exited in the meantime


def run_steps(s: SessionConfig, env: dict[str, str], logs: Path) -> list[dict[str, Any]]:
    """Run the session's steps in order; the first that does not succeed stops the session.

    With a time budget (``DOCRAG_DEADLINE_TS``) a step still running at the deadline is
    stopped and later steps are skipped, whether or not the step checks the budget itself,
    so the session always ends in time to save its output (Kaggle's hard limit would lose it).
    """
    logs.mkdir(parents=True, exist_ok=True)
    raw_deadline = env.get("DOCRAG_DEADLINE_TS")
    deadline = float(raw_deadline) if raw_deadline else None
    results: list[dict[str, Any]] = []
    for i, args in enumerate(s.steps, start=1):
        label = "docrag " + " ".join(args)
        if deadline is not None and time.time() >= deadline:
            results.append(
                {
                    "step": label,
                    "exit_code": TIME_STOP_CODE,
                    "status": "skipped: time budget",
                    "seconds": 0,
                }
            )
            echo(f"\n=== step {i}/{len(s.steps)}: {label}: skipped (time budget)")
            break
        echo(f"\n=== step {i}/{len(s.steps)}: {label}")
        t0 = time.time()
        stopped = threading.Event()
        with open(logs / f"step{i:02d}.log", "w", encoding="utf-8") as log:
            proc = subprocess.Popen(
                step_command(list(args)),
                # unbuffered: a stopped step keeps its last lines; MPLBACKEND: Kaggle's notebook
                # exports an inline backend the project environment lacks (D66)
                env={**step_env(list(args), env), "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"},
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            timer = None
            if deadline is not None:
                timer = threading.Timer(
                    max(0.0, deadline - time.time()), _stop_at_deadline, (proc, stopped)
                )
                timer.daemon = True
                timer.start()
            assert proc.stdout is not None
            ceiling = False
            for line in proc.stdout:
                log.write(line)
                log.flush()  # a session cut off at any moment keeps every line so far
                echo(line, end="")
                ceiling = ceiling or line.startswith("STOPPED:")
            code = proc.wait()
            if timer is not None:
                timer.cancel()
        if stopped.is_set():
            code = TIME_STOP_CODE
        status = step_status(code, ceiling)
        results.append(
            {"step": label, "exit_code": code, "status": status, "seconds": round(time.time() - t0)}
        )
        echo(f"=== {label}: {status} in {results[-1]['seconds']} s")
        if code not in (0, RUNS_FAILED_CODE):
            break
    return results


def _docs_in(directory: Path) -> int:
    """Per-filing JSON files in a layout or parse directory (not its ingest report)."""
    if not directory.exists():
        return 0
    return sum(1 for p in directory.glob("*.json") if p.name != "ingest_report.json")


def _corpus_stats(results_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    md = results_dir / "tables" / "corpus_stats.md"
    csv_path = results_dir / "tables" / "corpus_stats.csv"
    if md.exists():
        text = md.read_text(encoding="utf-8")
        sig = re.search(r"layout signature `([0-9a-f]+)`", text)
        rep = re.search(r"mojibake was undone in ([\d,]+) elements", text)
        out["layout_signature"] = sig.group(1) if sig else None
        out["mojibake_repaired_elements"] = int(rep.group(1).replace(",", "")) if rep else 0
    if csv_path.exists():
        import csv

        with open(csv_path, encoding="utf-8", newline="") as f:
            total = next((r for r in csv.DictReader(f) if r["scope"] == "total"), None)
        if total:
            out["totals"] = {
                k: int(total[k])
                for k in ("filings", "pages", "elements", "text", "heading", "table", "figure")
                if total.get(k, "").isdigit()
            }
    return out


def collect_summary(
    session: str,
    s: SessionConfig,
    steps: list[dict[str, Any]],
    origin: str,
    started: float,
    work: Path,
    repo: Path,
    data_root: Path | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from docrag.config import load_config
    from docrag.ingest.pipeline import layout_dir, parsed_dir
    from docrag.ledgers import export_ledgers

    cfg = load_config()
    state = export_ledgers(work / "ledgers.json")
    spend_here = sum(v / 1e6 for k, v in state["spend"].items() if k.startswith(f"spend|{origin}|"))
    commit = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    device = "cpu"
    gpus: list[str] = []
    if s.gpu:
        try:
            import torch

            if torch.cuda.is_available():
                gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            device = f"{len(gpus)} x {gpus[0]}" if gpus else "cpu (no GPU)"
        except Exception:
            device = "unknown"
    summary: dict[str, Any] = {
        "session": session,
        "slug": s.slug,
        "what": s.what,
        "commit": commit,
        "origin": origin,
        "device": device,
        "gpus": gpus,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(started)) + "Z",
        "seconds": round(time.time() - started),
        "complete": bool(steps)
        and all(r["status"] == "ok" for r in steps)
        and len(steps) == len(s.steps),
        "steps": steps,
        "counts": {
            "layout_files": _docs_in(layout_dir(cfg)),
            "parsed_real": _docs_in(parsed_dir(cfg)),
            "parsed_stub": _docs_in(parsed_dir(cfg, stub=True)),
            "page_images": len(list(((data_root or work) / "data" / "page_images").rglob("*.png"))),
        },
        "corpus": _corpus_stats(work / "results"),
        "spend": {
            "total_usd": state["spend_usd"],
            "by_family_usd": state["spend_by_family_usd"],
            "estimates": state.get("spend_estimates", []),
            "this_session_usd": round(spend_here, 6),
            "ceiling_usd": float(os.environ.get("DOCRAG_SPEND_CEILING_USD", "0") or 0),
            "family_ceilings_usd": json.loads(
                os.environ.get("DOCRAG_SPEND_CEILING_BY_FAMILY_USD", "{}") or "{}"
            ),
        },
        "layout_signature": cfg.layout_signature(),
        "disk": disk_use({"output": work, **({"scratch": data_root} if data_root else {})}),
        **(extra or {}),
    }
    return summary


def render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        f"# Session {summary['session']}: {'complete' if summary['complete'] else 'NOT complete'}",
        "",
        f"{summary['what']}. Commit `{summary['commit'][:12]}`, device {summary['device']}, "
        f"{summary['seconds'] / 3600:.2f} h.",
        "",
        "| step | status | time |",
        "|---|---|---|",
    ]
    for r in summary["steps"]:
        lines.append(f"| `{r['step']}` | {r['status']} | {r['seconds'] / 60:.1f} min |")
    c = summary["counts"]
    lines += [
        "",
        f"Layout parse ({summary['layout_signature']}): {c['layout_files']} filings; page images: "
        f"{c['page_images']}; enriched (real / stub): {c['parsed_real']} / {c['parsed_stub']}.",
    ]
    corpus = summary.get("corpus") or {}
    if corpus.get("totals"):
        t = corpus["totals"]
        lines.append(
            "Corpus: "
            + ", ".join(f"{k} {v:,}" for k, v in t.items())
            + f"; mojibake repaired in {corpus.get('mojibake_repaired_elements', 0):,} elements."
        )
    sp = summary["spend"]
    fams = ", ".join(f"{k} ${v:.4f}" for k, v in sorted(sp["by_family_usd"].items())) or "none"
    lines += [
        "",
        f"Spend: total ${sp['total_usd']:.4f} of ${sp['ceiling_usd']:.2f} (by family: {fams}; "
        f"family ceilings {sp['family_ceilings_usd'] or 'none'}); this session ${sp['this_session_usd']:.4f}.",
        "",
    ]
    if sp.get("estimates"):
        from docrag.utils.cost import estimate_text

        lines += [
            "The total includes amounts set by hand, not metered: "
            + "; ".join(estimate_text(e) for e in sp["estimates"])
            + ".",
            "",
        ]
    return "\n".join(lines)


def main(
    session: str,
    cfg: RemoteConfig | None = None,
    input_root: Path = INPUT,
    work: Path = WORK,
    repo: Path | None = None,
    scratch: Path = SCRATCH,
) -> dict[str, Any]:
    from docrag.config import REPO_ROOT

    started = time.time()
    cfg = cfg or load_remote_config()
    s = cfg.session(session)
    repo = repo or REPO_ROOT
    data_root = scratch if s.scratch else None
    origin = f"kaggle-{session}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime(started))}"
    state_dir = find_dir(input_root, cfg.datasets["state"].slug, "ledgers.json")
    env = {
        **os.environ,
        **session_environment(s, session, work, origin, state_dir, started, data_root),
    }
    os.environ.update(env)  # this process too (ledger merging below, summary at the end)
    from docrag.config import get_settings

    get_settings.cache_clear()
    if "raw" in s.datasets:
        raw = find_dir(input_root, cfg.datasets["raw"].slug, "manifest.json")
        if raw is None:
            raise FileNotFoundError("the docrag-raw dataset is not attached to this notebook")
        echo(f"raw filings placed: {place_raw(raw, repo)}")
    sources = {}
    carried = carried_sources(cfg, s)
    for src in s.sources:
        out = find_dir(input_root, cfg.sessions[src].slug, "summary.json")
        if out is None:
            raise FileNotFoundError(
                f"session {src}'s output ({cfg.sessions[src].slug}) is not mounted"
            )
        sources[src] = out
        if src in carried:
            echo(f"session {src}: mounted; its data comes with session {carried[src]}'s output")
            continue
        if data_root is not None:
            ensure_space(tree_bytes(out / "data"), data_root)
        echo(f"session {src}: copied {mount_source(out, work, data_root)}")
    extra: dict[str, Any] = {}
    if "eval" in s.datasets:
        ev = find_dir(input_root, cfg.datasets["eval"].slug, "goldset.jsonl")
        if ev is None:
            raise FileNotFoundError("the docrag-eval dataset is not attached to this notebook")
        from docrag.config import load_config

        goldset = load_config().eval.goldset
        extra["eval"] = place_eval(ev, repo, Path(env["DOCRAG_DATA_DIR"]), goldset)
        echo(f"eval set placed: {extra['eval']}")
    if s.resume_dataset is not None:
        res = find_dir(input_root, cfg.datasets[s.resume_dataset].slug)
        found = resume_results_dir(res) if res is not None else None
        if res is not None and found is not None:
            extra["resumed"] = restore_results(found, work)
            where = found.relative_to(res).as_posix() if found != res else "top level"
            echo(f"earlier results restored: {extra['resumed']} (from the dataset's {where})")
        if res is not None and ((res / "cache").is_dir() or (res / "processed").is_dir()):
            extra["resumed_cache"] = restore_cache(res, Path(env["DOCRAG_DATA_DIR"]))
            echo(f"earlier cache restored: {extra['resumed_cache']}")
        if s.resume_runs:
            if not extra.get("resumed"):
                raise RuntimeError(
                    f"session {session} must resume from {len(s.resume_runs)} runs, but "
                    f"{cfg.datasets[s.resume_dataset].slug} is not attached or holds no results "
                    f"(push with --resume)"
                )
            extra["resumed_runs"] = check_restored_runs(work / "results", s.resume_runs)
            env[RESUME_RUNS_ENV] = ",".join(sorted(s.resume_runs))
        if res is not None and not extra.get("resumed") and not extra.get("resumed_cache"):
            # attached on purpose (`push --resume`): restoring nothing would quietly redo,
            # and pay for, everything it holds, so stop before any step runs (D61)
            raise RuntimeError(
                f"the resume dataset {cfg.datasets[s.resume_dataset].slug} is attached but "
                "holds nothing to restore (no runs.duckdb in results/ or at its top level, no "
                "cache/ or processed/): check its files with `kaggle datasets files`"
            )
    if s.page_sources:
        path, declared = declare_page_sources(s, sources, Path(env["DOCRAG_DATA_DIR"]))
        env[PAGE_SOURCES_ENV] = str(path)
        os.environ[PAGE_SOURCES_ENV] = str(path)
        extra["page_sources"] = {
            emb: {k: rec[k] for k in ("session", "origin", "commit", "report_sha256")}
            | {"pages": rec["report"].get("pages"), "dtype": rec["report"].get("dtype")}
            for emb, rec in declared.items()
        }
        for emb, rec in extra["page_sources"].items():
            echo(f"page vectors of {emb}: session {rec['session']} ({rec['origin']}), {rec}")
    echo(f"disk: {disk_use({'output': work, 'scratch': data_root or work})}")
    from docrag.ledgers import import_ledgers

    if state_dir is not None:
        echo(f"laptop ledgers: {import_ledgers(state_dir / 'ledgers.json')}")
    for src, out in sources.items():
        if (out / "ledgers.json").exists():
            echo(f"session {src} ledgers: {import_ledgers(out / 'ledgers.json')}")
    steps = run_steps(s, env, work / "results" / "logs" / f"session-{session}")
    extra["console_lines_dropped"] = _echo.dropped if _echo is not None else 0
    summary = collect_summary(session, s, steps, origin, started, work, repo, data_root, extra)
    (work / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (work / "summary.md").write_text(render_summary_md(summary), encoding="utf-8")
    echo(render_summary_md(summary))
    if _echo is not None and not _echo.drain():
        # the console is not read: the summary and logs are in the output all the same
        (work / "console_dropped.txt").write_text(f"{_echo.dropped}\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main(sys.argv[1])

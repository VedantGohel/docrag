"""``docrag next``: the single next step from the current state to the final report.

Strictly read-only (like ``docrag status``): it reads the manifest, marker files, the parse and
index directories, the saved ``check-models`` verdicts, the corpus statistics report, the eval
files and the results database, and prints one step: the command, what it does, who does it,
the expected time and why it is next. It stops at human steps (review, labeling) until they
are done. The order follows the full 25-run plan; nothing is skipped or shrunk.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docrag.config import (
    REPO_ROOT,
    PipelineConfig,
    get_settings,
    load_config,
)
from docrag.index.index_plan import sweep_configs
from docrag.ingest.acquire import RERENDER_MARKER
from docrag.status import collect_status

YOU, LAPTOP, API = "you", "laptop (CPU)", "API"


@dataclass
class Step:
    title: str
    command: str
    what: str
    who: str
    expected: str
    why: str
    human: bool = False


def _dur(seconds: float) -> str:
    if seconds < 90:
        return "about 1 min"
    if seconds < 5400:
        return f"about {seconds / 60:.0f} min"
    return f"about {seconds / 3600:.1f} h"


def _manifest(cfg: PipelineConfig) -> list[dict[str, Any]]:
    path = Path(cfg.corpus.manifest)
    path = path if path.is_absolute() else REPO_ROOT / path
    try:
        docs = json.loads(path.read_text(encoding="utf-8"))["documents"]
    except (OSError, KeyError, json.JSONDecodeError):
        return []
    docs = sorted(docs, key=lambda d: d["doc_id"])
    return docs[: cfg.corpus.limit] if cfg.corpus.limit else docs


def _corpus_stats_repair(cfg: PipelineConfig) -> tuple[str | None, int | None]:
    """(layout signature, repaired elements) from corpus_stats.md: Session 0's fetched copy,
    else results/tables/corpus_stats.md."""
    fetched = get_settings().data_dir / "kaggle" / "outputs" / "0" / "results" / "tables"
    local = get_settings().results_dir / "tables"
    path = next(
        (d / "corpus_stats.md" for d in (fetched, local) if (d / "corpus_stats.md").exists()),
        local / "corpus_stats.md",
    )
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None, None
    sig = re.search(r"layout signature `([0-9a-f]+)`", text)
    rep = re.search(r"mojibake was undone in ([\d,]+) elements", text)
    return (sig.group(1) if sig else None), (int(rep.group(1).replace(",", "")) if rep else 0)


def _remote_session(name: str) -> dict[str, Any]:
    """What the laptop knows about a Kaggle session: uploads, pushes, the fetched summary."""
    root = get_settings().data_dir / "kaggle"

    def load(path: Path) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    pushes = [  # a --prepare push only creates the notebook early; it is not the session's push
        p
        for p in (load(root / "sessions" / f"{name}.pushes.json") or {}).get("pushes", [])
        if not p.get("prepared")
    ]
    summary = load(root / "outputs" / name / "summary.json")
    return {
        "raw_uploaded": (root / "datasets" / "docrag-raw.uploaded.json").exists(),
        "pushed": bool(pushes),
        "started": any(p.get("started") for p in pushes),
        "summary": summary,
        "complete": bool(summary and summary.get("complete")),
    }


def _remote_step(name: str, st: dict[str, Any], cfg: PipelineConfig) -> Step:
    from docrag.remote.sessions import load_remote_config

    s = load_remote_config().session(name)
    where = "Kaggle " + ("GPU" if s.gpu else "CPU")
    if not st["raw_uploaded"]:
        return Step(
            "Upload the filings to Kaggle",
            "uv run docrag kaggle upload-raw",
            "Creates the private dataset docrag-raw: the 60 re-rendered PDFs and the manifest "
            "(about 86 MB; the size is printed first).",
            f"{LAPTOP} -> Kaggle",
            "about 10 min",
            "docrag-raw has not been uploaded from this laptop.",
        )
    if not st["pushed"]:
        return Step(
            f"Push Kaggle session {name}",
            f"uv run docrag kaggle push {name}",
            f"Saves the session notebook ({s.what}) pinned to the current commit, without "
            "running it, and uploads this laptop's ledgers.",
            f"{LAPTOP} -> Kaggle",
            "about 5 min",
            f"Session {name} has not been pushed.",
        )
    if not st["started"]:
        from docrag.remote.kaggle import editor_steps

        if s.required_secrets:  # Kaggle gives secrets only to runs started from the editor
            return Step(
                f"Start Kaggle session {name} from the notebook editor",
                f"{editor_steps(load_remote_config(), name)}; then uv run docrag kaggle status "
                f"{name}; when complete: uv run docrag kaggle fetch {name}",
                "The session needs the API keys, and Kaggle gives Kaggle Secrets only to runs "
                "started from the notebook editor, never to runs started with `kaggle kernels "
                "push`.",
                YOU,
                "about 5 min",
                f"Session {name} is saved but has not been started.",
                human=True,
            )
        return Step(
            f"Start Kaggle session {name}",
            f"uv run docrag kaggle push {name} --run",
            f"{s.what}. It needs no API keys, so it can be started from this laptop.",
            f"{LAPTOP} -> Kaggle",
            "about 5 min",
            f"Session {name} is saved but has not been started.",
        )
    if st["summary"] is None:
        return Step(
            f"Wait for Kaggle session {name}, then fetch its summary",
            f"uv run docrag kaggle status {name}; when complete: uv run docrag kaggle fetch {name}",
            f"{s.what}. Fetch downloads the summary files (sizes first) and merges the "
            "session's ledgers into this laptop's.",
            where,
            f"about {s.expected_hours:.1f} h on Kaggle",
            f"Session {name} was started; no summary fetched yet.",
        )
    failed = [r for r in st["summary"].get("steps", []) if r.get("status") != "ok"]
    return Step(
        f"Session {name} did not complete",
        f"read data/kaggle/outputs/{name}/summary.md; fix the cause; "
        f"uv run docrag kaggle push {name} --run",
        "The session stopped at: "
        + ("; ".join(f"{r['step']} ({r['status']})" for r in failed) or "an unfinished step")
        + ". Finished work is kept in its output.",
        YOU,
        "depends on the cause",
        f"summary.json of session {name} says it is not complete.",
        human=True,
    )


def _check_models() -> dict[str, Any] | None:
    path = get_settings().cache_dir / "check_models.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _enrichment_expected(cfg: PipelineConfig) -> str:
    """Enrichment calls from the corpus statistics, paced by each model's configured limits."""
    import csv

    from docrag.eval.quota_plan import days_needed, pacing_minutes

    path = get_settings().results_dir / "tables" / "corpus_stats.csv"
    try:
        with open(path, encoding="utf-8", newline="") as f:
            total = next(r for r in csv.DictReader(f) if r["scope"] == "total")
        calls = {
            cfg.ingest.table_summarizer: int(total["tables_to_summarize"]),
            cfg.ingest.chart_vlm: int(total["figures_above_min_area"]),
        }
    except (OSError, StopIteration, KeyError, ValueError):
        return "see results/tables/quota_plan.md"
    per_model: dict[str, int] = {}
    limits = {}
    for role, n in calls.items():
        m = cfg.models.llm(role)
        per_model[m.model] = per_model.get(m.model, 0) + n
        limits[m.model] = m.limits
    minutes = sum(pacing_minutes(n, 0, limits[k]) for k, n in per_model.items())
    days = max(days_needed(n, 0, limits[k]) for k, n in per_model.items())
    return (
        f"{_dur(minutes * 60)} of rate-limit pacing plus API latency, over {days} quota day(s) "
        f"({sum(per_model.values()):,} calls; results/tables/quota_plan.md)"
    )


def _index_built(path: Path) -> bool:
    return (path / "meta.json").exists()


def _real_runs() -> set[str]:
    """Run keys of the finished real runs (read-only; empty if the database is missing or busy)."""
    from docrag.eval.results_db import connect_read_only

    try:
        con = connect_read_only()
    except Exception:  # locked by a running evaluation
        return set()
    if con is None:
        return set()
    try:
        if "runs" not in {r[0] for r in con.execute("SHOW TABLES").fetchall()}:
            return set()
        rows = con.execute("SELECT run_hash FROM runs WHERE NOT stub").fetchall()
    finally:
        con.close()
    return {str(r[0]) for r in rows}


def _judge_labels() -> int | None:
    """Answers labeled so far by ``docrag judge-validate``; ``None`` before the sample is drawn."""
    from docrag.eval.judge_validation import LABELS_FILE, SAMPLE_FILE, load_labels, validation_dir

    d = validation_dir()
    if not (d / SAMPLE_FILE).exists():
        return None
    try:
        return len(load_labels(d / LABELS_FILE))
    except (OSError, json.JSONDecodeError):
        return 0


def suggest_vision_docs(cfg: PipelineConfig) -> list[str]:
    """Filings with the most verified questions, until they hold the planned share of them."""
    path = Path(cfg.eval.goldset)
    path = path if path.is_absolute() else REPO_ROOT / path
    counts: dict[str, int] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                doc = json.loads(line)["gold_doc_id"]
                counts[doc] = counts.get(doc, 0) + 1
    except (OSError, json.JSONDecodeError, KeyError):
        return []
    total = sum(counts.values())
    picked: list[str] = []
    covered = 0
    for doc, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
        if total and covered / total >= cfg.planning.vision_subset_share:
            break
        picked.append(doc)
        covered += n
    return picked


def next_step(base: Path, inline: dict[str, Any] | None = None) -> Step:
    """The first unfinished step of the checklist, read top to bottom."""
    cfg = load_config(base, inline=inline)
    settings = get_settings()
    p = cfg.planning
    status = collect_status(cfg)
    docs = _manifest(cfg)

    # 1. corpus
    if not docs:
        return Step(
            "Download the corpus",
            "uv run docrag acquire",
            "Downloads the 60 10-K filings from EDGAR and prints them to PDF.",
            f"{LAPTOP} + EDGAR",
            "about 10 min",
            "No manifest yet.",
        )

    # 2. the layout v3 parse runs on Kaggle (Session 0); the laptop never parses again (D37)
    marked = sum((settings.raw_dir / d["doc_id"] / RERENDER_MARKER).exists() for d in docs)
    if marked < len(docs):
        return Step(
            "Re-render the remaining filings with UTF-8 declared",
            "uv run docrag acquire --rerender --redownload",
            "Prints the manifest's filings to PDF again (old PDFs move to data/raw/_old_pdfs/). "
            "Light: no layout parse.",
            f"{LAPTOP} + EDGAR",
            "about 25 min",
            f"{marked}/{len(docs)} filings re-rendered.",
        )
    s0 = _remote_session("0")
    if not s0["complete"]:
        return _remote_step("0", s0, cfg)

    # 3. mojibake follow-up
    if cfg.ingest.repair_mojibake:
        sig, repaired = _corpus_stats_repair(cfg)
        if sig != cfg.layout_signature():
            return Step(
                "Recount the corpus on the new parse",
                "uv run docrag corpus-stats",
                "Counts elements, tables, figures and tokens on the new layout parse and how many "
                "elements still needed the mojibake repair.",
                LAPTOP,
                "about 1 min",
                "corpus_stats.md describes an older layout parse.",
            )
        if repaired is not None and repaired <= p.repair_off_max_elements:
            return Step(
                "Switch the mojibake repair off",
                "edit configs/base.yaml and configs/base_paid.yaml: ingest.repair_mojibake: false; "
                "commit and push",
                f"The new parse needed the repair in only {repaired} elements (limit "
                f"{p.repair_off_max_elements}), so the PDFs are fixed; repairing on load is no "
                "longer needed. Session E then enriches under the new parse signature.",
                YOU,
                "about 5 min",
                "corpus_stats.md on the new parse reports near-zero mojibake.",
                human=True,
            )

    # 4. keys, limits, model check
    keys = status["api_keys"]
    missing = [k for k, ok in keys.items() if not ok]
    if missing:
        return Step(
            "Add the API keys",
            f"edit .env: {', '.join(missing)}",
            "Free-mode Mistral key and Gemini key from the provider consoles.",
            YOU,
            "about 10 min",
            f"{', '.join(missing)} not set.",
            human=True,
        )
    checked = _check_models()
    open_actions = [
        m
        for m in (checked or {}).get("models", [])
        if m.get("verdict") not in (None, "usable on free mode", "usable (paid plan)")
        or (m.get("verdict") is None and False in (m.get("listed"), m.get("text_ok")))
        or (m.get("verdict") is None and m.get("image_ok") is False)
        or (
            m.get("verdict") == "usable on free mode"
            and any(
                cfg.models.llm(r).input_price_per_m or cfg.models.llm(r).output_price_per_m
                for r in m.get("roles", [])
                if r in cfg.models.llm_keys()
            )
        )
    ]
    if checked is None:
        return Step(
            "Check the configured models",
            "uv run docrag check-models",
            "Lists each provider's models, verifies the configured ids and sends one text and one "
            "image probe per model; for Mistral it says whether free mode works.",
            API,
            "about 2 min (at most 10 calls)",
            "No check-models result yet.",
        )
    if open_actions:
        m = open_actions[0]
        if m.get("verdict") is None:
            what = (
                "The last check failed for this model (id not listed or a probe refused). Rerun "
                "uv run docrag check-models and follow the notes it prints for it."
            )
        else:
            what = f"{m['verdict']}: {m['action']}"
        return Step(
            f"Act on the model check for {m['model']}",
            "edit configs/base.yaml as below, then uv run docrag check-models",
            what,
            YOU,
            "about 5 min",
            "The last check-models run asks for a change.",
            human=True,
        )
    # 5. Session E (Kaggle CPU + APIs): real enrichment, naive baseline, candidates, review pack
    se = _remote_session("E")
    if not se["complete"]:
        return _remote_step("E", se, cfg)
    ev = status["eval"]
    if not ev["candidates"]:
        return Step(
            "Download the review pack",
            "uv run docrag kaggle fetch E --review",
            "Downloads the candidates with a review crop each, the enriched parse and the chart "
            "crops (sizes first) and installs them into data/, never replacing a different local "
            "file without --overwrite.",
            f"Kaggle -> {LAPTOP}",
            "about 10 min",
            "Session E is complete; its candidates are not on this laptop yet.",
        )

    # 6. Session A (Kaggle GPU) is started now and runs while you review
    sa = _remote_session("A")
    if not sa["started"]:
        return _remote_step("A", sa, cfg)

    # 7. human review steps
    decided = sum(
        n for s, n in ev["review_decisions"].items() if s in ("accepted", "edited", "rejected")
    )
    if decided < ev["candidates"]:
        left = ev["candidates"] - decided
        return Step(
            "Review the candidate questions",
            "uv run docrag eval-review",
            "Accept, edit or reject each candidate with its page open; writes the goldset. "
            "Resumable: quit any time.",
            YOU,
            _dur(left * p.review_minutes_per_candidate * 60),
            f"{decided}/{ev['candidates']} candidates decided "
            f"({ev['goldset_verified'] or 0} verified so far).",
            human=True,
        )
    if ev["chart_labels"] < p.chart_label_sample:
        left = p.chart_label_sample - ev["chart_labels"]
        return Step(
            "Label the chart values",
            "uv run docrag chart-label",
            "Confirm or correct the VLM's data table for each sampled chart (hallucination study).",
            YOU,
            _dur(left * p.chart_label_minutes_per_chart * 60),
            f"{ev['chart_labels']}/{p.chart_label_sample} charts labeled.",
            human=True,
        )
    # A subset only when pipeline B cannot cover the corpus (D12 on a CPU; D41: all 60 on Kaggle)
    if not cfg.vision.doc_ids and not cfg.vision.max_docs and p.vision_subset_share < 1.0:
        docs_for_b = suggest_vision_docs(cfg)
        return Step(
            "Choose the pipeline B/C document subset",
            "edit configs/base.yaml: vision.doc_ids: [" + ", ".join(docs_for_b) + "]",
            "Pipelines B and C run on the filings with the most verified questions (PROGRESS.md "
            "D12). This changes every run hash, so it must be set before any run.",
            YOU,
            "about 2 min",
            "vision.doc_ids is not set.",
            human=True,
        )

    # 8. Session A's embeddings, the limits, the dry-run gate, Session B (the sweep on Kaggle)
    if not sa["complete"]:
        return _remote_step("A", sa, cfg)
    unconfirmed = sorted(
        {
            cfg.models.llm(r).model
            for r in cfg.models.llm_keys()
            if not cfg.models.llm(r).limits.confirmed
        }
    )
    if unconfirmed:
        return Step(
            "Confirm the rate limits",
            "edit configs/base.yaml models.<role>.limits (+ confirmed: true); uv run docrag quota-plan",
            "Copy each model's real limits from the consoles (Mistral: admin.mistral.ai -> Limits; "
            "Gemini: AI Studio -> Rate limits), mark them confirmed and regenerate the quota plan.",
            YOU,
            "about 15 min",
            f"Limits not confirmed for {', '.join(unconfirmed)}.",
            human=True,
        )

    configs = sweep_configs(base, inline)
    from docrag.remote.sessions import load_remote_config

    sb = _remote_session("B")
    if not sb["pushed"]:
        root = settings.data_dir / "kaggle"
        try:
            gate = json.loads((root / "gate.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            gate = None
        if not (gate and gate.get("sweep_ok")):
            failed = [c["check"] for c in (gate or {}).get("checks", []) if not c.get("ok")]
            return Step(
                "Gate 2: check the conditions, dry-run the sweep",
                "uv run docrag gate; uv run docrag ablate --dry-run",
                "Session B starts only if the goldset has enough verified questions, the chart "
                "labels are done, Session A's GPU-vs-CPU check passed, no billing stop is "
                "recorded and the sweep's worst case fits every provider's remaining balance "
                "with 15% headroom; otherwise top up or fix, then run it again.",
                YOU if failed else LAPTOP,
                "about 10 min",
                f"The gate did not pass: {', '.join(failed)}."
                if failed
                else "Session A is complete; the gate has not been run.",
                human=bool(failed),
            )
        name = load_remote_config().datasets["eval"].slug
        if not (root / "datasets" / f"{name}.uploaded.json").exists():
            return Step(
                "Upload the eval set",
                "uv run docrag kaggle upload eval",
                "Creates the private dataset docrag-eval (the verified goldset and the chart "
                "labels), which Session B mounts.",
                f"{LAPTOP} -> Kaggle",
                "about 5 min",
                "The gate passed; docrag-eval has not been uploaded from this laptop.",
            )
    if not sb["complete"]:
        return _remote_step("B", sb, cfg)
    from docrag.eval.runner import run_key

    done = _real_runs()
    pending = [n for n, c in configs if run_key(c) not in done]
    if pending:
        return Step(
            "Download the sweep's results",
            "uv run docrag kaggle fetch B --large",
            f"Brings results/runs.duckdb and the tables of all {len(configs)} runs to this laptop "
            "(sizes first).",
            f"Kaggle -> {LAPTOP}",
            "about 10 min",
            f"{len(configs) - len(pending)}/{len(configs)} runs on this laptop; next: {pending[0]}.",
        )
    labels = _judge_labels()
    if labels is None:
        return Step(
            "Draw the judge-validation sample",
            "uv run docrag judge-validate --draw",
            f"Draws and freezes {p.judge_validation_sample} distinct judged answers from all "
            f"{len(configs)} runs (seed 42, at most 3 per run, no verdicts in the file).",
            LAPTOP,
            "about 1 min",
            "Every run is on this laptop; the sample is not drawn yet.",
        )
    if labels < p.judge_validation_sample:
        left = p.judge_validation_sample - labels
        return Step(
            "Validate the judge",
            "uv run docrag judge-validate --assist",
            "Label the frozen sample's answers yourself, without seeing the judge's verdict; "
            "the verdicts are joined once every answer is labeled (agreement, Cohen's kappa).",
            YOU,
            _dur(left * p.judge_label_minutes_per_answer * 60),
            f"{labels}/{p.judge_validation_sample} answers labeled.",
            human=True,
        )
    overview = settings.results_dir / "tables" / "runs_overview.md"
    newest = max(
        [settings.runs_db.stat().st_mtime]
        + [f.stat().st_mtime for f in (settings.data_dir / "judge_validation").glob("*.json")]
    )
    if not overview.exists() or overview.stat().st_mtime < newest:
        return Step(
            "Write the report",
            "uv run docrag report",
            "Regenerates every table and figure from results/runs.duckdb.",
            LAPTOP,
            "about 2 min",
            "The tables are older than the results database.",
        )
    return Step(
        "Write up the findings",
        "edit docs/FINDINGS.md and README.md (headline results)",
        "All runs, labels and tables are done: fill the [TBD] sections from results/tables.",
        YOU,
        "a few hours",
        "Everything else is complete.",
        human=True,
    )


def render_step(step: Step, console: Any) -> None:
    """Print the step as a short panel: command first, then who, how long, what and why."""
    from rich.panel import Panel

    stop = (
        "  [bold yellow](your step: the checklist waits for you)[/bold yellow]"
        if step.human
        else ""
    )
    body = (
        f"[bold]{step.command}[/bold]\n\n"
        f"who:      {step.who}{stop}\n"
        f"expected: {step.expected}\n"
        f"what:     {step.what}\n"
        f"why now:  {step.why}"
    )
    console.print(Panel(body, title=f"next: {step.title}", border_style="cyan", expand=False))

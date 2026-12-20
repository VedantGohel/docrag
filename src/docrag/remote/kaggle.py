"""The laptop side of the Kaggle sessions: datasets, push, status, fetch (Kaggle CLI).

The CLI is called as configured in ``DOCRAG_KAGGLE_CLI`` (default ``uvx --with six
kaggle@latest``); its token lives in ``~/.kaggle`` and is never read or printed here. Every
dataset and notebook is private. Nothing secret is staged: the state dataset carries the
ledgers (spend and usage counters) and the spend ceilings only.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from docrag.config import REPO_ROOT, get_settings
from docrag.offload.common import read_json, write_json
from docrag.remote.notebook import kernel_metadata, render_session_notebook
from docrag.remote.sessions import RemoteConfig, load_remote_config

LICENSE = [{"name": "CC0-1.0"}]  # SEC filings are public; the datasets stay private anyway
# What a stopped or cancelled session left that a rerun can build on (`fetch --partial`): the
# summary and logs if any, the ledgers, the content cache and the parsed filings
PARTIAL_PATTERN = (
    r"^(summary\.json|summary\.md|ledgers\.json|results/logs/"
    r"|data/cache/(content|spend|usage)/|data/processed/parsed/)"
)
REVIEW_PREFIX = "data/review_pack/"  # `docrag review-pack` output inside a session's output


class KaggleError(RuntimeError):
    pass


def kaggle_cmd() -> list[str]:
    return shlex.split(get_settings().docrag_kaggle_cli)


def run(args: list[str], timeout: float = 1800) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*kaggle_cmd(), *args], capture_output=True, text=True, timeout=timeout, check=False
    )


def username() -> str:
    """The Kaggle user: DOCRAG_KAGGLE_USERNAME, else the username line of `kaggle config view`
    (only that line is read; nothing else from the config is kept or shown)."""
    configured = get_settings().docrag_kaggle_username
    if configured:
        return configured
    out = run(["config", "view"], timeout=300).stdout
    for line in out.splitlines():
        m = re.match(r"^\s*-?\s*username\s*:\s*(\S+)\s*$", line, re.IGNORECASE)
        if m:
            return m.group(1)
    raise KaggleError("could not find the Kaggle username: set DOCRAG_KAGGLE_USERNAME in .env")


def staging_root() -> Path:
    return get_settings().data_dir / "kaggle"


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)  # same volume: no extra disk
    except OSError:
        shutil.copy2(src, dst)


def _dataset_metadata(title: str, ref: str) -> dict[str, Any]:
    return {"title": title, "id": ref, "licenses": LICENSE}


def dir_size(path: Path) -> tuple[int, int]:
    files = [p for p in path.rglob("*") if p.is_file()]
    return len(files), sum(p.stat().st_size for p in files)


def stage_raw(cfg: RemoteConfig, user: str) -> Path:
    """The re-rendered PDFs (flat, <doc_id>.pdf) and the manifest; nothing else."""
    d = cfg.datasets["raw"]
    out = staging_root() / "datasets" / d.slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    manifest_path = REPO_ROOT / "data" / "raw" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for doc in manifest["documents"]:
        pdf = REPO_ROOT / doc["pdf_path"]
        if not pdf.exists():
            raise FileNotFoundError(f"{pdf} is missing")
        _link_or_copy(pdf, out / f"{doc['doc_id']}.pdf")
    shutil.copy2(manifest_path, out / "manifest.json")
    write_json(out / "dataset-metadata.json", _dataset_metadata(d.title, f"{user}/{d.slug}"))
    return out


def stage_state(cfg: RemoteConfig, user: str) -> Path:
    """The laptop's ledgers (no keys, no prompts) and its spend ceilings."""
    from docrag.ledgers import export_ledgers

    d = cfg.datasets["state"]
    out = staging_root() / "datasets" / d.slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    export_ledgers(out / "ledgers.json")
    s = get_settings()
    write_json(
        out / "session_env.json",
        {
            "DOCRAG_SPEND_CEILING_USD": s.docrag_spend_ceiling_usd,
            "DOCRAG_SPEND_CEILING_BY_FAMILY_USD": json.dumps(s.spend_family_ceilings()),
            "DOCRAG_DISPLAY_TZ": s.docrag_display_tz,
        },
    )
    write_json(out / "dataset-metadata.json", _dataset_metadata(d.title, f"{user}/{d.slug}"))
    return out


def stage_eval(cfg: RemoteConfig, user: str) -> Path:
    """The verified goldset and the chart labels (read, never changed), for Session B."""
    d = cfg.datasets["eval"]
    out = staging_root() / "datasets" / d.slug
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    eval_dir = get_settings().eval_dir
    for name in ("goldset.jsonl", "chart_labels.json"):
        if not (eval_dir / name).exists():
            raise FileNotFoundError(f"{eval_dir / name} is missing: finish the review first")
        shutil.copy2(eval_dir / name, out / name)
    write_json(out / "dataset-metadata.json", _dataset_metadata(d.title, f"{user}/{d.slug}"))
    return out


def resume_kinds(cfg: RemoteConfig) -> dict[str, str]:
    """Resume dataset -> the session that attaches it (``resume_dataset``). Only these can be
    uploaded: an earlier run's dataset that no session attaches any more stays as it is."""
    out: dict[str, str] = {}
    for name, s in cfg.sessions.items():
        if s.resume_dataset is not None:
            out[s.resume_dataset] = name
    return out


def stage_resume(cfg: RemoteConfig, user: str, session: str = "B") -> Path:
    """The results of the session's last fetched run (runs.duckdb and the per-run files), so a
    rerun skips the runs that are done, into the session's resume dataset. Needs
    ``docrag kaggle fetch <session> --large`` first."""
    kind = cfg.sessions[session].resume_dataset
    if kind is None:
        raise KaggleError(f"session {session} has no resume dataset (configs/kaggle.yaml)")
    d = cfg.datasets[kind]
    src = staging_root() / "outputs" / session / "results"
    if not (src / "runs.duckdb").exists():
        raise FileNotFoundError(
            f"{src / 'runs.duckdb'} is missing: run `docrag kaggle fetch {session} --large` first"
        )
    out = staging_root() / "datasets" / d.slug
    if out.exists():
        shutil.rmtree(out)
    (out / "results").mkdir(parents=True)
    shutil.copy2(src / "runs.duckdb", out / "results" / "runs.duckdb")
    if (src / "runs").is_dir():
        shutil.copytree(src / "runs", out / "results" / "runs")
    write_json(out / "dataset-metadata.json", _dataset_metadata(d.title, f"{user}/{d.slug}"))
    return out


def stage_e_resume(cfg: RemoteConfig, user: str, session: str = "E") -> Path:
    """What a stopped or cancelled Session E left (``docrag kaggle fetch E --partial``): its
    content cache, which holds every paid reply, and the filings it finished parsing. A filing
    cut off mid-write is left out (the rerun parses it again, replaying its calls). Never the
    ledgers: those were merged into the laptop's on fetch and travel in the state dataset."""
    from docrag.schemas import ParsedDocument

    d = cfg.datasets["e_resume"]
    src = staging_root() / "outputs" / session / "data"
    content = src / "cache" / "content"
    if not (content / "cache.db").exists():
        raise FileNotFoundError(
            f"{content / 'cache.db'} is missing: run `docrag kaggle fetch {session} --partial` "
            "first"
        )
    out = staging_root() / "datasets" / d.slug
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(content, out / "cache" / "content")
    for f in sorted((src / "processed" / "parsed").glob("*/*.json")):
        if f.parent.name.endswith("-stub") or f.name == "ingest_report.json":
            continue  # stub parses come from Session 0; the report is rewritten by the rerun
        try:
            ParsedDocument.model_validate_json(f.read_text(encoding="utf-8"))
        except ValueError:
            continue
        dest = out / "processed" / "parsed" / f.parent.name / f.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)
    write_json(out / "dataset-metadata.json", _dataset_metadata(d.title, f"{user}/{d.slug}"))
    return out


def partial_contents(dest: Path) -> dict[str, Any]:
    """What a fetched partial output holds: cached replies by namespace, parsed filings by
    parse directory, and whether the summary and ledgers were written."""
    import diskcache

    out: dict[str, Any] = {
        "summary": (dest / "summary.json").exists(),
        "ledgers_json": (dest / "ledgers.json").exists(),
        "cache_entries": {},
        "parsed": {},
    }
    content = dest / "data" / "cache" / "content"
    if (content / "cache.db").exists():
        cache = diskcache.Cache(str(content))
        try:
            counts: dict[str, int] = {}
            for k in cache.iterkeys():
                ns = str(k).split(":", 1)[0]
                counts[ns] = counts.get(ns, 0) + 1
            out["cache_entries"] = dict(sorted(counts.items()))
        finally:
            cache.close()
    for d in sorted((dest / "data" / "processed" / "parsed").glob("*")):
        if d.is_dir():
            out["parsed"][d.name] = sum(
                1 for f in d.glob("*.json") if f.name != "ingest_report.json"
            )
    return out


def upload(kind: str, cfg: RemoteConfig | None = None) -> dict[str, Any]:
    """Stage and upload the eval set (``eval``), Session B's resume results (its
    ``resume_dataset``, ``resume_run3`` since D63) or what a stopped Session E left
    (``e_resume``)."""
    cfg = cfg or load_remote_config()
    user = username()
    resumes = resume_kinds(cfg)
    if kind == "eval":
        folder = stage_eval(cfg, user)
    elif kind == "e_resume" and resumes.get(kind) == "E":
        folder = stage_e_resume(cfg, user)
    elif kind in resumes:
        folder = stage_resume(cfg, user, resumes[kind])
    else:
        raise KaggleError(
            f"cannot upload {kind!r}: eval, or a session's resume dataset ({sorted(resumes)})"
        )
    ref = f"{user}/{cfg.datasets[kind].slug}"
    action = upload_dataset(folder, ref, f"{kind} {time.strftime('%Y-%m-%d %H:%M')}")
    wait_dataset_ready(ref)
    n, size = dir_size(folder)
    rec = {"dataset": ref, "action": action, "files": n - 1, "bytes": size}
    write_json(folder.parent / f"{cfg.datasets[kind].slug}.uploaded.json", rec)
    return rec


def dataset_exists(ref: str) -> bool:
    return run(["datasets", "status", ref], timeout=300).returncode == 0


# Sub-folders go up as zip archives (the CLI's default, "skip", leaves them out without a
# word: docrag-e-resume, all folders, was never created on 2026-12-11); files are kept as they
# are, never converted to CSV. Kaggle unpacks an archive into the dataset's TOP LEVEL, not into
# a folder of its name: docrag-b-resume's results/ arrived as runs.duckdb and runs/ (2026-12-15,
# PROGRESS.md D61), so the runner reads both layouts.
UPLOAD_MODE = ["-r", "zip", "-t"]


def upload_dataset(folder: Path, ref: str, message: str) -> str:
    """Create the private dataset, or add a version if it exists. Returns what was done."""
    if dataset_exists(ref):
        res = run(["datasets", "version", "-p", str(folder), "-m", message, "-q", *UPLOAD_MODE])
        action = "new version"
    else:
        res = run(["datasets", "create", "-p", str(folder), "-q", *UPLOAD_MODE])
        action = "created (private)"
    if res.returncode != 0:
        raise KaggleError(f"dataset {ref}: {res.stdout.strip()} {res.stderr.strip()}".strip())
    return action


def wait_dataset_ready(ref: str, timeout_s: float = 1800, poll_s: float = 20) -> str:
    end = time.time() + timeout_s
    last = ""
    while time.time() < end:
        res = run(["datasets", "status", ref], timeout=300)
        last = (res.stdout + res.stderr).strip()
        if res.returncode == 0 and "ready" in last.lower():
            return last
        time.sleep(poll_s)
    raise KaggleError(f"dataset {ref} not ready after {timeout_s:.0f} s: {last}")


def pushed_commit() -> str:
    """HEAD, which must be on GitHub (the notebook clones it) with no uncommitted changes."""

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True, check=True
        ).stdout.strip()

    head = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise KaggleError(
            "uncommitted changes: commit and push them first (the session clones HEAD)"
        )
    if "origin/main" not in git("branch", "-r", "--contains", head).split():
        raise KaggleError("HEAD is not on origin/main yet: git push origin main first")
    return head


def render_kernel(
    cfg: RemoteConfig,
    session: str,
    user: str,
    commit: str,
    extra_datasets: tuple[str, ...] = (),
    skip_datasets: tuple[str, ...] = (),
) -> Path:
    s = cfg.session(session)
    out = staging_root() / "sessions" / session
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    code_file = f"{s.slug}.ipynb"
    nb = render_session_notebook(cfg, session, commit)
    (out / code_file).write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")
    write_json(
        out / "kernel-metadata.json",
        kernel_metadata(cfg, session, user, code_file, extra_datasets, skip_datasets),
    )
    return out


ACCELERATOR_LABELS = {"NvidiaTeslaT4": "GPU T4 x2"}  # as the editor's Accelerator menu names it


def editor_steps(cfg: RemoteConfig, session: str, accelerator: str | None = None) -> str:
    """How to start a session that needs API keys: from the notebook editor, as a batch run."""
    s = cfg.session(session)
    gpu = accelerator or cfg.accelerator
    acc = ACCELERATOR_LABELS.get(gpu, gpu) if s.gpu else "None"
    hurry = " (the editor holds a GPU while it is open: do this in one go)" if s.gpu else ""
    # the session's own secrets (Session D needs only MISTRAL_API_KEY); all of them if it names none
    secrets = s.required_secrets or cfg.secrets
    tick = f"make sure {', '.join(secrets)} {'is' if len(secrets) == 1 else 'are'} ticked" + (
        f" ({', '.join(x for x in cfg.secrets if x not in secrets)} not needed)"
        if len(secrets) < len(cfg.secrets)
        else ""
    )
    return (
        f"on kaggle.com open the notebook {s.slug!r} ({s.title}) -> Edit{hurry}; in the editor "
        f"Add-ons -> Secrets -> {tick}; Settings -> "
        f"Accelerator {acc}, Internet On; run no cell; Save Version -> Save & Run All (Commit) "
        "-> Save. That starts the batch run (a new version). Then stop the editor session with "
        "the power button inside the editor (its draft session ends; the batch run goes on); "
        f"never stop the {s.title!r} version that is queued or running"
    )


def push(
    session: str,
    start: bool = False,
    cfg: RemoteConfig | None = None,
    accelerator: str | None = None,
    resume: bool = False,
    prepare: bool = False,
) -> dict[str, Any]:
    """Re-version the state dataset (laptop ledgers), then push the session notebook.
    ``start=False`` saves it without running (to attach the Kaggle Secrets first);
    ``accelerator`` replaces the configured GPU (e.g. a fallback when the T4 queue is long);
    ``resume`` also attaches the session's resume dataset (B: ``docrag kaggle upload resume``,
    E: ``docrag kaggle upload e_resume``);
    ``prepare`` creates the notebook early (never run) so its secrets and settings can be set
    in the editor ahead of time: datasets that do not exist yet (the eval set) are left out,
    and ``docrag next`` does not count it as the session's push."""
    cfg = cfg or load_remote_config()
    s = cfg.session(session)
    if prepare and start:
        raise KaggleError("--prepare never runs the session: drop --run")
    if start and s.required_secrets:
        raise KaggleError(
            f"session {session} needs the Kaggle Secrets {s.required_secrets}, and Kaggle gives "
            "secrets only to runs started from the notebook editor, never to runs started by "
            f"`kaggle kernels push` (2026-12-10: sessions 0 and E got none). Push without --run, "
            f"then: {editor_steps(cfg, session)}"
        )
    user = username()
    commit = pushed_commit()
    if resume and s.resume_dataset is None:
        raise KaggleError(f"session {session} has no resume dataset (configs/kaggle.yaml)")
    extra = (s.resume_dataset,) if resume and s.resume_dataset else ()
    skipped: list[str] = []
    for d in [*s.datasets, *extra]:
        if d == "state":
            continue
        ref = f"{user}/{cfg.datasets[d].slug}"
        if not dataset_exists(ref):
            if prepare and d != "raw":
                skipped.append(d)
                continue
            how = "upload-raw" if d == "raw" else f"upload {d}"
            raise KaggleError(f"dataset {ref} does not exist: run `docrag kaggle {how}` first")
    state_ref = f"{user}/{cfg.datasets['state'].slug}"
    state_action = upload_dataset(
        stage_state(cfg, user), state_ref, f"ledgers before session {session}"
    )
    wait_dataset_ready(state_ref)
    folder = render_kernel(cfg, session, user, commit, extra, tuple(skipped))
    args = ["kernels", "push", "-p", str(folder)]
    gpu = (accelerator or cfg.accelerator) if s.gpu else None
    if gpu:
        args += ["--accelerator", gpu]
    if not start:
        args.append("--no-run")
    res = run(args)
    if res.returncode != 0:
        raise KaggleError(f"kernels push: {res.stdout.strip()} {res.stderr.strip()}".strip())
    record = {
        "session": session,
        "kernel": f"{user}/{s.slug}",
        "commit": commit,
        "started": start,
        "accelerator": gpu,
        "resume": resume,
        "prepared": prepare,
        "datasets_left_out": skipped,
        "pushed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "state_dataset": state_action,
        "cli": res.stdout.strip(),
    }
    log_path = staging_root() / "sessions" / f"{session}.pushes.json"
    history = (read_json(log_path) or {}).get("pushes", [])
    write_json(log_path, {"pushes": [*history, record]})
    return record


def status(session: str, cfg: RemoteConfig | None = None) -> str:
    cfg = cfg or load_remote_config()
    ref = f"{username()}/{cfg.session(session).slug}"
    res = run(["kernels", "status", ref], timeout=300)
    return (res.stdout + res.stderr).strip()


def list_outputs(
    session: str, cfg: RemoteConfig | None = None, max_pages: int = 100, version: int | None = None
) -> list[dict[str, Any]]:
    """Output files of the session's latest run (or of notebook ``version``), 200 per call
    (the CLI's maximum). The CLI (2.2.x) reports base names only and no reliable size:
    ``bytes`` is None unless it does."""
    cfg = cfg or load_remote_config()
    ref = f"{username()}/{cfg.session(session).slug}" + (f"/{version}" if version else "")
    files: list[dict[str, Any]] = []
    token: str | None = None
    for _ in range(max_pages):
        args = ["kernels", "files", ref, "--format", "json", "--page-size", "200"]
        res = run(args + (["--page-token", token] if token else []), timeout=600)
        if res.returncode != 0:
            raise KaggleError(f"kernels files: {res.stdout.strip()} {res.stderr.strip()}".strip())
        token, page = parse_file_page(res.stdout)
        files += page
        if not token:
            break
    return files


def parse_file_page(text: str) -> tuple[str | None, list[dict[str, Any]]]:
    """One page of ``kernels files``: an optional "Next Page Token = ..." line, then JSON."""
    m = re.match(r"\s*Next Page Token = (\S+)\s*\n", text)
    return (
        (m.group(1), parse_file_listing(text[m.end() :])) if m else (None, parse_file_listing(text))
    )


def parse_file_listing(text: str) -> list[dict[str, Any]]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []
    items = data.get("files", data) if isinstance(data, dict) else data
    out = []
    for it in items if isinstance(items, list) else []:
        name = it.get("name") or it.get("fileName") or it.get("ref") or ""
        # "size" is not used: CLI 2.2.x fills it with the same small number for every file
        raw = it.get("totalBytes") or it.get("sizeBytes")
        try:
            size: int | None = int(raw) if raw is not None else None
        except (TypeError, ValueError):
            size = None
        out.append({"name": str(name), "bytes": size})
    return out


def fetch(
    session: str,
    large: bool = False,
    cfg: RemoteConfig | None = None,
    review: bool = False,
    overwrite: bool = False,
    partial: bool = False,
    version: int | None = None,
) -> dict[str, Any]:
    """Download the session's summary files (all outputs with ``large``) and merge its
    ledgers into the laptop's, so the spend ceilings stay global. ``review`` downloads only
    the review pack and installs it into the data directory (``install_review_pack``).
    ``partial`` downloads what a stopped or cancelled run left that a rerun can build on
    (``PARTIAL_PATTERN``); with no ``ledgers.json`` its ledgers are read from its cache
    directory and merged all the same. ``version`` reads that notebook version's output: a
    run cancelled at Kaggle's 12-hour limit is not the "latest run" the CLI serves by default
    (Session E's first run is version 4)."""
    from docrag.ledgers import export_ledgers_from, import_ledgers

    cfg = cfg or load_remote_config()
    s = cfg.session(session)
    ref = f"{username()}/{s.slug}" + (f"/{version}" if version else "")
    dest = staging_root() / "outputs" / session
    dest.mkdir(parents=True, exist_ok=True)
    # 200 per listing call (the CLI's maximum; its default of 20 means ~325 calls for
    # Session 0's ~6,500 output files even when only the summaries are downloaded)
    args = ["kernels", "output", ref, "-p", str(dest), "-o", "-q", "--page-size", "200"]
    if review:
        args += ["--file-pattern", "^" + re.escape(REVIEW_PREFIX)]
    elif partial:
        args += ["--file-pattern", PARTIAL_PATTERN]
    elif not large:
        args += ["--file-pattern", "^(" + "|".join(re.escape(f) for f in s.summary_files) + ")$"]
    res = run(args, timeout=7200)
    if res.returncode != 0:
        raise KaggleError(f"kernels output: {res.stdout.strip()} {res.stderr.strip()}".strip())
    result: dict[str, Any] = {"dest": str(dest), "files": dir_size(dest)}
    if review:
        from docrag.eval.review_pack import MANIFEST, install_review_pack

        pack = dest / REVIEW_PREFIX
        if not (pack / MANIFEST).exists():
            raise KaggleError(f"session {session} has no review pack ({REVIEW_PREFIX}{MANIFEST})")
        result["review_pack"] = install_review_pack(pack, overwrite=overwrite)
    if (dest / "ledgers.json").exists():
        result["ledgers"] = import_ledgers(dest / "ledgers.json")
    elif partial and (dest / "data" / "cache" / "spend").is_dir():
        state = export_ledgers_from(
            dest / "data" / "cache", f"kaggle-{session}-", dest / "ledgers.from-cache.json"
        )
        result["ledgers"] = import_ledgers(state)
    if partial:
        result["partial"] = partial_contents(dest)
    result["summary"] = read_json(dest / "summary.json")
    return result

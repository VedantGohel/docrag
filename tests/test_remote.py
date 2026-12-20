"""Kaggle sessions without Kaggle: config, the pushed notebook (secret NAMES only), the state
dataset (no secrets), the runner end to end on a fake /kaggle tree, and push/fetch through a
fake Kaggle CLI."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from docrag.cli import EXIT_CODE_RUNS_FAILED
from docrag.config import get_settings
from docrag.eval import cite_remeasure as cr
from docrag.ledgers import FORMAT
from docrag.remote import kaggle as kg
from docrag.remote import runner
from docrag.remote.notebook import kernel_metadata, render_session_notebook, session_params
from docrag.remote.sessions import load_remote_config
from tests.test_integration import corpus  # noqa: F401  (fixture re-export)

SECRET_VALUE = "sk-test-not-a-real-key-123"


def test_every_session_slug_is_the_one_kaggle_derives_from_its_title() -> None:
    """Kaggle names a new notebook after its title, not after the id in kernel-metadata.json:
    A3 was pushed as docrag-sa3-colqwen32 and created as docrag-sa3-colqwen-float32, so status,
    fetch and later sessions mounting it looked for a notebook that did not exist."""
    import re

    for name, s in load_remote_config().sessions.items():
        derived = re.sub(r"[^a-z0-9]+", "-", s.title.lower()).strip("-")
        assert s.slug == derived, f"session {name}: slug {s.slug}, title gives {derived}"


def test_sessions_config_is_valid() -> None:
    cfg = load_remote_config()
    s0 = cfg.session("0")
    assert s0.gpu and s0.sources == [] and ["ingest", "--stub"] in s0.steps
    assert ["corpus-stats"] in s0.steps
    e = cfg.session("E")
    assert not e.gpu and e.sources == ["0"]
    a2 = cfg.session("A2")  # Session A's two unfinished ColQwen2.5 steps, from A's output
    assert a2.gpu and a2.sources == ["A"] and a2.completes == "A" and not a2.required_secrets
    assert a2.steps == cfg.session("A").steps[-2:]
    # the same two steps in float32 (D57), after a float32-only benchmark, from A2's output
    a3 = cfg.session("A3")
    assert a3.gpu and a3.sources == ["A2"] and a3.completes == "A" and not a3.required_secrets
    assert a3.steps == [["vision-bench", "--only", "colqwen2.5 float32"], *a2.steps]
    assert "results/tables/vision_bench.json" in a3.summary_files
    assert a3.time_budget_hours <= 12.0  # Kaggle's GPU session limit
    assert cfg.session("B").sources == ["A", "A2", "A3"]  # A3: float32 ColQwen2.5 pages
    assert runner.carried_sources(cfg, cfg.session("B")) == {"A": "A2", "A2": "A3"}
    assert set(e.required_secrets) == {"MISTRAL_API_KEY", "GEMINI_API_KEY"}
    g2 = cfg.session("G2")  # candidates round 2: Gemini only, from E's output, CPU
    assert not g2.gpu and g2.sources == ["E"] and g2.required_secrets == ["GEMINI_API_KEY"]
    assert g2.steps == [["eval-candidates", "--round", "2"]] and g2.completes is None
    assert "data/eval/candidates_round2.jsonl" in g2.summary_files
    with pytest.raises(KeyError, match="unknown session"):
        cfg.session("Z")


def test_notebook_pins_the_commit_and_carries_only_secret_names() -> None:
    cfg = load_remote_config()
    nb = render_session_notebook(cfg, "0", "a" * 40)
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(code, "session.ipynb", "exec")
    params_cell = next(
        "".join(c["source"]) for c in nb["cells"] if "".join(c["source"]).startswith("PARAMS")
    )
    scope: dict[str, Any] = {}
    exec(params_cell, scope)  # the cell is a plain Python literal
    assert scope["PARAMS"] == session_params(cfg, "0", "a" * 40)
    assert scope["PARAMS"]["commit"] == "a" * 40 and scope["PARAMS"]["gpu"] is True
    assert "UserSecretsClient" in code and "get_secret" in code
    assert SECRET_VALUE not in json.dumps(nb)
    meta = kernel_metadata(cfg, "E", "someone", "docrag-se-enrich.ipynb")
    assert meta["is_private"] and meta["enable_internet"] and not meta["enable_gpu"]
    assert meta["kernel_sources"] == ["someone/docrag-s0-layout"]
    assert meta["dataset_sources"] == ["someone/docrag-raw", "someone/docrag-state"]


def _fake_repo(manifest: Path, tmp_path: Path) -> Path:
    """A 'clone' whose data/raw/manifest.json is the integration corpus's."""
    repo = tmp_path / "repo"
    (repo / "data" / "raw").mkdir(parents=True)
    data = json.loads(manifest.read_text(encoding="utf-8"))
    for d in data["documents"]:
        d["pdf_path"] = f"data/raw/{d['doc_id']}/{d['doc_id']}.pdf"
    (repo / "data" / "raw" / "manifest.json").write_text(json.dumps(data), encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def _raw_dataset(manifest: Path, repo: Path, root: Path) -> None:
    raw = root / "docrag-raw"
    raw.mkdir(parents=True)
    shutil.copy2(repo / "data" / "raw" / "manifest.json", raw / "manifest.json")
    for d in json.loads(manifest.read_text(encoding="utf-8"))["documents"]:
        shutil.copy2(d["pdf_path"], raw / f"{d['doc_id']}.pdf")


def test_runner_session_end_to_end(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, _ = corpus
    repo = _fake_repo(manifest, tmp_path)
    inputs = tmp_path / "kaggle" / "input"
    _raw_dataset(manifest, repo, inputs)
    state = inputs / "docrag-state"
    state.mkdir(parents=True)
    laptop = {
        "format": FORMAT,
        "origin": "local",
        "spend": {"spend|local|google": 20_000, "calls|local|google": 2},
        "usage": [],
        "stops": [],
    }
    (state / "ledgers.json").write_text(json.dumps(laptop), encoding="utf-8")
    (state / "session_env.json").write_text(
        json.dumps(
            {"DOCRAG_SPEND_CEILING_USD": 15, "DOCRAG_SPEND_CEILING_BY_FAMILY_USD": '{"google": 11}'}
        ),
        encoding="utf-8",
    )
    cfg = load_remote_config()
    cfg.sessions["0"].steps = [["config", "show"], ["no-such-command"]]
    cfg.sessions["0"].gpu = False
    work = tmp_path / "kaggle" / "working"
    monkeypatch.setenv("MISTRAL_API_KEY", SECRET_VALUE)
    summary = runner.main("0", cfg=cfg, input_root=inputs, work=work, repo=repo)
    get_settings.cache_clear()

    assert [r["status"] for r in summary["steps"]] == ["ok", "failed"]
    assert not summary["complete"]
    assert (
        repo / "data" / "raw" / "ACME_2024" / "ACME_2024.pdf"
    ).exists()  # placed for the manifest
    assert summary["spend"]["total_usd"] == pytest.approx(0.02)  # the laptop's spend came along
    assert summary["spend"]["family_ceilings_usd"] == {"google": 11}
    assert summary["origin"].startswith("kaggle-0-")
    for name in ("summary.json", "summary.md", "ledgers.json"):
        assert (work / name).exists()
        assert SECRET_VALUE not in (work / name).read_text(encoding="utf-8")
    for log in (work / "results" / "logs").rglob("*.log"):
        assert SECRET_VALUE not in log.read_text(encoding="utf-8")
    assert "NOT complete" in (work / "summary.md").read_text(encoding="utf-8")


def test_a_stale_raw_dataset_is_refused(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    manifest, _ = corpus
    repo = _fake_repo(manifest, tmp_path)
    inputs = tmp_path / "input"
    _raw_dataset(manifest, repo, inputs)
    stale = json.loads((inputs / "docrag-raw" / "manifest.json").read_text(encoding="utf-8"))
    stale["documents"][0]["n_pages"] += 1
    (inputs / "docrag-raw" / "manifest.json").write_text(json.dumps(stale), encoding="utf-8")
    with pytest.raises(RuntimeError, match="does not match"):
        runner.place_raw(inputs / "docrag-raw", repo)


def test_sources_are_copied_without_their_ledgers(tmp_path: Path) -> None:
    src = tmp_path / "s0"
    for rel in (
        "data/processed/layout/x/A.json",
        "data/cache/spend/cache.db",
        "data/cache/usage/u.sqlite3",
        "data/cache/content/cache.db",
    ):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text("x", encoding="utf-8")
    work = tmp_path / "work"
    runner.mount_source(src, work)
    assert (work / "data/processed/layout/x/A.json").exists()
    assert (work / "data/cache/content/cache.db").exists()
    assert not (work / "data/cache/spend").exists() and not (work / "data/cache/usage").exists()


@pytest.mark.parametrize("layout", ["results/", ""])
def test_a_scratch_session_keeps_data_out_of_the_output(tmp_path: Path, layout: str) -> None:
    """Session B: data and cache on scratch, results in the output, the eval set where the
    config reads it, the resume dataset's runs restored (from results/ as staged, or from the
    top level, where Kaggle unpacked the upload's results.zip in run 3, D61). Session A (marked incomplete: its
    ColQwen2.5 step failed), A2 and A3 are all mounted; A's data comes with A2's output and
    A2's with A3's, each started from a copy of the one before, so only A3's is copied."""
    repo, inputs = tmp_path / "repo", tmp_path / "input"
    work, scratch = tmp_path / "working", tmp_path / "scratch"
    files = {
        "docrag-sa-embed/summary.json": '{"complete": false}',
        "docrag-sa-embed/data/cache/content/cache.db": "vectors",
        "docrag-sa-embed/data/cache/spend/cache.db": "ledger",
        "docrag-sa-embed/data/only-in-a.txt": "never copied from A",
        "docrag-sa-embed/results/tables/embed_validation.md": "ok",
        "docrag-sa2-colqwen/summary.json": '{"complete": true}',
        "docrag-sa2-colqwen/data/cache/content/cache.db": "vectors + colqwen",
        "docrag-sa2-colqwen/data/cache/spend/cache.db": "ledger",
        "docrag-sa2-colqwen/data/only-in-a2.txt": "never copied from A2",
        "docrag-sa2-colqwen/results/tables/embed_validation.md": "ok + colqwen",
        "docrag-sa3-colqwen-float32/summary.json": '{"complete": true}',
        "docrag-sa3-colqwen-float32/data/cache/content/cache.db": "vectors + colqwen float32",
        "docrag-sa3-colqwen-float32/data/cache/spend/cache.db": "ledger",
        "docrag-sa3-colqwen-float32/results/tables/embed_validation.md": "ok + colqwen float32",
        "docrag-eval/goldset.jsonl": '{"qid": "q1"}\n{"qid": "q2"}\n',
        "docrag-eval/chart_labels.json": '{"c1": {}}',
        f"docrag-b-resume-run3/{layout}runs.duckdb": "db",
        f"docrag-b-resume-run3/{layout}runs/base.json": "{}",
    }
    for rel, text in files.items():
        (inputs / rel).parent.mkdir(parents=True, exist_ok=True)
        (inputs / rel).write_text(text, encoding="utf-8")
    cfg = load_remote_config()
    s = cfg.sessions["B"]
    s.steps, s.gpu, s.datasets = [["config", "show"]], False, ["state", "eval"]
    s.resume_runs, s.page_sources = [], {}  # tested on their own (test_preflight.py)
    summary = runner.main("B", cfg=cfg, input_root=inputs, work=work, repo=repo, scratch=scratch)
    get_settings.cache_clear()

    assert summary["complete"]
    assert runner.carried_sources(cfg, s) == {"A": "A2", "A2": "A3"}
    content = (scratch / "data/cache/content/cache.db").read_text("utf-8")
    assert content == "vectors + colqwen float32"
    assert not (scratch / "data/only-in-a.txt").exists()  # A's data came with A3's output
    assert not (scratch / "data/only-in-a2.txt").exists()  # and A2's
    validation = (work / "results/tables/embed_validation.md").read_text("utf-8")
    assert validation == "ok + colqwen float32"
    spend = scratch / "data/cache/spend/cache.db"  # ledgers are merged, never copied
    assert not spend.exists() or spend.read_bytes() != b"ledger"
    assert not (work / "data").exists()  # nothing big in the output
    assert (work / "results/tables/embed_validation.md").exists()
    assert (repo / "data/eval/goldset.jsonl").exists()  # eval.goldset is relative to the repo
    assert (scratch / "data/eval/chart_labels.json").exists()
    assert summary["eval"] == {"goldset.jsonl": 2, "chart_labels.json": 1}
    assert summary["resumed"] == ["runs.duckdb", "runs"]
    assert (work / "results/runs/base.json").exists()
    assert set(summary["disk"]) == {"output", "scratch"}


def test_resume_results_are_found_in_either_layout(tmp_path: Path) -> None:
    staged, unpacked, empty = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    for d in (staged / "results", unpacked, empty):
        d.mkdir(parents=True)
    (staged / "results" / "runs.duckdb").write_text("db", encoding="utf-8")
    (unpacked / "runs.duckdb").write_text("db", encoding="utf-8")
    (empty / "readme.txt").write_text("x", encoding="utf-8")
    assert runner.resume_results_dir(staged) == staged / "results"
    assert runner.resume_results_dir(unpacked) == unpacked
    assert runner.resume_results_dir(empty) is None


def test_an_attached_resume_dataset_that_restores_nothing_stops_the_session(
    tmp_path: Path,
) -> None:
    """Restoring nothing would quietly redo, and pay for, every finished run (run 3, D61)."""
    repo, inputs = tmp_path / "repo", tmp_path / "input"
    work, scratch = tmp_path / "working", tmp_path / "scratch"
    files = {
        "docrag-eval/goldset.jsonl": '{"qid": "q1"}\n',
        "docrag-eval/chart_labels.json": "{}",
        "docrag-b-resume-run3/somewhere/else/runs.duckdb": "db",
    }
    for rel, text in files.items():
        (inputs / rel).parent.mkdir(parents=True, exist_ok=True)
        (inputs / rel).write_text(text, encoding="utf-8")
    cfg = load_remote_config()
    s = cfg.sessions["B"]
    s.steps, s.gpu, s.datasets, s.sources = [["config", "show"]], False, ["state", "eval"], []
    s.resume_runs, s.page_sources = [], {}
    with pytest.raises(RuntimeError, match="holds nothing to restore"):
        runner.main("B", cfg=cfg, input_root=inputs, work=work, repo=repo, scratch=scratch)
    get_settings.cache_clear()


def test_scratch_refuses_to_start_a_copy_that_cannot_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    usage = shutil.disk_usage(tmp_path)
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda p: usage._replace(free=10))
    with pytest.raises(RuntimeError, match="not enough disk"):
        runner.ensure_space(100, tmp_path / "scratch")


class FakeCLI:
    """Records Kaggle CLI calls; answers like the CLI would."""

    def __init__(self, existing: set[str]) -> None:
        self.calls: list[list[str]] = []
        self.existing = existing

    def __call__(self, args: list[str], timeout: float = 0) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        out, code = "", 0
        if args[:2] == ["datasets", "status"]:
            code = 0 if args[2] in self.existing else 1
            out = "ready" if code == 0 else "404"
        elif args[:2] in (["datasets", "create"], ["datasets", "version"]):
            folder = Path(args[args.index("-p") + 1])
            # the real CLI skips sub-folders unless told otherwise ("--dir-mode skip"): a dataset
            # of folders only is then never created, and nothing says so (docrag-e-resume,
            # 2026-12-11)
            if any(d.is_dir() for d in folder.iterdir()):
                mode = args[args.index("-r") + 1] if "-r" in args else "skip"
                assert mode in ("zip", "tar"), f"the CLI would skip the folders of {folder}"
            if args[1] == "create":
                self.existing.add(json.loads((folder / "dataset-metadata.json").read_text())["id"])
        elif args[:2] == ["kernels", "files"]:  # two pages, as CLI 2.2.x prints them
            if "--page-token" not in args:
                out = "Next Page Token = abc\n" + json.dumps(
                    [{"name": "summary.json", "totalBytes": 900}]
                )
            else:
                out = json.dumps([{"name": "a.png", "size": 906}])  # no usable size
        return subprocess.CompletedProcess(args, code, out, "")


def test_push_saves_without_running_and_stages_no_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", SECRET_VALUE)
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing={"someone/docrag-raw"})
    monkeypatch.setattr(kg, "run", fake)
    monkeypatch.setattr(kg, "pushed_commit", lambda: "b" * 40)
    rec = kg.push("0")
    assert rec["kernel"] == "someone/docrag-s0-layout" and rec["started"] is False
    push_call = next(c for c in fake.calls if c[:2] == ["kernels", "push"])
    assert (
        "--no-run" in push_call
        and push_call[push_call.index("--accelerator") + 1] == "NvidiaTeslaT4"
    )
    assert next(c for c in fake.calls if c[0] == "datasets" and c[1] != "status")[:2] == [
        "datasets",
        "create",
    ]
    staged = kg.staging_root()
    for f in staged.rglob("*"):
        if f.is_file():
            assert SECRET_VALUE not in f.read_text(encoding="utf-8", errors="ignore"), f
    meta = json.loads((staged / "sessions" / "0" / "kernel-metadata.json").read_text())
    assert meta["is_private"] and meta["enable_gpu"]
    env = json.loads((staged / "datasets" / "docrag-state" / "session_env.json").read_text())
    assert set(env) == {
        "DOCRAG_SPEND_CEILING_USD",
        "DOCRAG_SPEND_CEILING_BY_FAMILY_USD",
        "DOCRAG_DISPLAY_TZ",
    }

    kg.push("0", start=True)  # after the secrets are attached: runs, state dataset re-versioned
    last_push = [c for c in fake.calls if c[:2] == ["kernels", "push"]][-1]
    assert "--no-run" not in last_push
    assert any(c[:2] == ["datasets", "version"] for c in fake.calls)


def test_push_needs_the_raw_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    monkeypatch.setattr(kg, "run", FakeCLI(existing=set()))
    monkeypatch.setattr(kg, "pushed_commit", lambda: "b" * 40)
    with pytest.raises(kg.KaggleError, match="upload-raw"):
        kg.push("0")


def test_output_listing_and_summary_only_fetch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing=set())
    monkeypatch.setattr(kg, "run", fake)
    files = kg.list_outputs("0")
    assert files == [{"name": "summary.json", "bytes": 900}, {"name": "a.png", "bytes": None}]
    listing = [c for c in fake.calls if c[:2] == ["kernels", "files"]]
    assert listing[0][listing[0].index("--page-size") + 1] == "200"  # the CLI's maximum
    assert listing[1][listing[1].index("--page-token") + 1] == "abc"
    kg.fetch("0")
    call = next(c for c in fake.calls if c[:2] == ["kernels", "output"])
    pattern = call[call.index("--file-pattern") + 1]
    assert "summary\\.json" in pattern and "page_images" not in pattern
    kg.fetch("0", large=True)
    assert "--file-pattern" not in [c for c in fake.calls if c[:2] == ["kernels", "output"]][-1]


def _two_step_session() -> Any:
    return load_remote_config().session("E").model_copy(update={"steps": [["first"], ["second"]]})


def test_a_step_still_running_at_the_deadline_is_stopped_and_the_rest_skipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """E's steps never check the time budget themselves: the runner stops them, so the session
    ends before Kaggle's hard limit (which would lose the output)."""
    import os
    import sys
    import time

    script = "import time\nprint('working', flush=True)\ntime.sleep(60)\n"
    started: list[list[str]] = []

    def command(args: list[str]) -> list[str]:
        started.append(args)
        return [sys.executable, "-c", script]

    monkeypatch.setattr(runner, "step_command", command)
    monkeypatch.setattr(runner, "STOP_GRACE_S", 10.0)
    env = {**os.environ, "DOCRAG_DEADLINE_TS": str(time.time() + 2.0)}
    t0 = time.time()
    res = runner.run_steps(_two_step_session(), env, tmp_path / "logs")
    assert time.time() - t0 < 30
    assert [(r["step"], r["status"], r["exit_code"]) for r in res] == [
        ("docrag first", "stopped: time budget", 4)
    ]
    assert started == [["first"]]  # the second step never started
    assert "working" in (tmp_path / "logs" / "step01.log").read_text(encoding="utf-8")


def test_steps_are_skipped_once_the_deadline_has_passed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os
    import time

    monkeypatch.setattr(runner, "step_command", lambda args: pytest.fail("must not start"))
    env = {**os.environ, "DOCRAG_DEADLINE_TS": str(time.time() - 1)}
    res = runner.run_steps(_two_step_session(), env, tmp_path / "logs")
    assert [(r["status"], r["exit_code"]) for r in res] == [("skipped: time budget", 4)]


def test_steps_that_finish_in_time_are_not_touched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os
    import sys
    import time

    monkeypatch.setattr(
        runner, "step_command", lambda args: [sys.executable, "-c", "print('done')"]
    )
    env = {**os.environ, "DOCRAG_DEADLINE_TS": str(time.time() + 120)}
    res = runner.run_steps(_two_step_session(), env, tmp_path / "logs")
    assert [(r["status"], r["exit_code"]) for r in res] == [("ok", 0), ("ok", 0)]


def test_exit_codes_are_reported_honestly() -> None:
    assert runner.step_status(0, False) == "ok"
    assert runner.step_status(3, False) == "stopped: quota or billing"
    assert runner.step_status(2, True) == "stopped: spend ceiling"
    assert runner.step_status(2, False) == "failed"  # click usage errors also exit 2
    assert runner.step_status(1, False) == "failed"
    assert runner.step_status(5, False) == "finished: some runs failed"  # D60


def test_failed_runs_do_not_stop_the_later_steps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """ablate exits 5 when some runs failed and the others were saved (D60): the report still
    runs, and the session is not complete."""
    import os
    import sys

    codes = iter([5, 0])
    monkeypatch.setattr(
        runner,
        "step_command",
        lambda args: [sys.executable, "-c", f"raise SystemExit({next(codes)})"],
    )
    res = runner.run_steps(_two_step_session(), dict(os.environ), tmp_path / "logs")
    assert [(r["status"], r["exit_code"]) for r in res] == [
        ("finished: some runs failed", 5),
        ("ok", 0),
    ]


def test_review_fetch_downloads_only_the_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing=set())
    monkeypatch.setattr(kg, "run", fake)
    with pytest.raises(kg.KaggleError, match="no review pack"):
        kg.fetch("E", review=True)
    call = next(c for c in fake.calls if c[:2] == ["kernels", "output"])
    assert call[call.index("--file-pattern") + 1] == "^data/review_pack/"
    assert kg.load_remote_config().session("E").steps[-2:] == [["review-pack"], ["quota-plan"]]


def test_push_records_the_gpu_and_accepts_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing={"someone/docrag-raw"})
    monkeypatch.setattr(kg, "run", fake)
    monkeypatch.setattr(kg, "pushed_commit", lambda: "b" * 40)
    cfg = kg.load_remote_config()
    assert cfg.accelerator == "NvidiaTeslaT4" and cfg.fallback_accelerators
    assert kg.push("0", start=True)["accelerator"] == "NvidiaTeslaT4"
    other = cfg.fallback_accelerators[0]
    assert kg.push("0", start=True, accelerator=other)["accelerator"] == other
    pushed = [c for c in fake.calls if c[:2] == ["kernels", "push"]][-1]
    assert pushed[pushed.index("--accelerator") + 1] == other
    assert kg.push("E")["accelerator"] is None  # a CPU session asks for no GPU
    assert "--accelerator" not in [c for c in fake.calls if c[:2] == ["kernels", "push"]][-1]


def test_session_b_needs_the_eval_set_and_attaches_resume_only_when_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing={"someone/docrag-raw"})
    monkeypatch.setattr(kg, "run", fake)
    monkeypatch.setattr(kg, "pushed_commit", lambda: "b" * 40)
    with pytest.raises(kg.KaggleError, match="upload eval"):
        kg.push("B")
    fake.existing.add("someone/docrag-eval")
    kg.push("B")
    meta_path = kg.staging_root() / "sessions" / "B" / "kernel-metadata.json"
    meta = json.loads(meta_path.read_text())
    assert "someone/docrag-eval" in meta["dataset_sources"]
    assert "someone/docrag-b-resume-run3" not in meta["dataset_sources"]
    assert meta["kernel_sources"] == [
        "someone/docrag-sa-embed",
        "someone/docrag-sa2-colqwen",
        "someone/docrag-sa3-colqwen-float32",
    ]
    fake.existing.add("someone/docrag-b-resume")  # run 2's: no longer B's resume dataset
    with pytest.raises(kg.KaggleError, match="upload resume_run3"):
        kg.push("B", resume=True)
    fake.existing.add("someone/docrag-b-resume-run3")
    assert kg.push("B", resume=True)["resume"] is True
    meta = json.loads(meta_path.read_text())
    assert "someone/docrag-b-resume-run3" in meta["dataset_sources"]
    assert "someone/docrag-b-resume" not in meta["dataset_sources"]


def test_upload_eval_stages_only_the_goldset_and_the_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    ev = get_settings().eval_dir
    ev.mkdir(parents=True, exist_ok=True)
    for name, text in {
        "goldset.jsonl": '{"qid": "q1"}\n',
        "chart_labels.json": "{}",
        "candidates.jsonl": "{}\n",
    }.items():
        (ev / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(kg, "run", FakeCLI(existing=set()))
    rec = kg.upload("eval")
    assert rec["dataset"] == "someone/docrag-eval" and rec["files"] == 2
    staged = kg.staging_root() / "datasets" / "docrag-eval"
    assert sorted(p.name for p in staged.iterdir()) == [
        "chart_labels.json",
        "dataset-metadata.json",
        "goldset.jsonl",
    ]
    assert (kg.staging_root() / "datasets" / "docrag-eval.uploaded.json").exists()
    assert (ev / "candidates.jsonl").exists()  # local files are read, never moved
    with pytest.raises(FileNotFoundError, match="fetch B --large"):
        kg.upload("resume_run3")
    with pytest.raises(kg.KaggleError, match="cannot upload 'resume'"):
        kg.upload("resume")  # run 2's dataset is never versioned again (D63)


def test_a_session_that_needs_keys_is_never_started_from_the_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kaggle gives secrets only to runs started from the notebook editor (2026-12-10)."""
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing={"someone/docrag-raw"})
    monkeypatch.setattr(kg, "run", fake)
    monkeypatch.setattr(kg, "pushed_commit", lambda: "b" * 40)
    with pytest.raises(kg.KaggleError, match="Save & Run All"):
        kg.push("E", start=True)
    assert not any(c[:2] == ["kernels", "push"] for c in fake.calls)  # nothing was pushed
    assert kg.push("E")["started"] is False  # saving it is fine
    assert kg.push("A", start=True)["started"] is True  # A needs no keys


def test_a_prepared_notebook_leaves_out_missing_datasets_and_is_not_the_push(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from docrag.next_step import _remote_session

    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing={"someone/docrag-raw"})
    monkeypatch.setattr(kg, "run", fake)
    monkeypatch.setattr(kg, "pushed_commit", lambda: "b" * 40)
    with pytest.raises(kg.KaggleError, match="never runs"):
        kg.push("B", start=True, prepare=True)
    rec = kg.push("B", prepare=True)  # no eval set yet
    assert rec["prepared"] and rec["datasets_left_out"] == ["eval"] and not rec["started"]
    meta = json.loads((kg.staging_root() / "sessions" / "B" / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["someone/docrag-raw", "someone/docrag-state"]
    assert meta["enable_gpu"] and meta["enable_internet"]
    push_call = [c for c in fake.calls if c[:2] == ["kernels", "push"]][-1]
    assert "--no-run" in push_call and "NvidiaTeslaT4" in push_call
    assert not _remote_session("B")["pushed"]  # docrag next still asks for the real push


class _UnreadConsole:
    """A notebook console nobody reads any more: every write blocks (until released)."""

    def __init__(self) -> None:
        self.release = threading.Event()

    def write(self, text: str) -> int:
        self.release.wait()
        return len(text)

    def flush(self) -> None:
        pass


def test_a_console_nobody_reads_never_blocks_the_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Session E's first run hung 9.6 h inside print() once its console stopped being read:
    steps now run to the end, every line is in the step logs, console lines are dropped."""
    import os

    console = _UnreadConsole()
    monkeypatch.setattr(runner, "_echo", runner.Echo(stream=console, maxsize=5))
    code = "import sys\nfor i in range(3000): print('line', i, 'x' * 60)\n"
    monkeypatch.setattr(runner, "step_command", lambda args: [sys.executable, "-c", code])
    t0 = time.time()
    res = runner.run_steps(_two_step_session(), dict(os.environ), tmp_path / "logs")
    try:
        assert time.time() - t0 < 60
        assert [(r["status"], r["exit_code"]) for r in res] == [("ok", 0), ("ok", 0)]
        for log in ("step01.log", "step02.log"):  # > 200 KB each, far past a 64 KiB pipe
            lines = (tmp_path / "logs" / log).read_text(encoding="utf-8").splitlines()
            assert len(lines) == 3000 and lines[-1].startswith("line 2999")
        assert runner._echo is not None and runner._echo.dropped > 5000
    finally:
        console.release.set()


def test_the_deadline_still_stops_a_step_when_the_console_is_not_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    console = _UnreadConsole()
    monkeypatch.setattr(runner, "_echo", runner.Echo(stream=console, maxsize=5))
    code = "import time\nfor i in range(500): print('line', i)\ntime.sleep(60)\n"
    monkeypatch.setattr(runner, "step_command", lambda args: [sys.executable, "-c", code])
    monkeypatch.setattr(runner, "STOP_GRACE_S", 10.0)
    env = {**os.environ, "DOCRAG_DEADLINE_TS": str(time.time() + 2.0)}
    t0 = time.time()
    try:
        res = runner.run_steps(_two_step_session(), env, tmp_path / "logs")
        assert time.time() - t0 < 30
        assert [(r["status"], r["exit_code"]) for r in res] == [("stopped: time budget", 4)]
        # every line the step printed is logged (then, on Linux, its KeyboardInterrupt traceback)
        logged = (tmp_path / "logs" / "step01.log").read_text().splitlines()
        assert logged[:500] == [f"line {i}" for i in range(500)]
        assert not (tmp_path / "logs" / "step02.log").exists()
    finally:
        console.release.set()


def test_the_demo_session_is_minimal_and_its_output_stays_apart() -> None:
    """Session D (D66, D71, D72): base's text index, the screenshot (one answer call), the
    report redrawn from run 4's database and then the citation re-measure (no judge), one step
    per arm, pipeline_C last, in its own output; no other key."""
    cfg = load_remote_config()
    d = cfg.session("D")
    assert [a[0] for a in d.steps[:3]] == ["index", "demo-screenshot", "report"]
    demo = d.steps[1]
    assert demo[1] == "--install" and demo[2] == "--question"  # goldset c0216 (D69)
    assert demo[3].startswith("In Microsoft's fiscal 2025 Form 10-K: What is the total")
    # the re-measure after the screenshot: one step per arm; the two extra indexes keyless and
    # allowed to fail (exit 5), so one arm's failure never costs another arm its result
    assert d.steps[3:] == [
        ["cite-remeasure", "--arm", "base"],
        ["cite-remeasure", "--arm", "top_k_12"],
        ["index", "--arm", "naive_baseline", "--keep-going"],
        ["cite-remeasure", "--arm", "naive_baseline"],
        ["index", "--arm", "pipeline_C", "--keep-going"],
        ["cite-remeasure", "--arm", "pipeline_C"],
    ]
    assert [a[2] for a in d.steps if a[0] == "cite-remeasure"] == list(cr.REMEASURE_ARMS)
    assert runner.RUNS_FAILED_CODE == EXIT_CODE_RUNS_FAILED  # "not a stop" in the runner
    # the corpus and cache (A3, with A2's and A's inside); A's ColSmol page report for
    # pipeline_C's page index; run 4's results database (B)
    assert d.sources == ["A", "A2", "A3", "B"]
    assert runner.carried_sources(cfg, d) == {"A": "A2", "A2": "A3"}  # copied in once
    assert d.page_sources == {"colsmol-256m": "A"}
    assert d.required_secrets == ["MISTRAL_API_KEY"] and d.gpu and d.scratch
    assert d.resume_dataset is None and not d.resume_runs and d.completes is None
    assert d.datasets == ["raw", "state", "eval"]  # eval: the goldset for the re-measure (D71)
    assert "index" in runner.KEYLESS_COMMANDS  # the index steps get no key
    assert {"results/demo/demo.png", "results/demo/demo.json"} <= set(d.summary_files)
    assert {f"results/tables/citation_remeasure{x}" for x in (".md", ".json")} | {
        f"results/tables/citation_remeasure_{arm}{x}"
        for arm in cr.REMEASURE_ARMS
        for x in (".json", "_answers.jsonl")
    } <= set(d.summary_files)
    assert d.time_budget_hours is not None and d.time_budget_hours <= 3.0


def test_editor_steps_end_with_the_editors_power_button() -> None:
    """The owner stops the editor's draft session inside the editor, never through Active
    Events (the batch run must go on)."""
    steps = kg.editor_steps(load_remote_config(), "D")
    assert "power button inside the editor" in steps and "Active Events" not in steps
    assert "MISTRAL_API_KEY" in steps and "Save & Run All" in steps
    # only the session's own secret is asked for (D73)
    assert "make sure MISTRAL_API_KEY is ticked (GEMINI_API_KEY, DOCRAG_EDGAR_USER_AGENT not" in (
        steps
    )
    b = kg.editor_steps(load_remote_config(), "B")
    assert "make sure MISTRAL_API_KEY, GEMINI_API_KEY are ticked (DOCRAG_EDGAR_USER_AGENT" in b


def test_every_step_draws_with_agg_whatever_the_notebook_exports(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Kaggle's notebook exports MPLBACKEND=module://matplotlib_inline.backend_inline, which
    made run 4's report step fail at `import matplotlib` (D66)."""
    import os

    code = "import os; print('backend', os.environ.get('MPLBACKEND'))"
    monkeypatch.setattr(runner, "step_command", lambda args: [sys.executable, "-c", code])
    env = {**os.environ, "MPLBACKEND": "module://matplotlib_inline.backend_inline"}
    res = runner.run_steps(_two_step_session(), env, tmp_path / "logs")
    assert [r["status"] for r in res] == ["ok", "ok"]
    assert "backend Agg" in (tmp_path / "logs" / "step01.log").read_text(encoding="utf-8")

"""Rerunning a stopped or cancelled Session E from what it left (dataset docrag-e-resume).

* ``fetch E --partial`` downloads only the cache, parsed filings, ledgers and logs, and merges
  the run's spend into the laptop's ledger even without a ``ledgers.json``;
* ``upload e_resume`` stages the content cache and the complete parsed filings only (never a
  filing cut off mid-write, never the ledgers);
* ``push E --resume`` attaches it; a session without a resume dataset refuses ``--resume``;
* the runner puts the cache and filings back where the steps read them, writable.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import diskcache
import pytest

from docrag.config import get_settings
from docrag.remote import kaggle as kg
from docrag.remote import runner
from docrag.remote.sessions import load_remote_config
from docrag.schemas import ParsedDocument, Usage
from docrag.utils.cost import SpendTracker, get_tracker
from tests.test_remote import FakeCLI

E_ORIGIN = "kaggle-E-20261210-203604"


def _left_by_e(root: Path, parsed_doc: ParsedDocument) -> None:
    """What a cancelled Session E leaves in its output: cache, ledgers, parsed filings."""
    content = diskcache.Cache(str(root / "data/cache/content"))
    for k in ("table_summary:a1", "table_summary:a2", "chart_vlm:b1", "candidates:c1"):
        content.set(k, {"text": k})
    content.close()
    spend = SpendTracker(
        ledger_dir=root / "data/cache/spend",
        ceiling_usd=100,
        family_ceilings_usd={},
        origin=E_ORIGIN,
    )
    spend.record(Usage(cost_usd=0.73, model="mistral-small-2603"), family="mistral")
    spend.record(Usage(cost_usd=0.70, model="gemini-3.8-flash"), family="google")
    spend._cache.close()
    parsed = root / "data/processed/parsed"
    for sig, name, text in [
        ("0d079de408d86587", "DOCA_2024.json", parsed_doc.model_dump_json()),
        ("0d079de408d86587", "DOCB_2024.json", parsed_doc.model_dump_json()[:200]),  # cut off
        ("0d079de408d86587", "ingest_report.json", "{}"),
        ("0d079de408d86587-stub", "DOCA_2024.json", parsed_doc.model_dump_json()),
        ("5c3a9e0b11aa2f40", "DOCA_2024.json", parsed_doc.model_dump_json()),  # naive baseline
    ]:
        (parsed / sig).mkdir(parents=True, exist_ok=True)
        (parsed / sig / name).write_text(text, encoding="utf-8")
    (root / "results/logs").mkdir(parents=True)
    (root / "results/logs/session-E.log").write_text("step 3 of 6", encoding="utf-8")


class OutputCLI(FakeCLI):
    """``kernels output`` copies a fake output tree (all of it: the CLI filters, not us)."""

    def __init__(self, existing: set[str], tree: Path) -> None:
        super().__init__(existing)
        self.tree = tree

    def __call__(self, args: list[str], timeout: float = 0) -> subprocess.CompletedProcess[str]:
        if args[:2] == ["kernels", "output"]:
            self.calls.append(args)
            import shutil

            shutil.copytree(self.tree, Path(args[args.index("-p") + 1]), dirs_exist_ok=True)
            return subprocess.CompletedProcess(args, 0, "", "")
        return super().__call__(args, timeout)


def test_partial_fetch_merges_the_spend_and_stages_only_what_a_rerun_needs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parsed_doc: ParsedDocument
) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    tree = tmp_path / "e-output"
    _left_by_e(tree, parsed_doc)
    fake = OutputCLI(existing=set(), tree=tree)
    monkeypatch.setattr(kg, "run", fake)

    before = get_tracker().total_usd
    res = kg.fetch("E", partial=True, version=4)
    call = next(c for c in fake.calls if c[:2] == ["kernels", "output"])
    assert call[2] == "someone/docrag-se-enrich/4"  # the cancelled version, not the latest
    assert call[call.index("--file-pattern") + 1] == kg.PARTIAL_PATTERN
    # a cancelled run wrote no ledgers.json: its spend is read from its ledger and merged
    assert res["ledgers"]["from"] == E_ORIGIN
    assert get_tracker().total_usd == pytest.approx(before + 1.43)
    assert res["summary"] is None
    assert res["partial"]["cache_entries"] == {"candidates": 1, "chart_vlm": 1, "table_summary": 2}
    assert res["partial"]["parsed"]["0d079de408d86587"] == 2
    assert res["partial"]["summary"] is False

    rec = kg.upload("e_resume")
    assert rec["dataset"] == "someone/docrag-e-resume" and rec["action"] == "created (private)"
    staged = kg.staging_root() / "datasets" / "docrag-e-resume"
    files = sorted(p.relative_to(staged).as_posix() for p in staged.rglob("*") if p.is_file())
    assert "processed/parsed/0d079de408d86587/DOCA_2024.json" in files
    assert "processed/parsed/5c3a9e0b11aa2f40/DOCA_2024.json" in files
    assert not [f for f in files if "DOCB" in f or "-stub" in f or "ingest_report" in f]
    assert not [f for f in files if f.startswith(("cache/spend", "cache/usage"))]
    assert "cache/content/cache.db" in files


def test_upload_e_resume_needs_the_partial_fetch_first(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    monkeypatch.setattr(kg, "run", FakeCLI(existing=set()))
    with pytest.raises(FileNotFoundError, match="fetch E --partial"):
        kg.upload("e_resume")


def test_push_e_resume_attaches_the_e_resume_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_KAGGLE_USERNAME", "someone")
    get_settings.cache_clear()
    fake = FakeCLI(existing={"someone/docrag-raw"})
    monkeypatch.setattr(kg, "run", fake)
    monkeypatch.setattr(kg, "pushed_commit", lambda: "c" * 40)
    with pytest.raises(kg.KaggleError, match="upload e_resume"):
        kg.push("E", resume=True)
    fake.existing.add("someone/docrag-e-resume")
    assert kg.push("E", resume=True)["resume"] is True
    meta = json.loads((kg.staging_root() / "sessions" / "E" / "kernel-metadata.json").read_text())
    assert "someone/docrag-e-resume" in meta["dataset_sources"]
    assert "someone/docrag-b-resume" not in meta["dataset_sources"]
    kg.push("E")
    meta = json.loads((kg.staging_root() / "sessions" / "E" / "kernel-metadata.json").read_text())
    assert "someone/docrag-e-resume" not in meta["dataset_sources"]
    with pytest.raises(kg.KaggleError, match="no resume dataset"):
        kg.push("A", resume=True)


def test_the_runner_restores_e_cache_and_filings_writable(
    tmp_path: Path, parsed_doc: ParsedDocument
) -> None:
    repo, inputs, work = tmp_path / "repo", tmp_path / "input", tmp_path / "working"
    files = {
        "docrag-s0-layout/summary.json": "{}",
        "docrag-s0-layout/data/cache/content/cache.db": "session 0",
        "docrag-s0-layout/data/cache/content/cache.db-wal": "stale",
        "docrag-s0-layout/data/processed/layout/a1/DOCA_2024.json": "{}",
        "docrag-e-resume/cache/content/cache.db": "session E",
        "docrag-e-resume/cache/content/cache.db-wal": "E's last writes",
        "docrag-e-resume/processed/parsed/0d079de408d86587/DOCA_2024.json": "{}",
    }
    for rel, text in files.items():
        (inputs / rel).parent.mkdir(parents=True, exist_ok=True)
        (inputs / rel).write_text(text, encoding="utf-8")
    read_only = inputs / "docrag-e-resume/cache/content/cache.db"
    os.chmod(read_only, stat.S_IREAD)  # /kaggle/input is read-only
    cfg = load_remote_config()
    s = cfg.sessions["E"]
    s.steps, s.datasets = [["config", "show"]], ["state"]
    try:
        summary = runner.main("E", cfg=cfg, input_root=inputs, work=work, repo=repo)
    finally:
        os.chmod(read_only, stat.S_IREAD | stat.S_IWRITE)
        get_settings.cache_clear()

    assert summary["complete"]
    content = work / "data/cache/content"
    assert (content / "cache.db").read_text() == "session E"  # replaced, not merged
    assert (content / "cache.db-wal").read_text() == "E's last writes"
    assert os.access(content / "cache.db", os.W_OK)
    assert (work / "data/processed/parsed/0d079de408d86587/DOCA_2024.json").exists()
    assert (work / "data/processed/layout/a1/DOCA_2024.json").exists()  # sources still copied
    assert summary["resumed_cache"] == {"cache_files": 2, "parsed_files": 1}

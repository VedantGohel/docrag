"""Page-index runs in a child process of their own (PROGRESS.md D63): they go first, an OS kill
of the child is one FAILED run (recorded, the sweep goes on), a stop in the child stops the
sweep, and each run's metadata records the process's peak memory and the cache hits/misses."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import yaml

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.eval import isolation, results_db
from docrag.eval.report import build_report
from docrag.eval.runner import SweepRunsFailed, run_ablations
from docrag.ingest.pipeline import ingest_corpus
from docrag.utils.cost import SpendCeilingExceeded
from tests.test_integration import corpus  # noqa: F401  (fixture re-export)

pytestmark = pytest.mark.integration


def _base(tmp_path: Path, manifest: Path, gold: Path) -> Path:
    data = load_config(DEFAULT_BASE_CONFIG).model_dump(mode="json")
    data["corpus"]["manifest"] = manifest.as_posix()
    data["eval"]["goldset"] = gold.as_posix()
    data["ingest"].update(parser="pymupdf_text", dpi=72)
    data["chunking"].update(strategy="fixed", chunk_tokens=96, overlap_tokens=16)
    data["vision"]["image_max_side"] = 512
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    ingest_corpus(load_config(base, inline={"run.arm_kind": "base"}), stub=True)
    return base


def test_page_index_runs_go_first_and_only_they_are_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = ["base", "pipeline_B", "top_k_3", "pipeline_C", "vision_colqwen", "reranker_off"]
    cfgs = [
        (load_config(DEFAULT_BASE_CONFIG, inline={"run.name": n, "pipeline": p}), n)
        for n, p in zip(names, ["A", "B", "A", "C", "B", "A"], strict=True)
    ]
    assert [n for _, n in isolation.sweep_order(cfgs)] == [
        "pipeline_B",
        "pipeline_C",
        "vision_colqwen",
        "base",
        "top_k_3",
        "reranker_off",
    ]
    b, a = cfgs[1][0], cfgs[0][0]
    assert isolation.needs_isolation(b) and not isolation.needs_isolation(a)
    assert not isolation.needs_isolation(b, stub=True)  # stub runs stay in-process ...
    monkeypatch.setenv(isolation.ISOLATE_ENV, "1")
    assert isolation.needs_isolation(b, stub=True)  # ... unless asked (these tests)
    monkeypatch.setenv(isolation.ISOLATE_ENV, "0")
    assert not isolation.needs_isolation(b)


def test_a_page_index_run_succeeds_in_its_own_process(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _base(tmp_path, *corpus)
    monkeypatch.setenv(isolation.ISOLATE_ENV, "1")
    out = run_ablations(base, only=["pipeline_B", "top_k_3"], stub=True)
    assert [s.run_name for s in out] == ["pipeline_B", "top_k_3"]  # page-index run first
    meta = results_db.fetch_run_meta()
    child, inproc = meta[out[0].run_hash], meta[out[1].run_hash]
    assert child["process"] == "child" and child["exit_code"] == 0
    assert inproc["process"] == "sweep"
    for m in (child, inproc):
        assert set(m["cache"]) == {"hits", "misses", "by_namespace"}
        assert m["cache"]["hits"] + m["cache"]["misses"] > 0
    if os.name == "posix":
        assert child["peak_rss_mb"] > 0 and child["children_max_rss_mb"] >= child["peak_rss_mb"]
    runs = get_settings().results_dir / "runs"
    doc = json.loads(next(runs.glob(f"{out[0].run_hash}_*.json")).read_text(encoding="utf-8"))
    assert doc["summary"]["run_meta"]["process"] == "child"
    build_report(with_figures=False, include_stub=True)
    table = (get_settings().results_dir / "tables" / "run_processes.md").read_text("utf-8")
    assert "| pipeline_B " in table and "| child " in table and "| sweep " in table


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is POSIX (CI runs on Linux)")
def test_an_os_kill_of_the_child_is_a_failed_run_and_the_sweep_goes_on(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _base(tmp_path, *corpus)
    monkeypatch.setenv(isolation.ISOLATE_ENV, "1")
    kill = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
    monkeypatch.setattr(isolation, "child_command", lambda p: [sys.executable, "-c", kill])
    with pytest.raises(SweepRunsFailed) as e:
        run_ablations(base, only=["pipeline_B", "top_k_3"], stub=True)
    assert [n for n, _ in e.value.failed] == ["pipeline_B"]
    assert "signal 9" in e.value.failed[0][1] and e.value.finished == 1  # top_k_3 still ran
    rec_path = next((get_settings().results_dir / "runs" / "failed").glob("*_pipeline_B.json"))
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["status"] == "FAILED" and rec["signal"] == 9 and rec["exit_code"] == -9
    assert rec["peak_rss_mb"] is not None
    assert {r["run_name"] for r in results_db.fetch_runs()} == {"top_k_3"}
    build_report(with_figures=False, include_stub=True)
    table = (get_settings().results_dir / "tables" / "run_processes.md").read_text("utf-8")
    assert "FAILED: the child process was killed by signal 9" in table


def test_a_spend_ceiling_stop_in_the_child_stops_the_sweep(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _base(tmp_path, *corpus)
    monkeypatch.setenv(isolation.ISOLATE_ENV, "1")
    stop = (
        "import json, sys; p = json.load(open(sys.argv[1]));"
        "json.dump({'status': 'stop', 'stop_kind': 'SpendCeilingExceeded',"
        " 'message': 'mistral ceiling'}, open(p['result'], 'w')); sys.exit(2)"
    )
    monkeypatch.setattr(isolation, "child_command", lambda p: [sys.executable, "-c", stop, str(p)])
    with pytest.raises(SpendCeilingExceeded, match="mistral ceiling"):
        run_ablations(base, only=["pipeline_B", "top_k_3"], stub=True)
    assert results_db.fetch_runs() == []  # nothing after the stop ran

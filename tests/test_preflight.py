"""Run 4's setup (PROGRESS.md D63): Session B declares where each page embedder's vectors come
from, resumes from exactly run 3's 11 runs, runs its index and pre-flight steps without API
keys, and the pre-flight's comparisons (page search vs embedded Qdrant, base retrieval vs the
official run) fail on any difference."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pytest
import yaml

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.eval import preflight
from docrag.index import vision_index
from docrag.index.page_file import PageFile, PageFileWriter
from docrag.remote import runner
from docrag.remote.sessions import load_remote_config
from docrag.schemas import GoldRecord
from tests.test_integration import corpus  # noqa: F401  (fixture re-export)
from tests.test_run_ids import RUN3_SAVED

RNG = np.random.default_rng(7)
COLSMOL = {
    "embedder": "colsmol-256m",
    "hf_id": "vidore/colSmol-256M",
    "dtype": "float32",
    "namespace": "vemb:vidore/colSmol-256M",
    "pages": 6344,
}
COLQWEN = {
    "embedder": "colqwen2.5",
    "hf_id": "vidore/colqwen2.5-v0.2",
    "dtype": "float32",
    "namespace": "vemb:vidore/colqwen2.5-v0.2",
    "pages": 6344,
    "cpu_float32_fallback": {"pages": 0, "limit": 40, "seconds": 0, "list": []},
}


# ---------------------------------------------------------------------------------------
# Session B's config and the runner's checks
# ---------------------------------------------------------------------------------------


def test_session_b_is_set_up_for_run_4() -> None:
    cfg = load_remote_config()
    b = cfg.sessions["B"]
    assert b.page_sources == {"colsmol-256m": "A", "colqwen2.5": "A3"}
    assert sorted(b.resume_runs) == sorted(RUN3_SAVED.values())
    assert [s[0] for s in b.steps] == ["index", "preflight", "ablate", "report", "demo-screenshot"]
    assert b.resume_dataset == "resume_run3"
    assert cfg.datasets["resume_run3"].slug == "docrag-b-resume-run3"
    assert cfg.datasets["resume"].slug == "docrag-b-resume"  # run 2's, kept as it is
    assert "results/parity/preflight.json" in b.summary_files


def test_constants_agree_across_modules() -> None:
    assert runner.PREFLIGHT_FAIL_CODE == preflight.PREFLIGHT_FAIL_CODE == 6
    assert runner.PAGE_SOURCES_ENV == vision_index.PAGE_SOURCES_ENV
    assert runner.RESUME_RUNS_ENV == preflight.RESUME_RUNS_ENV
    assert runner.step_status(6, False) == "stopped: pre-flight check failed"


def test_index_and_preflight_run_without_api_keys() -> None:
    env = {"MISTRAL_API_KEY": "m", "GEMINI_API_KEY": "g", "DOCRAG_DATA_DIR": "/d", "PATH": "p"}
    for step in (["index", "--all-arms"], ["preflight"]):
        got = runner.step_env(step, env)
        assert "MISTRAL_API_KEY" not in got and "GEMINI_API_KEY" not in got
        assert got["DOCRAG_DATA_DIR"] == "/d" and got["PATH"] == "p"
    assert runner.step_env(["ablate", "--workers", "8"], env) == env


def _write(root: Path, files: dict[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")


def _results_db(folder: Path, hashes: list[str], files: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(folder / "runs.duckdb"))
    con.execute("CREATE TABLE runs (run_hash VARCHAR, run_name VARCHAR)")
    for h in hashes:
        con.execute("INSERT INTO runs VALUES (?, ?)", [h, "x"])
    con.close()
    if files:
        (folder / "runs").mkdir(exist_ok=True)
        for h in hashes:
            (folder / "runs" / f"{h}_x.json").write_text("{}", encoding="utf-8")


def test_restored_runs_must_be_exactly_the_expected_ones(tmp_path: Path) -> None:
    ids = sorted(RUN3_SAVED.values())
    _results_db(tmp_path / "ok", ids)
    assert runner.check_restored_runs(tmp_path / "ok", ids) == ids
    _results_db(tmp_path / "short", ids[:-1])
    with pytest.raises(RuntimeError, match="expected 11 runs; missing"):
        runner.check_restored_runs(tmp_path / "short", ids)
    _results_db(tmp_path / "more", [*ids, "ffffffffffffffff"])
    with pytest.raises(RuntimeError, match="unexpected \\['ffffffffffffffff'\\]"):
        runner.check_restored_runs(tmp_path / "more", ids)
    _results_db(tmp_path / "nofiles", ids, files=False)
    with pytest.raises(RuntimeError, match="no per-run file"):
        runner.check_restored_runs(tmp_path / "nofiles", ids)
    assert preflight.restored_runs(tmp_path / "ok" / "runs.duckdb") == ids


def _sources(tmp_path: Path, colqwen: dict[str, object]) -> dict[str, Path]:
    a, a3 = tmp_path / "a", tmp_path / "a3"
    _write(
        a,
        {
            "summary.json": json.dumps({"slug": "docrag-sa-embed", "origin": "kaggle-A-1"}),
            "results/tables/embed_pages_colsmol-256m.json": json.dumps(COLSMOL),
        },
    )
    _write(
        a3,
        {
            "summary.json": json.dumps({"slug": "docrag-sa3-colqwen32", "origin": "kaggle-A3-1"}),
            "results/tables/embed_pages_colqwen2.5.json": json.dumps(colqwen),
            "data/cache/content/cache.db": "vectors",
        },
    )
    return {"A": a, "A3": a3}


def test_page_sources_are_read_from_each_sessions_own_report(tmp_path: Path) -> None:
    s = load_remote_config().sessions["B"]
    path, out = runner.declare_page_sources(s, _sources(tmp_path, COLQWEN), tmp_path / "data")
    assert json.loads(path.read_text(encoding="utf-8")) == out
    assert out["colsmol-256m"]["session"] == "A" and out["colqwen2.5"]["session"] == "A3"
    assert out["colqwen2.5"]["origin"] == "kaggle-A3-1"
    assert len(out["colqwen2.5"]["report_sha256"]) == 64
    bad = {
        "dtype": {**COLQWEN, "dtype": "float16"},
        "half-precision namespace": {**COLQWEN, "namespace": COLQWEN["namespace"] + "@float16"},
        "on the CPU": {**COLQWEN, "cpu_float32_fallback": {"pages": 1}},
        "the report is for": {**COLQWEN, "embedder": "colsmol-256m"},
    }
    for why, rep in bad.items():
        with pytest.raises(RuntimeError, match=why):
            runner.declare_page_sources(s, _sources(tmp_path / why, rep), tmp_path / "data")
    with pytest.raises(FileNotFoundError, match="not mounted"):
        runner.declare_page_sources(s, {"A": tmp_path / "a"}, tmp_path / "data")


def test_session_b_run_4_starts_only_from_run_3s_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(runner.PAGE_SOURCES_ENV, "")  # restored after the test
    monkeypatch.setenv(runner.RESUME_RUNS_ENV, "")
    ids = sorted(RUN3_SAVED.values())
    for case, restored in (("ok", ids), ("wrong", ids[:10])):
        repo, inputs = tmp_path / case / "repo", tmp_path / case / "input"
        work, scratch = tmp_path / case / "working", tmp_path / case / "scratch"
        src = _sources(tmp_path / case / "src", COLQWEN)
        for slug, folder in (
            ("docrag-sa-embed", src["A"]),
            ("docrag-sa3-colqwen-float32", src["A3"]),
        ):
            _write(
                inputs / slug,
                {
                    p.relative_to(folder).as_posix(): p.read_text("utf-8")
                    for p in folder.rglob("*")
                    if p.is_file()
                },
            )
        _write(inputs / "docrag-sa2-colqwen", {"summary.json": "{}"})
        _write(
            inputs / "docrag-eval", {"goldset.jsonl": '{"qid": "q1"}\n', "chart_labels.json": "{}"}
        )
        _results_db(inputs / "docrag-b-resume-run3", restored)  # top level, as Kaggle unpacks it
        cfg = load_remote_config()
        s = cfg.sessions["B"]
        s.steps, s.gpu, s.datasets = [["config", "show"]], False, ["state", "eval"]
        if case == "wrong":
            with pytest.raises(RuntimeError, match="not the expected ones"):
                runner.main("B", cfg=cfg, input_root=inputs, work=work, repo=repo, scratch=scratch)
            assert not (work / "summary.json").exists()  # stopped before any step
        else:
            summary = runner.main(
                "B", cfg=cfg, input_root=inputs, work=work, repo=repo, scratch=scratch
            )
            assert summary["resumed_runs"] == ids
            assert set(summary["page_sources"]) == {"colsmol-256m", "colqwen2.5"}
            assert summary["page_sources"]["colqwen2.5"]["session"] == "A3"
            declared = scratch / "data" / "page_sources.json"
            assert declared.exists()
        get_settings.cache_clear()


# ---------------------------------------------------------------------------------------
# The pre-flight's comparisons
# ---------------------------------------------------------------------------------------


def _gold(qid: str, doc: str) -> GoldRecord:
    return GoldRecord(
        qid=qid,
        question=f"q {qid}",
        answer="a",
        answer_type="string",
        category="text_lookup",
        gold_doc_id=doc,
    )


def test_parity_filings_and_questions_are_picked_deterministically() -> None:
    gold = [
        _gold("c3", "B_2024"),
        _gold("c1", "A_2024"),
        _gold("c2", "B_2024"),
        _gold("c4", "C_2024"),
        _gold("c5", "A_2024"),
        _gold("c6", "Z_2024"),
    ]
    docs = preflight.pick_docs(gold, {"A_2024", "B_2024", "C_2024"}, 2)
    assert docs == ["A_2024", "B_2024"]  # 2 questions each; Z is not in the index
    qs = preflight.pick_questions(gold, docs, 5)
    assert [g.qid for g in qs] == ["c1", "c2", "c3", "c5", "c4"]


def test_cache_entries_are_counted_per_namespace() -> None:
    keys = [
        "answer:" + "a" * 64,
        "vemb:vidore/colSmol-256M:" + "b" * 64,
        "vemb:vidore/colSmol-256M:" + "c" * 64,
        "judge:" + "d" * 64,
    ]
    assert preflight.cache_namespaces(keys) == {
        "answer": 1,
        "judge": 1,
        "vemb:vidore/colSmol-256M": 2,
    }


def test_retrieval_comparison_fails_on_any_difference() -> None:
    saved = {"q1": ["a", "b"], "q2": ["c"]}
    assert preflight.compare_retrieval(saved, {"q1": ["a", "b"], "q2": ["c"]})["ok"]
    swapped = preflight.compare_retrieval(saved, {"q1": ["b", "a"], "q2": ["c"]})
    assert not swapped["ok"] and swapped["differ"] == ["q1"]
    assert not preflight.compare_retrieval(saved, {"q1": ["a", "b"]})["ok"]  # q2 missing
    assert not preflight.compare_retrieval({}, {})["ok"]


def _pages(n: int, dim: int) -> list[np.ndarray]:
    out = []
    for _ in range(n):
        mv = RNG.normal(size=(int(RNG.integers(3, 30)), dim)) * RNG.uniform(0.1, 9.0)
        out.append(mv.astype(np.float32))
    out[5] = out[2].copy()  # an exact tie, as two pages with the same image
    return out


def _page_file(tmp: Path, pages: list[np.ndarray], dim: int) -> PageFile:
    w = PageFileWriter(tmp, dim)
    for mv in pages:
        w.add(mv)
    w.finish({})
    return PageFile(tmp)


def test_page_search_matches_embedded_qdrant_on_a_subset(tmp_path: Path) -> None:
    dim = 16
    pages = _pages(24, dim)
    pf = _page_file(tmp_path / "pf", pages, dim)
    ids = [f"D_2024:p{i}" for i in range(len(pages))]
    positions = [*range(0, 24, 2), 5]  # a subset with both tied pages
    queries = [
        RNG.normal(size=(int(RNG.integers(4, 12)), dim)).astype(np.float32) for _ in range(6)
    ] + [pages[2][:3] * 3.0]
    items = [(ids[i], "D_2024", i, pages[i]) for i in positions]
    (tmp_path / "q").mkdir()
    res = preflight.compare_page_search(items, pf, positions, ids, queries, tmp_path / "q", k=10)
    assert res["ok"], res
    assert res["same_top_k_ids"] == len(queries) and res["max_score_diff"] < 1e-5
    top = res["rows"][-1]["page_file_top"]
    assert [c for c, _ in top[:2]] == ["D_2024:p2", "D_2024:p5"]  # tie: page order


def test_page_search_parity_catches_different_vectors(tmp_path: Path) -> None:
    dim = 16
    pages = _pages(12, dim)
    other = [mv + RNG.normal(scale=0.5, size=mv.shape).astype(np.float32) for mv in pages]
    pf = _page_file(tmp_path / "pf", other, dim)  # built from other vectors than Qdrant gets
    ids = [f"D_2024:p{i}" for i in range(len(pages))]
    positions = list(range(12))
    queries = [RNG.normal(size=(6, dim)).astype(np.float32) for _ in range(5)]
    items = [(ids[i], "D_2024", i, pages[i]) for i in positions]
    (tmp_path / "q").mkdir()
    res = preflight.compare_page_search(items, pf, positions, ids, queries, tmp_path / "q")
    assert not res["ok"] and res["max_score_diff"] > 1e-4


# ---------------------------------------------------------------------------------------
# The memory smoke runs in a process of its own
# ---------------------------------------------------------------------------------------


@pytest.mark.integration
def test_memory_smoke_opens_a_page_file_in_a_fresh_process(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    from docrag.eval.runner import ensure_indexes
    from docrag.ingest.pipeline import ingest_corpus

    manifest, gold = corpus
    data = load_config(DEFAULT_BASE_CONFIG).model_dump(mode="json")
    data["corpus"]["manifest"] = manifest.as_posix()
    data["eval"]["goldset"] = gold.as_posix()
    data["ingest"].update(parser="pymupdf_text", dpi=72)
    data["vision"]["image_max_side"] = 512
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    ingest_corpus(load_config(base, inline={"run.arm_kind": "base"}), stub=True)
    ensure_indexes(preflight.arm_config(base, "pipeline_B"), stub=True)
    res = preflight.memory_smoke(base, ["pipeline_B"], stub=True)
    rec = res["arms"]["pipeline_B"]
    assert res["ok"] and rec["ok"], res
    assert (
        rec["queries"] > 0 and rec["pages"] > 0 and len(rec["seconds_per_query"]) == rec["queries"]
    )
    assert (preflight.parity_dir() / "memory_smoke_pipeline_B.json").exists()

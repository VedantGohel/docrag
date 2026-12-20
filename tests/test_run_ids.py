"""Every run of the sweep keeps its run ID (PROGRESS.md D63).

Session B run 3 (commit e61a6a7) saved 11 of the 26 runs; run 4 resumes from them and does the
other 15. A run whose ID changed would be redone (and paid for) or, worse, an official run and
its rerun would both be reported. The 11 IDs are the ones in run 3's runs.duckdb; the other 15
are the full IDs of run 3's plan table (its log shows the first 14 characters of each).
"""

from __future__ import annotations

from docrag.config import REPO_ROOT, load_config
from docrag.eval.runner import list_ablation_files

BASE = REPO_ROOT / "configs" / "base.yaml"

# saved by Session B run 3 (results/runs.duckdb of the run-3 output)
RUN3_SAVED = {
    "base": "8bb6ece876939dac",
    "chart_caption": "cafe0c649ab8d142",
    "chart_none": "0093f6a12e1ab6f3",
    "chart_vlm_table_summary": "bf7005842b602c79",
    "chunking_fixed": "8b21c6a741795a4c",
    "chunking_parent": "0fd31c85f31bf840",
    "chunking_semantic": "73cf8bba8fcee7ec",
    "embedder_bge_small": "4c38d754e5bce3fb",
    "embedder_e5_base": "eb2c7a4d8017b6cc",
    "generator_alt": "faab79ee8e3ca600",
    "naive_baseline": "02bfcf5506620c97",
}
# not saved by run 3; run 4 does these (run 3's plan table showed the first 14 characters)
RUN4_TODO = {
    "pipeline_B": "fc26803128c0be75",
    "pipeline_C": "304e44739d48edfd",
    "qt_hyde": "b0e434846b180428",
    "qt_multi_query": "a9ea0d47c5a573a7",
    "qt_rewrite": "24bac5b65e33954d",
    "reranker_off": "5b59c471f74e2fe7",
    "retrieval_dense": "badd5d009da5e93d",
    "retrieval_sparse": "1b54bb4e5c2dde36",
    "table_repr_html": "acf7551b3cf7fd42",
    "table_repr_linearized": "1909ee5860334982",
    "table_repr_markdown": "2a6f0ad967988304",
    "top_k_12": "69f1d41182b637c2",
    "top_k_3": "c87be7799345257b",
    "top_k_8": "6a602efa11f9eb1b",
    "vision_colqwen": "32ffd5730c1cc2fe",
}


def _hashes() -> dict[str, str]:
    out = {"base": load_config(BASE, inline={"run.arm_kind": "base"}).run_hash()}
    for f in list_ablation_files():
        cfg = load_config(BASE, [f], {})
        out[cfg.run.name] = cfg.run_hash()
    return out


def test_run3_saved_runs_keep_their_ids() -> None:
    got = _hashes()
    assert {name: got.get(name) for name in RUN3_SAVED} == RUN3_SAVED


def test_remaining_runs_match_run3_plan() -> None:
    got = _hashes()
    assert {name: got.get(name) for name in RUN4_TODO} == RUN4_TODO
    for name, h in RUN4_TODO.items():  # what run 3's log showed
        assert got[name][:14] == h[:14]


def test_sweep_has_26_runs() -> None:
    assert set(_hashes()) == set(RUN3_SAVED) | set(RUN4_TODO)
    assert len(RUN3_SAVED) == 11 and len(RUN4_TODO) == 15

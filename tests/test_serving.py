"""The serving default and the offline sample (PROGRESS.md D70); the official run ids."""

from __future__ import annotations

from pathlib import Path

import pytest

from docrag.config import (
    ABLATIONS_DIR,
    DEFAULT_BASE_CONFIG,
    REPO_ROOT,
    SAMPLE_CONFIG,
    SERVE_CONFIG,
    diff_factors,
    load_config,
)

# The 26 runs of the official sweep (results/runs.duckdb, Session B runs 3 and 4). Adding a
# serving config or anything else must never move them: a run id is the hash of its config.
OFFICIAL_RUN_IDS = {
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


def _official(name: str):  # type: ignore[no-untyped-def]
    overrides = [] if name == "base" else [ABLATIONS_DIR / f"{name}.yaml"]
    return load_config(DEFAULT_BASE_CONFIG, overrides)


def test_the_26_official_run_ids_are_unchanged() -> None:
    arms = {p.stem for p in ABLATIONS_DIR.glob("*.yaml")}
    assert arms | {"base"} == set(OFFICIAL_RUN_IDS)  # no arm added or dropped
    now = {name: _official(name).run_hash() for name in OFFICIAL_RUN_IDS}
    assert now == OFFICIAL_RUN_IDS


def test_the_serving_default_is_the_top_k_12_arm() -> None:
    serve = load_config(DEFAULT_BASE_CONFIG, [SERVE_CONFIG])
    top_k_12 = _official("top_k_12")
    assert diff_factors(top_k_12, serve) == []
    assert serve.run_hash() == OFFICIAL_RUN_IDS["top_k_12"]
    assert serve.pipeline == "A" and serve.retrieval.top_k == 12  # text only: no page index
    # it serves from base's text index, the one Session D builds
    assert serve.index_signature() == _official("base").index_signature()


@pytest.mark.parametrize(
    ("env", "served", "overrides"),
    [
        ({}, "serve", [SERVE_CONFIG]),
        ({"DOCRAG_ARM": "base"}, "base", []),
        ({"DOCRAG_ARM": "pipeline_C"}, "pipeline_C", [ABLATIONS_DIR / "pipeline_C.yaml"]),
        ({"DOCRAG_CONFIG": "configs/sample.yaml"}, "sample", [SAMPLE_CONFIG]),
        (
            {"DOCRAG_ARM": "top_k_3", "DOCRAG_CONFIG": "configs/sample.yaml"},
            "top_k_3",
            [ABLATIONS_DIR / "top_k_3.yaml"],
        ),
    ],
)
def test_what_the_api_serves(
    env: dict[str, str], served: str, overrides: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    from docrag.api.main import serving_overrides

    monkeypatch.delenv("DOCRAG_ARM", raising=False)
    monkeypatch.delenv("DOCRAG_CONFIG", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert serving_overrides() == (served, overrides)


def test_a_missing_index_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    """D70: with no index built (the tests' empty data folders), the API says what to run
    instead of a bare FileNotFoundError."""
    from docrag.api.main import AppState

    monkeypatch.setenv("DOCRAG_STUB", "1")
    monkeypatch.delenv("DOCRAG_ARM", raising=False)
    monkeypatch.delenv("DOCRAG_CONFIG", raising=False)
    st = AppState()
    st.load()
    assert not st.ready and st.error is not None
    assert "is missing" in st.error and "docrag index" in st.error and "docrag sample" in st.error


def test_the_offline_sample_is_apart_from_the_real_corpus() -> None:
    sample = load_config(DEFAULT_BASE_CONFIG, [SAMPLE_CONFIG])
    assert sample.run_hash() not in OFFICIAL_RUN_IDS.values()
    assert sample.parse_signature() != _official("base").parse_signature()
    assert sample.corpus.manifest != _official("base").corpus.manifest
    assert (REPO_ROOT / "configs" / "sample.yaml") == SAMPLE_CONFIG


def test_the_offline_sample_is_written_parsed_and_indexed(tmp_path: Path) -> None:
    """`docrag sample` with the stub models: no key, no download (the Docker smoke test's
    first step). Here it is written under tmp_path instead of the repository."""
    from docrag.index.store import reset_qdrant
    from docrag.sample import SAMPLE_DOCS, prepare_sample

    manifest = tmp_path / "sample" / "manifest.json"
    reset_qdrant()
    try:
        info = prepare_sample(manifest)
    finally:
        reset_qdrant()
    assert info["n_docs"] == len(SAMPLE_DOCS) == 3 and info["n_pages"] == 6
    assert info["n_embedded"] >= 3
    assert manifest.exists() and info["manifest"] == manifest.as_posix()
    assert all((tmp_path / "sample" / d / f"{d}.pdf").exists() for d in SAMPLE_DOCS)

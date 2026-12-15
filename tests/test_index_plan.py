"""`docrag index-plan`: the sweep's distinct text indexes, the embedding work left after the
content cache, the projection and its place in the quota plan. Key-free; no model is loaded."""

from __future__ import annotations

from pathlib import Path

import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.index import index_plan
from docrag.index.index_plan import (
    count_workload,
    plan_to_dict,
    projection,
    render_markdown,
    sweep_configs,
    text_indexes,
    write_index_plan,
)
from docrag.ingest.layout import parse_with_pymupdf
from docrag.ingest.pipeline import _save, corpus_documents, parsed_path
from tests.test_integration import corpus  # noqa: F401  (fixture re-export)


def _stub_parsed(manifest: Path) -> dict[str, object]:
    """The integration corpus, 'stub-parsed' for the base config (PyMuPDF text as the parse)."""
    inline = {"corpus.manifest": manifest.as_posix()}
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    for d in corpus_documents(cfg):
        _save(parsed_path(cfg, d.doc_id, stub=True), parse_with_pymupdf(d, cfg))
    return inline


def test_the_sweep_is_25_runs_and_13_text_indexes() -> None:
    runs = sweep_configs(DEFAULT_BASE_CONFIG)
    assert len(runs) == 26 and runs[0][0] == "base"  # the vision arm since D59
    idx = text_indexes(DEFAULT_BASE_CONFIG)
    assert len(idx) == 13
    shared = next(arms for arms, _ in idx.values() if "base" in arms)
    assert len(shared) > 1  # arms that change nothing about the index reuse the base index


def test_workload_counts_shared_chunks_once(
    corpus: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(index_plan, "_tokenizer_for", lambda hf_id: None)  # cl100k proxy
    inline = _stub_parsed(corpus[0])
    plan = count_workload(DEFAULT_BASE_CONFIG, inline)
    assert len(plan.indexes) == 13
    assert set(plan.embedders) == {"bge-m3", "bge-small", "e5-base"}
    m3 = plan.embedders["bge-m3"]
    m3_points = sum(i.points for i in plan.indexes if i.embedder == "bge-m3")
    # the chart and table arms chunk this text-only corpus exactly like the base: embedded once
    assert 0 < m3.distinct_chunks < m3_points
    assert m3.distinct_sentences > 0 and m3.sentence_tokens > 0  # semantic chunking
    assert plan.embedders["bge-small"].distinct_sentences == 0
    assert plan.embedders["bge-small"].distinct_chunks > 0
    assert not m3.exact_tokenizer
    assert all(i.points > 0 and i.jsonl_bytes > 0 for i in plan.indexes)
    assert plan.vision["planned_pages"] >= 1


def test_projection_and_reports(
    corpus: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(index_plan, "_tokenizer_for", lambda hf_id: None)
    plan = count_workload(DEFAULT_BASE_CONFIG, _stub_parsed(corpus[0]))
    plan.speed = {
        "measured_at": "2026-12-09 12:00",
        "cpu_threads": 8,
        "sample": 300,
        "bge-m3": {
            "chunks": {"tokens_per_s": 100.0, "texts_per_s": 0.3},
            "sentences": {"tokens_per_s": 200.0, "texts_per_s": 8.0},
        },
        "bge-small": {"chunks": {"tokens_per_s": 1000.0, "texts_per_s": 3.0}},
        "e5-base": {"chunks": {"tokens_per_s": 400.0, "texts_per_s": 1.2}},
    }
    plan.disk = {
        "bytes_per_point_dim384": 4000,
        "bytes_per_point_dim768": 6000,
        "bytes_per_point_dim1024": 8000,
        "bytes_per_vision_page": 600_000,
        "write_ms_per_point_temp": 5.0,
        "write_ms_per_point_index_root": 650.0,
        "index_root": "D:/x",
    }
    p = projection(plan, colsmol_s_per_page=45.0)
    m3, small = plan.embedders["bge-m3"], plan.embedders["bge-small"]
    assert p["embedders"]["bge-m3"]["seconds"] == round(
        m3.chunk_tokens / 100 + m3.sentence_tokens / 200
    )
    assert p["embedders"]["bge-small"]["seconds"] == round(small.chunk_tokens / 1000)
    assert p["qdrant_write_seconds_index_root"] == round(p["points"] * 0.65)
    assert p["vision_seconds"] == p["vision_pages"] * 45
    assert p["text_disk_bytes"] > 8000 * sum(
        i.points for i in plan.indexes if i.embedder == "bge-m3"
    )

    d = plan_to_dict(plan, 45.0)
    md = render_markdown(d)
    assert "**Total embedding CPU time:" in md and "| bge-m3 |" in md and "100 (chunks)" in md
    out = tmp_path / "tables"
    jpath, mpath = write_index_plan(d, out)
    assert mpath.read_text(encoding="utf-8") == md and jpath.exists()

    # the quota plan picks the measurement and the projection up
    from docrag.eval.quota_plan import _index_lines

    lines = " ".join(_index_lines(d, 0.25))
    assert "13 distinct text indexes" in lines and "bge-m3 100 tokens/s" in lines
    assert "Projected embedding CPU time" in lines
    assert "index-plan --measure" in " ".join(_index_lines(None, 0.25))


def test_measured_speed_is_saved_before_the_rest_of_the_plan(tmp_path: Path) -> None:
    from docrag.index.index_plan import load_index_plan, save_speed

    path = tmp_path / "index_plan.json"
    path.write_text('{"projection": {"points": 1}}', encoding="utf-8")
    save_speed({"bge-m3": {"chunks": {"tokens_per_s": 55.2}}}, path)
    d = load_index_plan(path)
    assert d is not None and d["projection"] == {"points": 1}  # the rest is kept
    assert d["speed"]["bge-m3"]["chunks"]["tokens_per_s"] == 55.2

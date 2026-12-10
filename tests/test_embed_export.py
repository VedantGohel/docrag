"""`docrag embed-export`: the texts the indexer will embed, keyed exactly as the cache expects."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.index.embedders import embedding_key, embedding_namespace
from docrag.index.vision_index import page_key, vision_namespace
from docrag.offload.common import read_json
from docrag.offload.export import export_offload
from docrag.utils.cache import ContentCache
from tests.offload_helpers import enriched_corpus, fake_vector
from tests.test_integration import corpus  # noqa: F401  (fixture re-export)


def _manifest(run_dir: Path) -> dict:
    m = read_json(run_dir / "input" / "manifest.json")
    assert m is not None
    return m


def _rows(run_dir: Path, shard: str) -> list[dict]:
    return pq.read_table(run_dir / "input" / shard).to_pylist()


def _fill_cache(run_dir: Path, cache: ContentCache, similar: bool = False) -> None:
    """Act as the GPU + import: cache a vector for every exported text. ``similar`` gives every
    text the same direction, so semantic chunking merges sentences (as real neighbours do)."""
    m = _manifest(run_dir)
    for job in m["text"]:
        for shard in job["shards"]:
            for r in _rows(run_dir, shard["file"]):
                v = fake_vector("same" if similar else r["text"], job["dim"])
                cache.set(job["namespace"], r["key"], v.tobytes())


def test_export_keys_match_the_cache_and_semantic_waits_for_round_two(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0])
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    cache = ContentCache(tmp_path / "emb-cache")
    run1 = export_offload(DEFAULT_BASE_CONFIG, inline, cache=cache, run_id="r1")
    assert run1 is not None
    m = _manifest(run1)
    jobs = {j["job"]: j for j in m["text"]}
    assert set(jobs) == {"bge-m3", "bge-small", "e5-base"}
    assert m["settings"]["dtype"] == "float32" and m["vision"] is None
    m3 = jobs["bge-m3"]
    assert m3["hf_id"] == cfg.models.embedders["bge-m3"].hf_id
    assert m3["namespace"] == embedding_namespace(m3["hf_id"])
    assert m3["max_length"] == cfg.embedder.max_length
    assert len(m3["indexes"]) == 11  # every bge-m3 index of the sweep
    for job in jobs.values():
        rows = [r for s in job["shards"] for r in _rows(run1, s["file"])]
        assert len(rows) == job["n_texts"] == len({r["key"] for r in rows})
        for r in rows:  # the exact model input and its cache key
            assert r["text"].startswith(job["doc_prefix"])
            assert r["key"] == embedding_key(r["text"], job["max_length"])
    # e5 needs its "passage: " prefix in the model input
    e5 = jobs["e5-base"]
    assert e5["doc_prefix"] == cfg.models.embedders["e5-base"].doc_prefix
    # semantic chunking: every filing waits for its sentence vectors
    assert sum(m["pending_semantic"].values()) == 3
    assert read_json(run1 / "state.json")["pending_semantic"] == 3

    # round 2: with the sentence (and other) vectors cached, only the semantic chunks are left
    _fill_cache(run1, cache, similar=True)
    run2 = export_offload(DEFAULT_BASE_CONFIG, inline, cache=cache, run_id="r2")
    assert run2 is not None
    m2 = _manifest(run2)
    assert [j["job"] for j in m2["text"]] == ["bge-m3"] and not m2["pending_semantic"]
    keys1 = {r["key"] for s in m3["shards"] for r in _rows(run1, s["file"])}
    keys2 = {r["key"] for s in m2["text"][0]["shards"] for r in _rows(run2, s["file"])}
    assert keys2 and not keys1 & keys2  # nothing is exported twice

    _fill_cache(run2, cache)
    assert export_offload(DEFAULT_BASE_CONFIG, inline, cache=cache, run_id="r3") is None


def test_export_refuses_stub_enrichment_unless_asked(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0], stub=True)
    cache = ContentCache(tmp_path / "emb-cache")
    with pytest.raises(FileNotFoundError, match="not parsed"):
        export_offload(DEFAULT_BASE_CONFIG, inline, cache=cache)
    run = export_offload(DEFAULT_BASE_CONFIG, inline, stub=True, cache=cache, run_id="s1")
    assert run is not None and _manifest(run)["stub"] is True


def test_export_includes_the_chosen_page_subset(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0], vision_docs=1)
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    cache = ContentCache(tmp_path / "emb-cache")
    run = export_offload(DEFAULT_BASE_CONFIG, inline, cache=cache, run_id="v1")
    assert run is not None
    v = _manifest(run)["vision"]
    hf_id = cfg.vision_embedder_model.hf_id
    assert v["hf_id"] == hf_id and v["namespace"] == vision_namespace(hf_id)
    assert v["doc_ids"] == cfg.vision.doc_ids and v["n_pages"] == 2
    rows = [r for s in v["shards"] for r in _rows(run, s["file"])]
    assert [r["key"] for r in rows] == [page_key(hf_id, r["png"]) for r in rows]

    # without a chosen subset the pages are not exported (and --vision refuses)
    no_subset = {k: val for k, val in inline.items() if k != "vision.doc_ids"}
    with pytest.raises(ValueError, match=r"vision\.doc_ids"):
        export_offload(DEFAULT_BASE_CONFIG, no_subset, vision=True, cache=cache)

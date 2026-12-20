"""Page files (pipelines B and C, PROGRESS.md D63): the exact in-process MaxSim search returns
what embedded Qdrant returned for the same page vectors, and the index is built only from the
declared session's cached vectors."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from docrag.index import page_file as pf
from docrag.index import vision_index as vi
from docrag.ingest.pipeline import ingest_corpus, load_parsed_corpus
from tests.test_integration import _cfg, corpus  # noqa: F401  (fixture re-export)

DIM = 16
TIED = (3, 25, 33)  # page 3 and two exact copies of it


def _pages() -> list[np.ndarray]:
    """Vectors that are NOT normalised (each page on its own scale), of varied lengths, with a
    zero row, a one-patch page and exact copies of one page (ties)."""
    rng = np.random.default_rng(7)
    pages = []
    for _ in range(40):
        n = int(rng.integers(1, 40))
        pages.append(rng.normal(scale=float(rng.uniform(0.05, 50.0)), size=(n, DIM)))
    pages[3] = rng.normal(scale=3.0, size=(12, DIM))
    pages[25] = pages[3].copy()
    pages[33] = pages[3].copy()
    pages[7][2] = 0.0  # a zero patch: Qdrant divides it by EPSILON, it stays zero
    pages[11] = rng.normal(scale=0.5, size=(1, DIM))
    return pages


def _queries(pages: list[np.ndarray]) -> list[np.ndarray]:
    rng = np.random.default_rng(11)
    qs = [rng.normal(scale=float(s), size=(n, DIM)) for n, s in ((1, 1.0), (5, 0.2), (12, 9.0))]
    qs.append(pages[3][:4] * 2.5)  # page 3 and its copies tie at the top
    qs.append(np.vstack([pages[20][:2], rng.normal(size=(3, DIM))]))
    return qs


def _write(tmp_path: Path, pages: list[np.ndarray]) -> pf.PageFile:
    w = pf.PageFileWriter(tmp_path / "pf", DIM)
    for mv in pages:
        w.add(mv)
    w.finish({"embedder": "test"})
    return pf.PageFile(tmp_path / "pf", verify_sha=True)


def _qdrant_scores(
    path: Path, pages: list[np.ndarray], queries: list[np.ndarray], ids: list[int] | None = None
) -> list[dict[int, float]]:
    """Every page's score in embedded Qdrant (the store pipeline B used until D63), for vectors
    sent as the old code sent them (float32 lists)."""
    ids = ids if ids is not None else list(range(len(pages)))
    client = QdrantClient(path=str(path))
    try:
        client.create_collection(
            "p",
            vectors_config=models.VectorParams(
                size=DIM,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )
        client.upsert(
            "p",
            points=[
                models.PointStruct(id=i, vector=pages[i].astype(np.float32).tolist()) for i in ids
            ],
            wait=True,
        )
        out = []
        for q in queries:
            res = client.query_points("p", query=q.astype(np.float32).tolist(), limit=len(ids))
            out.append({int(p.id): float(p.score) for p in res.points})
        return out
    finally:
        client.close()


def _canonical_top(scores: dict[int, float], k: int) -> list[int]:
    """Qdrant's ranking with equal scores put in page order (Qdrant itself leaves their order
    to numpy's argsort)."""
    return [i for i, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def test_search_matches_embedded_qdrant(tmp_path: Path) -> None:
    pages = _pages()
    queries = _queries(pages)
    f = _write(tmp_path, pages)
    ref = _qdrant_scores(tmp_path / "qdrant", pages, queries)
    for q, qs in zip(queries, ref, strict=True):
        ours = f.scores(q)
        assert len(qs) == len(pages)
        assert max(abs(ours[i] - s) for i, s in qs.items()) <= 1e-5
        for k in (1, 3, 5, 10, len(pages)):
            got = f.search(q, k)
            assert [i for i, _ in got] == _canonical_top(qs, k)
            assert all(abs(s - qs[i]) <= 1e-5 for i, s in got)


def test_exact_ties_are_broken_by_page_order(tmp_path: Path) -> None:
    pages = _pages()
    query = _queries(pages)[3]
    f = _write(tmp_path, pages)
    ref = _qdrant_scores(tmp_path / "qdrant", pages, [query])[0]
    tied = [ref[i] for i in TIED]
    assert tied[0] == tied[1] == tied[2]  # an exact tie in Qdrant too
    assert max(ref.values()) == tied[0]
    top = f.search(query, 3)
    assert [i for i, _ in top] == list(TIED)
    assert top[0][1] == top[1][1] == top[2][1]


def test_small_windows_give_identical_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pages = _pages()
    queries = _queries(pages)
    whole = [_write(tmp_path / "a", pages).scores(q) for q in queries]
    monkeypatch.setattr(pf, "WINDOW_BYTES", 600)  # a few pages per memory map
    f = _write(tmp_path / "b", pages)
    assert len(f.windows) > 10
    for q, s in zip(queries, whole, strict=True):
        assert np.array_equal(f.scores(q), s)


def test_a_restricted_search_matches_qdrant_on_those_pages(tmp_path: Path) -> None:
    pages = _pages()
    queries = _queries(pages)
    subset = [2, 3, 5, 8, 13, 25, 30, 33, 39]
    f = _write(tmp_path, pages)
    ref = _qdrant_scores(tmp_path / "qdrant", pages, queries, ids=subset)
    for q, qs in zip(queries, ref, strict=True):
        got = f.search(q, 5, pages=subset)
        assert [i for i, _ in got] == _canonical_top(qs, 5)
        assert all(abs(s - qs[i]) <= 1e-5 for i, s in got)
        assert set(np.flatnonzero(np.isfinite(f.scores(q, subset)))) == set(subset)


def test_manifest_counts_and_checksums(tmp_path: Path) -> None:
    pages = _pages()
    f = _write(tmp_path, pages)
    m = f.manifest
    assert m["format"] == pf.FORMAT and m["dtype"] == "float32" and m["dim"] == DIM
    assert m["n_pages"] == len(pages) and m["n_patches"] == sum(len(p) for p in pages)
    raw = (tmp_path / "pf" / pf.VECTORS).read_bytes()
    assert m["files"][pf.VECTORS]["sha256"] == hashlib.sha256(raw).hexdigest()
    stored = np.frombuffer(raw, dtype=np.float32).reshape(-1, DIM)
    norms = np.linalg.norm(stored, axis=1)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-6)  # stored L2-normalised
    # a changed byte fails the checksum; a cut file fails the size check
    (tmp_path / "pf" / pf.VECTORS).write_bytes(raw[:-4] + b"\x00\x00\x80\x3f")
    with pytest.raises(pf.PageFileError, match="SHA-256"):
        pf.PageFile(tmp_path / "pf", verify_sha=True)
    (tmp_path / "pf" / pf.VECTORS).write_bytes(raw[:-4])
    with pytest.raises(pf.PageFileError, match="does not match"):
        pf.PageFile(tmp_path / "pf")


def test_bad_queries_are_refused(tmp_path: Path) -> None:
    f = _write(tmp_path, _pages())
    with pytest.raises(ValueError, match="NaN"):
        f.search(np.full((2, DIM), np.nan), 3)
    with pytest.raises(ValueError, match="dim"):
        f.search(np.ones((2, DIM + 1)), 3)


# ---------------------------------------------------------------------------------------
# Building from the declared session's cache
# ---------------------------------------------------------------------------------------


class _FakeReal(vi.HashVisionEmbedder):
    """A 'real' page embedder without a model: its id keys the cache like a real one's."""

    calls = 0

    def __init__(self, dim: int = 128) -> None:
        super().__init__(dim)
        self.model_id = "real-colpali"

    def embed_images(self, images: Any) -> list[np.ndarray]:
        _FakeReal.calls += len(images)
        return super().embed_images(images)


def _declare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, embedder: str, **report: Any) -> None:
    rep = {"hf_id": "real-colpali", "dtype": "float32", "namespace": "vemb:real-colpali"} | report
    path = tmp_path / "page_sources.json"
    path.write_text(
        json.dumps({embedder: {"session": "A3", "slug": "docrag-sa3", "report": rep}}),
        encoding="utf-8",
    )
    monkeypatch.setenv(vi.PAGE_SOURCES_ENV, str(path))


def test_the_index_is_built_only_from_the_declared_sessions_vectors(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold, pipeline="B")
    ingest_corpus(cfg, stub=True)
    parsed = load_parsed_corpus(cfg, stub=True)
    monkeypatch.setattr(
        vi, "get_vision_embedder", lambda c, stub=False: _FakeReal(c.vision_embedder_model.dim)
    )
    # nothing cached yet, and the session declared: refused before any page is embedded
    _declare(tmp_path, monkeypatch, cfg.vision.embedder, pages=1)
    _FakeReal.calls = 0
    with pytest.raises(vi.PageSourceError, match="not in the cache"):
        vi.build_vision_index(cfg, parsed, force=True)
    assert _FakeReal.calls == 0
    # no source declared (laptop): missing pages are embedded and cached
    monkeypatch.delenv(vi.PAGE_SOURCES_ENV)
    first = vi.build_vision_index(cfg, parsed, force=True)
    assert first["n_new_pages"] == first["n_pages"] > 0
    unique = first["n_unique_images"]
    # declared, everything cached: built from the cache alone, the source in the manifest
    _declare(tmp_path, monkeypatch, cfg.vision.embedder, pages=unique)
    _FakeReal.calls = 0
    meta = vi.build_vision_index(cfg, parsed, force=True)
    assert meta["n_new_pages"] == 0 and _FakeReal.calls == 0 and meta["source_session"] == "A3"
    man = pf.read_manifest(vi.vision_dir(cfg))
    assert man is not None and man["source"]["session"] == "A3"
    assert man["n_pages"] == meta["n_pages"] and man["namespace"] == "vemb:real-colpali"
    # the search over the built index returns pages in score order
    hits = vi.VisionIndex(cfg, _FakeReal(cfg.vision_embedder_model.dim)).search("revenue", 3)
    assert [h.rank for h in hits] == [1, 2, 3] and all(h.kind == "page" for h in hits)
    assert hits[0].score >= hits[1].score >= hits[2].score
    # any other source is refused: half precision, another namespace, another page count
    for bad, match in (
        ({"pages": unique, "dtype": "float16"}, "float16"),
        ({"pages": unique, "namespace": "vemb:real-colpali@float16"}, "namespace"),
        ({"pages": unique, "cpu_float32_fallback": {"pages": 1}}, "CPU"),
        ({"pages": unique + 1}, "distinct page images"),
    ):
        _declare(tmp_path, monkeypatch, cfg.vision.embedder, **bad)
        with pytest.raises(vi.PageSourceError, match=match):
            vi.build_vision_index(cfg, parsed, force=True)
    # an embedder with no declared source at all
    _declare(tmp_path, monkeypatch, "another-embedder", pages=unique)
    with pytest.raises(vi.PageSourceError, match="no source is declared"):
        vi.build_vision_index(cfg, parsed, force=True)

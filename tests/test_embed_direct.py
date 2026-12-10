"""Embeddings computed in the GPU session straight into the cache (Session A), the GPU-vs-CPU
check and the page-embedder benchmark. Fake embedders stand in for the models; nothing is
downloaded and no Kaggle call is made."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.index.embedders import embedding_key, embedding_namespace
from docrag.offload import direct
from docrag.offload.export import TextJob, export_offload
from docrag.remote import runner
from docrag.remote.sessions import load_remote_config
from docrag.utils.budget import TimeBudgetStop, check_deadline
from docrag.utils.cache import ContentCache
from tests.offload_helpers import enriched_corpus, fake_vector
from tests.test_integration import corpus  # noqa: F401  (fixture re-export)


class FakeText:
    """A text model: the same direction for every input (so semantic chunking merges
    sentences), slightly perturbed per input; ``drift`` makes a 'CPU' that disagrees."""

    def __init__(self, job: TextJob, batch: int, device: str | None, cache: ContentCache) -> None:
        self.job, self.cache, self.device = job, cache, device
        self.drift = 0.0

    def _embed(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        ns = embedding_namespace(self.job.hf_id)
        out = []
        for t in texts:
            v = fake_vector("same", self.job.dim) + 0.01 * fake_vector(t, self.job.dim)
            v = v + self.drift * fake_vector("drift" + t, self.job.dim)
            v = (v / np.linalg.norm(v)).astype(np.float32)
            self.cache.set(ns, embedding_key(prefix + t, self.job.max_length), v.tobytes())
            out.append(v)
        return np.stack(out) if out else np.zeros((0, self.job.dim), np.float32)


class FakePages:
    def __init__(self, hf_id: str, dim: int = 128, dtype: str = "float32", nan: bool = False):
        self.model_id, self.dim, self.effective_dtype, self.nan = hf_id, dim, dtype, nan

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        out = []
        for img in images:
            seed = int.from_bytes(np.asarray(img).tobytes()[:8].ljust(8, b"\0"), "little")
            mv = np.random.default_rng(seed).normal(size=(6, self.dim)).astype(np.float32)
            if self.nan:
                mv[0, 0] = np.nan
            out.append(mv)
        return out


def _text_factory(drift: float = 0.0) -> Any:
    def make(job: TextJob, batch: int, device: str | None, cache: ContentCache) -> FakeText:
        f = FakeText(job, batch, device, cache)
        f.drift = drift if device == "cpu" else 0.0
        return f

    return make


def test_texts_fill_the_cache_in_two_rounds(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0])
    cache = ContentCache(tmp_path / "cache")
    rep = direct.embed_all_texts(
        DEFAULT_BASE_CONFIG, inline, cache=cache, embedder_factory=_text_factory()
    )
    assert rep["complete"]
    rounds = rep["rounds"]
    assert set(rounds[0]["jobs"]) == {"bge-m3", "bge-small", "e5-base"}
    assert rounds[0]["pending_semantic_filings"] == 3  # sentences first, chunks next round
    assert set(rounds[1]["jobs"]) == {"bge-m3"} and rounds[-1]["jobs"] == {}
    # exactly what the indexer (and embed-export) would look up: nothing is missing now
    assert export_offload(DEFAULT_BASE_CONFIG, inline, cache=cache, run_id="after") is None
    report = get_settings().results_dir / "tables" / "embed_text_report.json"
    assert json.loads(report.read_text(encoding="utf-8"))["complete"] is True

    # GPU vs CPU: identical vectors pass, a drifting CPU fails
    res = direct.validate(
        DEFAULT_BASE_CONFIG, inline, only=["text"], cache=cache, text_factory=_text_factory()
    )
    assert res["passed"] and {c["what"].split()[1] for c in res["checks"]} == {
        "bge-m3",
        "bge-small",
        "e5-base",
    }
    assert all(c["min"] > 0.99999 and c["not_cached"] == 0 for c in res["checks"])
    bad = direct.validate(
        DEFAULT_BASE_CONFIG, inline, only=["text"], cache=cache, text_factory=_text_factory(0.2)
    )
    assert not bad["passed"]
    md = (get_settings().results_dir / "tables" / "embed_validation.md").read_text("utf-8")
    assert "| **no** |" in md


def test_non_finite_vectors_are_never_cached(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0])

    class NaNText(FakeText):
        def _embed(self, texts: Sequence[str], prefix: str) -> np.ndarray:
            return np.full((len(texts), self.job.dim), np.nan, dtype=np.float32)

    with pytest.raises(direct.NonFiniteVectors):
        direct.embed_all_texts(
            DEFAULT_BASE_CONFIG,
            inline,
            cache=ContentCache(tmp_path / "c"),
            embedder_factory=lambda job, b, d, c: NaNText(job, b, d, c),
        )


def test_pages_cache_validate_and_stop_on_nan(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0], vision_docs=1)
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    hf = cfg.models.vision_embedders["colsmol-256m"].hf_id
    cache = ContentCache(tmp_path / "cache")
    rep = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colsmol-256m",
        cache=cache,
        embedder_factory=lambda: FakePages(hf),
    )
    n_pages = rep["pages"]
    assert n_pages > 0 and rep["namespace"] == f"vemb:{hf}" and rep["dtype"] == "float32"
    again = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colsmol-256m",
        cache=cache,
        embedder_factory=lambda: FakePages(hf),
    )
    assert again["pages"] == 0  # everything cached

    res = direct.validate(
        DEFAULT_BASE_CONFIG,
        inline,
        only=["colsmol-256m"],
        cache=cache,
        vision_factory=lambda: FakePages(hf),
    )
    page_check = next(c for c in res["checks"] if c["what"].startswith("pages"))
    assert res["passed"] and page_check["min"] > 0.99999 and page_check["n"] == min(5, n_pages)

    qwen = cfg.models.vision_embedders["colqwen2.5"]
    assert qwen.device_map == "auto" and qwen.cuda_dtype == "float32"
    with pytest.raises(direct.NonFiniteVectors):
        direct.embed_all_pages(
            DEFAULT_BASE_CONFIG,
            inline,
            embedder="colqwen2.5",
            cache=ContentCache(tmp_path / "c2"),
            embedder_factory=lambda: FakePages(qwen.hf_id, nan=True),
        )


def test_vision_bench_reports_each_candidate(
    corpus: tuple[Path, Path],  # noqa: F811
) -> None:
    inline = enriched_corpus(corpus[0], vision_docs=1)

    def factory(vm: Any) -> FakePages:
        if vm.cuda_dtype == "float16":
            return FakePages(vm.hf_id, nan=True)
        if vm.device_map == "auto":
            raise MemoryError("CUDA out of memory")
        return FakePages(vm.hf_id)

    rep = direct.vision_bench(DEFAULT_BASE_CONFIG, inline, n_pages=3, embedder_factory=factory)
    status = {r["candidate"]: r["status"] for r in rep["runs"]}
    assert status["colsmol-256m float32 (single)"] == "ok"
    assert status["colqwen2.5 float32 (auto)"].startswith("error: MemoryError")
    assert status["colqwen2.5 float16 (single)"] == "NaN/inf"
    ok = rep["runs"][0]
    assert ok["full_corpus_hours"] >= 0 and ok["nonfinite_pages"] == 0 and rep["total_pages"] > 0
    md = (get_settings().results_dir / "tables" / "vision_bench.md").read_text("utf-8")
    assert "| colsmol-256m float32 (single) | ok |" in md


def test_time_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DOCRAG_DEADLINE_TS", "1")
    with pytest.raises(TimeBudgetStop, match="run the same session again"):
        check_deadline("a test")
    monkeypatch.delenv("DOCRAG_DEADLINE_TS")
    check_deadline("no budget")  # no deadline: never stops
    assert runner.step_status(4, False) == "stopped: time budget"
    cfg = load_remote_config()
    a = cfg.session("A")
    assert a.gpu and a.sources == ["E"] and a.time_budget_hours == 11.0
    assert a.steps[0] == ["embed-all", "--texts"] and ["vision-bench"] in a.steps
    env = runner.session_environment(a, "A", tmp_path, "kaggle-A-x", None, started=1000.0)
    assert env["DOCRAG_DEADLINE_TS"] == str(1000 + 11 * 3600)
    assert "DOCRAG_DEADLINE_TS" not in runner.session_environment(
        cfg.session("0"), "0", tmp_path, "o", None
    )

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
from docrag.ingest.render import page_image_path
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
    """A page model: vectors seeded by the image; ``noise`` makes a 'CPU float32' that differs
    from the 'GPU float16' vectors by that much."""

    def __init__(
        self,
        hf_id: str,
        dim: int = 128,
        dtype: str = "float32",
        nan: bool = False,
        noise: float = 0.0,
    ):
        self.model_id, self.dim, self.effective_dtype, self.nan = hf_id, dim, dtype, nan
        self.noise = noise

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        out = []
        for img in images:
            seed = int.from_bytes(np.asarray(img).tobytes()[:8].ljust(8, b"\0"), "little")
            rng = np.random.default_rng(seed)
            mv = rng.normal(size=(6, self.dim)).astype(np.float32)
            if self.noise:
                mv = mv + self.noise * np.random.default_rng(seed + 1).normal(size=mv.shape)
            if self.nan:
                mv[0, 0] = np.nan
            out.append(mv.astype(np.float32))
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
        embedder_factory=lambda vm: FakePages(hf),
    )
    n_pages = rep["pages"]
    assert n_pages > 0 and rep["namespace"] == f"vemb:{hf}" and rep["dtype"] == "float32"
    again = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colsmol-256m",
        cache=cache,
        embedder_factory=lambda vm: FakePages(hf),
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
            embedder_factory=lambda vm: FakePages(qwen.hf_id, nan=True),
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
    # only ColSmol worked here: ColQwen2.5 has no selection, so its page step would be refused
    assert {k: v["candidate"] for k, v in rep["selected"].items()} == {
        "colsmol-256m": "colsmol-256m float32 (single)"
    }
    md = (get_settings().results_dir / "tables" / "vision_bench.md").read_text("utf-8")
    assert "| colsmol-256m float32 (single) | ok |" in md
    assert "Selected for every later GPU use" in md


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


# Session A's benchmark as it ran (2026-12-11, two T4s): ColQwen2.5 float32 spread over both
# GPUs failed, float16 on one GPU worked
A_BENCH = [
    {
        "candidate": "colsmol-256m float32 (single)",
        "embedder": "colsmol-256m",
        "cuda_dtype": "float32",
        "device_map": "single",
        "hf_id": "vidore/colSmol-256M",
        "seconds_per_page": 1.637,
        "nonfinite_pages": 0,
        "status": "ok",
    },
    {
        "candidate": "colqwen2.5 float32 (auto)",
        "embedder": "colqwen2.5",
        "cuda_dtype": "float32",
        "device_map": "auto",
        "hf_id": "vidore/colqwen2.5-v0.2",
        "status": "error: RuntimeError: Expected all tensors to be on the same device",
    },
    {
        "candidate": "colqwen2.5 float16 (single)",
        "embedder": "colqwen2.5",
        "cuda_dtype": "float16",
        "device_map": "single",
        "hf_id": "vidore/colqwen2.5-v0.2",
        "seconds_per_page": 0.876,
        "nonfinite_pages": 0,
        "status": "ok",
    },
]


def _write_bench(runs: list[dict[str, Any]]) -> Path:
    path = get_settings().results_dir / "tables" / "vision_bench.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"runs": runs}), encoding="utf-8")
    return path


def test_the_benchmark_drives_the_page_run_on_the_gpu(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    """The page step runs ColQwen2.5 as vision-bench selected it (float16, one GPU), never the
    configured float32 over two GPUs the benchmark saw fail; a rerun resumes from the cache.
    Those float16 vectors are never indexed or queried (PROGRESS.md D56)."""
    from docrag.index.vision_index import ColPaliEmbedder, HalfPrecisionPages, get_vision_embedder
    from docrag.index.vision_runtime import NoWorkingRuntime

    inline = enriched_corpus(corpus[0], vision_docs=1)
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={**inline, "vision.embedder": "colqwen2.5"})
    configured = cfg.vision_embedder_model
    assert configured.cuda_dtype == "float32" and configured.device_map == "auto"
    bench = _write_bench(A_BENCH)
    built: list[Any] = []

    def factory(vm: Any) -> FakePages:
        built.append(vm)
        return FakePages(vm.hf_id, dtype=vm.cuda_dtype)

    cache = ContentCache(tmp_path / "cache")
    rep = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colqwen2.5",
        device="cuda",
        cache=cache,
        embedder_factory=factory,
    )
    assert [(vm.cuda_dtype, vm.device_map) for vm in built] == [("float16", "single")]
    assert rep["dtype"] == "float16" and rep["device_map"] == "single" and rep["pages"] > 0
    assert rep["namespace"] == f"vemb:{configured.hf_id}@float16"
    again = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colqwen2.5",
        device="cuda",
        cache=cache,
        embedder_factory=factory,
    )
    assert again["pages"] == 0  # pages cached in float16 are found: a rerun resumes

    # the index and queries would use the same runtime: half precision is refused there, so no
    # result is ever built on these vectors
    with pytest.raises(HalfPrecisionPages, match=r"colqwen2\.5: vision-bench selected float16"):
        get_vision_embedder(cfg, device="cuda")
    cpu = get_vision_embedder(cfg, device="cpu")
    assert isinstance(cpu, ColPaliEmbedder) and cpu.effective_dtype == "float32"
    colsmol = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    smol = get_vision_embedder(colsmol, device="cuda")
    assert isinstance(smol, ColPaliEmbedder) and smol.effective_dtype == "float32"

    # no benchmark: the configured values; a benchmark where nothing worked: refused
    bench.unlink()
    assert get_vision_embedder(cfg, device="cuda").model_cfg.device_map == "auto"  # type: ignore[attr-defined]
    _write_bench([r for r in A_BENCH if r["cuda_dtype"] != "float16"])
    built.clear()
    with pytest.raises(NoWorkingRuntime, match=r"no working GPU configuration for colqwen2\.5"):
        direct.embed_all_pages(
            DEFAULT_BASE_CONFIG,
            inline,
            embedder="colqwen2.5",
            device="cuda",
            cache=ContentCache(tmp_path / "c3"),
            embedder_factory=factory,
        )
    assert built == []  # refused before any model is loaded


def test_float16_pages_are_checked_against_cpu_float32(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    inline = enriched_corpus(corpus[0], vision_docs=1)
    hf = load_config(DEFAULT_BASE_CONFIG).models.vision_embedders["colqwen2.5"].hf_id
    _write_bench(A_BENCH)
    cache = ContentCache(tmp_path / "cache")
    direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colqwen2.5",
        device="cuda",
        cache=cache,
        embedder_factory=lambda vm: FakePages(hf, dtype=vm.cuda_dtype),
    )

    def check(cpu: FakePages) -> dict[str, Any]:
        res = direct.validate(
            DEFAULT_BASE_CONFIG,
            inline,
            only=["colqwen2.5"],
            cache=cache,
            vision_factory=lambda: cpu,
        )
        (c,) = res["checks"]
        assert c["what"] == "pages colqwen2.5 (float16 vs CPU float32)"
        assert c["threshold"] == 0.995 and c["n"] + c["nonfinite"] > 0
        return c

    close = check(FakePages(hf, noise=0.01))  # fp16-sized differences: cosine ~0.9999
    assert close["passed"] and 0.995 < close["min"] < 1.0 and close["min_patch"] <= close["min"]
    far = check(FakePages(hf, noise=0.2))  # cosine ~0.98: fails the float16 threshold
    assert far["passed"] is False and far["min"] < 0.995
    nan = check(FakePages(hf, nan=True))
    assert nan["passed"] is False and nan["nonfinite"] > 0
    md = (get_settings().results_dir / "tables" / "embed_validation.md").read_text("utf-8")
    assert "| pages colqwen2.5 (float16 vs CPU float32) |" in md and "| 0.995 |" in md


class OverflowPages(FakePages):
    """'GPU float16' vectors that overflow (inf) on the first page of every batch."""

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        out = super().embed_images(images)
        out[0][0, 0] = np.inf
        return out


def test_float16_overflow_pages_are_recomputed_in_cpu_float32(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    """Session A2: ColQwen2.5 in float16 returned NaN on one page in ~430. Such a page is
    recomputed in float32 on the CPU (the reference), cached where the index looks, listed, and
    left out of the float16 check; past the limit, or NaN on the CPU too, the step stops."""
    from docrag.index.vision_index import multivector_from_cache

    # one page per batch: every page overflows (OverflowPages), so there are several to redo
    inline = {**enriched_corpus(corpus[0], vision_docs=1), "offload.gpu_vision_batch_size": 1}
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={**inline, "vision.embedder": "colqwen2.5"})
    hf = cfg.vision_embedder_model.hf_id
    _write_bench(A_BENCH)
    cache = ContentCache(tmp_path / "cache")
    loaded: list[str] = []

    def cpu(nan: bool = False) -> Any:
        def make() -> FakePages:
            loaded.append("cpu float32")
            return FakePages(hf, nan=nan)  # the CPU reference: float32, no overflow

        return make

    def run(c: ContentCache, extra: dict[str, Any] | None = None, nan: bool = False) -> Any:
        return direct.embed_all_pages(
            DEFAULT_BASE_CONFIG,
            {**inline, **(extra or {})},
            embedder="colqwen2.5",
            device="cuda",
            cache=c,
            embedder_factory=lambda vm: OverflowPages(hf, dtype=vm.cuda_dtype),
            fallback_factory=cpu(nan),
        )

    rep = run(cache)
    fb = rep["cpu_float32_fallback"]
    batches = rep["pages"]
    assert rep["dtype"] == "float16" and fb["pages"] == batches == len(fb["list"]) >= 2
    assert fb["limit"] == 40 and loaded == ["cpu float32"]  # the CPU model is loaded once
    log_path = direct._validate_dir(cfg) / "fallback-colqwen2.5.jsonl"
    redone = [json.loads(x) for x in log_path.read_text(encoding="utf-8").splitlines()]
    assert {r["gpu_dtype"] for r in redone} == {"float16"} and len(redone) == batches
    for r in redone:  # cached under the float16 namespace, with the CPU's finite vectors
        cached = multivector_from_cache(cache.get(rep["namespace"], r["key"]))
        img = Image.open(page_image_path(r["doc_id"], r["page"], cfg.ingest.dpi)).convert("RGB")
        assert np.isfinite(cached).all()
        assert np.array_equal(cached, FakePages(hf).embed_images([img])[0])
    again = run(cache)
    assert again["pages"] == 0 and again["cpu_float32_fallback"]["pages"] == batches

    # the float16 check leaves the recomputed pages out (they are float32 already)
    res = direct.validate(
        DEFAULT_BASE_CONFIG,
        inline,
        only=["colqwen2.5"],
        cache=cache,
        vision_factory=lambda: FakePages(hf, noise=0.01),
    )
    (c,) = res["checks"]
    sample_path = direct._validate_dir(cfg) / "pages-colqwen2.5.jsonl"
    sample = {json.loads(x)["key"] for x in sample_path.read_text(encoding="utf-8").splitlines()}
    in_sample = len(sample & {r["key"] for r in redone})
    assert c["cpu_fallback"] == in_sample and c["n"] == len(sample) - in_sample
    assert c["nonfinite"] == 0

    # the limit counts the pages earlier runs recomputed; NaN on the CPU as well stops at once
    with pytest.raises(direct.NonFiniteVectors, match="max_cpu_fallback_pages"):
        run(ContentCache(tmp_path / "c2"), {"offload.max_cpu_fallback_pages": batches})
    assert len(log_path.read_text(encoding="utf-8").splitlines()) == batches  # none past it
    log_path.unlink()
    loaded.clear()
    with pytest.raises(direct.NonFiniteVectors, match="max_cpu_fallback_pages = 0"):
        run(ContentCache(tmp_path / "c3"), {"offload.max_cpu_fallback_pages": 0})
    assert loaded == [] and not log_path.exists()  # limit 0: no CPU model, no page redone
    with pytest.raises(direct.NonFiniteVectors, match="and in CPU float32"):
        run(ContentCache(tmp_path / "c4"), nan=True)

    # a float32 run has nothing to fall back to: NaN stops it without loading a CPU model
    loaded.clear()
    with pytest.raises(direct.NonFiniteVectors, match=r"in float32$"):
        direct.embed_all_pages(
            DEFAULT_BASE_CONFIG,
            inline,
            embedder="colsmol-256m",
            device="cuda",
            cache=ContentCache(tmp_path / "c5"),
            embedder_factory=lambda vm: OverflowPages(vm.hf_id),
            fallback_factory=cpu(),
        )
    assert loaded == []


def test_the_benchmark_records_its_selection() -> None:
    from docrag.index.vision_runtime import select

    chosen = select(A_BENCH)
    assert {k: (v["cuda_dtype"], v["device_map"]) for k, v in chosen.items()} == {
        "colsmol-256m": ("float32", "single"),
        "colqwen2.5": ("float16", "single"),
    }
    # float32 wins over a faster float16 when both work (it matches the CPU reference)
    both = [*A_BENCH[:1], {**A_BENCH[1], "status": "ok", "seconds_per_page": 2.0}, A_BENCH[2]]
    assert select(both)["colqwen2.5"]["cuda_dtype"] == "float32"
    nan16 = [{**r, "nonfinite_pages": 3} if r["cuda_dtype"] == "float16" else r for r in A_BENCH]
    assert "colqwen2.5" not in select(nan16)


class BatchPages(FakePages):
    """A page model that records how many pages each call received."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batches: list[int] = []

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        self.batches.append(len(images))
        return super().embed_images(images)


def test_colqwen_float32_supersedes_the_float16_run(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    """Session A3 (PROGRESS.md D57) starts from A2's output: A's benchmark, A2's float16 pages,
    their failed check and one page A2 recomputed on the CPU. A float32-only benchmark replaces
    every earlier ColQwen2.5 run (so no other dtype can be selected), the pages are computed in
    float32 spread over the GPUs in small batches, and their check at 0.9999 supersedes the
    float16 one, which stays on record."""
    from docrag.index.vision_index import ColPaliEmbedder, get_vision_embedder

    inline = enriched_corpus(corpus[0], vision_docs=1)
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={**inline, "vision.embedder": "colqwen2.5"})
    hf = cfg.vision_embedder_model.hf_id
    cache = ContentCache(tmp_path / "cache")
    bench_path = _write_bench(A_BENCH)
    a2 = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colqwen2.5",
        device="cuda",
        cache=cache,
        embedder_factory=lambda vm: FakePages(hf, dtype=vm.cuda_dtype),
    )
    assert a2["dtype"] == "float16"
    vdir = direct._validate_dir(cfg)
    first = json.loads((vdir / "pages-colqwen2.5.jsonl").read_text("utf-8").splitlines()[0])
    redone = {**{k: first[k] for k in ("key", "doc_id", "page")}, "gpu_dtype": "float16"}
    (vdir / "fallback-colqwen2.5.jsonl").write_text(json.dumps(redone) + "\n", "utf-8")
    half = direct.validate(
        DEFAULT_BASE_CONFIG,
        inline,
        only=["colqwen2.5"],
        cache=cache,
        vision_factory=lambda: FakePages(hf, noise=0.2),
    )
    assert half["passed"] is False and half["checks"][0]["cpu_fallback"] == 1

    # the benchmark, float32 only: a label that matches nothing is refused before any page
    with pytest.raises(ValueError, match="no vision-bench candidate matches"):
        direct.vision_bench(DEFAULT_BASE_CONFIG, inline, n_pages=2, only=["colqwen2.5 int8"])
    tried: list[Any] = []

    def factory(vm: Any) -> BatchPages:
        tried.append((vm.hf_id, vm.cuda_dtype))
        return BatchPages(vm.hf_id, dtype=vm.cuda_dtype)

    rep = direct.vision_bench(
        DEFAULT_BASE_CONFIG,
        inline,
        n_pages=2,
        embedder_factory=factory,
        only=["colqwen2.5 float32"],
    )
    assert tried == [(hf, "float32")]  # neither ColSmol nor float16 ran
    assert [r["candidate"] for r in rep["runs"]] == [
        "colsmol-256m float32 (single)",  # A's run, kept
        "colqwen2.5 float32 (auto)",
    ]
    assert rep["runs"][1]["status"] == "ok"
    assert [r["candidate"] for r in rep["superseded"]] == [
        "colqwen2.5 float32 (auto)",  # A's failed run
        "colqwen2.5 float16 (single)",
    ]
    picked = {k: (v["cuda_dtype"], v["device_map"]) for k, v in rep["selected"].items()}
    assert picked == {"colsmol-256m": ("float32", "single"), "colqwen2.5": ("float32", "auto")}
    assert json.loads(bench_path.read_text("utf-8"))["selected"] == rep["selected"]
    md = (get_settings().results_dir / "tables" / "vision_bench.md").read_text("utf-8")
    assert "- colqwen2.5 float16 (single): ok" in md and "not selected" in md

    # the pages: float32 over two GPUs, at most offload.gpu_vision_batch_size_spread per batch
    built: list[BatchPages] = []

    def pages(vm: Any) -> BatchPages:
        built.append(BatchPages(vm.hf_id, dtype=vm.cuda_dtype))
        return built[-1]

    rep32 = direct.embed_all_pages(
        DEFAULT_BASE_CONFIG,
        inline,
        embedder="colqwen2.5",
        device="cuda",
        cache=cache,
        embedder_factory=pages,
    )
    assert rep32["dtype"] == "float32" and rep32["device_map"] == "auto"
    assert rep32["namespace"] == f"vemb:{hf}" and rep32["pages"] == a2["pages"]  # all again
    assert cfg.offload.gpu_vision_batch_size == 4 and cfg.offload.gpu_vision_batch_size_spread == 2
    assert max(built[0].batches) == 2 and sum(built[0].batches) == rep32["pages"]
    assert rep32["cpu_float32_fallback"]["pages"] == 0  # A2's float16 page is not this run's

    # the strict check; it compares the page A2 redone on the CPU too (computed here in float32)
    res = direct.validate(
        DEFAULT_BASE_CONFIG,
        inline,
        only=["colqwen2.5"],
        cache=cache,
        vision_factory=lambda: FakePages(hf),
    )
    (c,) = res["checks"]
    assert c["what"] == "pages colqwen2.5" and c["threshold"] == 0.9999 and c["passed"]
    assert c["cpu_fallback"] == 0 and c["n"] == half["checks"][0]["n"] + 1
    saved = json.loads(
        (get_settings().results_dir / "tables" / "embed_validation.json").read_text("utf-8")
    )
    assert saved["passed"] is True and "pages colqwen2.5" in saved["checks"]
    assert list(saved["superseded"]) == ["pages colqwen2.5 (float16 vs CPU float32)"]
    assert saved["superseded"]["pages colqwen2.5 (float16 vs CPU float32)"]["passed"] is False
    md = (get_settings().results_dir / "tables" / "embed_validation.md").read_text("utf-8")
    assert "Superseded by a later check of the same embedder" in md

    # the index and queries now find these float32 vectors
    emb = get_vision_embedder(cfg, device="cuda")
    assert isinstance(emb, ColPaliEmbedder) and emb._model is None
    assert emb.effective_dtype == "float32" and emb.model_cfg.device_map == "auto"


def test_two_gpu_colqwen_returns_its_projection_to_the_inputs_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fix for "Expected all tensors to be on the same device ... cuda:1 and cuda:0" (A's
    benchmark, ColQwen2.5 float32 over two T4s): the projection head's output is moved to the
    device the inputs and the attention mask are on. Fake torch and colpali modules: nothing is
    loaded."""
    import sys
    import types

    from docrag.index import vision_index as vi

    class Out:
        def __init__(self, device: str) -> None:
            self.device = device

        def to(self, device: str) -> Out:
            return Out(device)

    class Head:
        def __init__(self) -> None:
            self.hooks: list[Any] = []

        def register_forward_hook(self, fn: Any) -> tuple[str, Any]:
            self.hooks.append(fn)
            return ("handle", fn)

    class Model:
        def __init__(self) -> None:
            self.device = "cuda:0"  # where the inputs are sent (the first layers' GPU)
            self.custom_text_proj = Head()

        def eval(self) -> Model:
            return self

    m = Model()
    handle = vi.outputs_to_input_device(m)
    (hook,) = m.custom_text_proj.hooks
    assert handle == ("handle", hook)
    assert hook(m.custom_text_proj, (), Out("cuda:1")).device == "cuda:0"
    assert vi.outputs_to_input_device(object()) is None  # no such head: nothing to do

    loaded: list[tuple[str, str]] = []

    class FakeQwen:
        @staticmethod
        def from_pretrained(
            model_id: str, torch_dtype: str, device_map: str, cache_dir: str
        ) -> Model:
            loaded.append((torch_dtype, device_map))
            return Model()

    class FakeProc:
        @staticmethod
        def from_pretrained(model_id: str, cache_dir: str) -> object:
            return object()

    torch = types.ModuleType("torch")
    torch.float32 = "f32"  # type: ignore[attr-defined]
    colpali = types.ModuleType("colpali_engine")
    colpali.models = types.SimpleNamespace(  # type: ignore[attr-defined]
        ColQwen2_5=FakeQwen, ColQwen2_5_Processor=FakeProc
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "colpali_engine", colpali)
    vm = load_config(DEFAULT_BASE_CONFIG).models.vision_embedders["colqwen2.5"]
    assert vm.arch == "qwen2_5" and vm.cuda_dtype == "float32" and vm.device_map == "auto"
    spread = vi.ColPaliEmbedder(vm, batch_size=2, device="cuda")
    spread._load()
    assert loaded == [("f32", "auto")] and spread._head_hook is not None
    assert len(spread._model.custom_text_proj.hooks) == 1
    one = vi.ColPaliEmbedder(vm.model_copy(update={"device_map": "single"}), device="cuda")
    one._load()
    assert loaded[-1] == ("f32", "cuda") and one._head_hook is None
    cpu = vi.ColPaliEmbedder(vm, device="cpu")
    cpu._load()
    assert loaded[-1] == ("f32", "cpu") and cpu._head_hook is None

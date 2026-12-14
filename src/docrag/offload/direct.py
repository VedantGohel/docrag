"""Embeddings computed where the GPU is (Kaggle Session A), straight into the content cache.

The texts and pages are exactly the ones ``docrag embed-export`` would ship (same collectors,
same cache keys), so ``docrag index --all-arms`` in the next session finds every vector cached
and only writes the indexes. Nothing is indexed here: the cache is the hand-over.

* ``embed_all_texts``: every text the 13 text indexes embed. Semantic chunking needs its
  sentence vectors before its chunk boundaries exist, so collection and embedding repeat
  until nothing is missing (two rounds).
* ``embed_all_pages``: every page image of the pipeline B/C documents for one page embedder.
* ``validate``: recompute a sample on the CPU and compare (cosine), as the plan requires before
  the GPU vectors are trusted.
* ``vision_bench``: page embedders on a sample of pages (time, memory, NaN/inf), to choose
  between ColSmol and ColQwen2.5 for the full corpus.

A session has a time budget (``DOCRAG_DEADLINE_TS``, set by the Kaggle runner): work stops
cleanly between blocks once it has passed, keeping what is cached (``TimeBudgetStop``).
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from docrag.config import (
    DEFAULT_BASE_CONFIG,
    EmbedderModelConfig,
    EmbedderSelection,
    PipelineConfig,
    VisionEmbedderModelConfig,
    get_settings,
    load_config,
)
from docrag.index.embedders import STEmbedder, embedding_namespace, resolve_device
from docrag.index.vision_index import (
    ColPaliEmbedder,
    embedder_namespace,
    multivector_from_cache,
    multivector_to_cache,
    vision_namespace,
    vision_subset,
)
from docrag.index.vision_runtime import select, vision_runtime
from docrag.ingest.pipeline import load_parsed_corpus
from docrag.ingest.render import page_image_path
from docrag.offload.common import offload_root
from docrag.offload.export import TextJob, collect_pages, collect_texts
from docrag.utils.budget import TimeBudgetStop, check_deadline
from docrag.utils.cache import ContentCache, get_cache
from docrag.utils.logging import get_logger

log = get_logger(__name__)

TEXT_BLOCK = 4096  # texts per deadline check


class NonFiniteVectors(RuntimeError):
    """A model returned NaN or inf: nothing of that batch is cached."""


def _validate_dir(cfg: PipelineConfig) -> Path:
    return offload_root(cfg) / "validate"


def _tables() -> Path:
    out = get_settings().results_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    return out


# ---------------------------------------------------------------------------------------
# Texts
# ---------------------------------------------------------------------------------------


def _text_embedder(job: TextJob, batch_size: int, device: str | None, cache: ContentCache) -> Any:
    model = EmbedderModelConfig(
        hf_id=job.hf_id, dim=job.dim, normalize=job.normalize, doc_prefix=job.doc_prefix
    )
    selection = EmbedderSelection(
        name=job.embedder, batch_size=batch_size, max_length=job.max_length
    )
    return STEmbedder(model, selection, device=device, cache=cache)


def _save_sample(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _cpu_page_embedder(cfg: PipelineConfig) -> Any:
    """The page model in float32 on the CPU: the reference the GPU vectors are checked against,
    and the fallback for a page whose float16 vectors overflow."""
    return ColPaliEmbedder(cfg.vision_embedder_model, batch_size=1, device="cpu")


def embed_all_texts(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    max_rounds: int = 3,
    device: str | None = None,
    cache: ContentCache | None = None,
    embedder_factory: Any = None,
) -> dict[str, Any]:
    """Embed every missing text of every text index into the cache (exact export keys)."""
    cfg = load_config(base, inline=inline)
    cache = cache if cache is not None else get_cache()
    factory = embedder_factory or _text_embedder
    rng = random.Random(cfg.run.seed)
    report: dict[str, Any] = {"rounds": [], "complete": False}
    for rnd in range(1, max_rounds + 1):
        col = collect_texts(base, inline, cache=cache)
        todo = {name: job for name, job in col.jobs.items() if job.texts}
        entry: dict[str, Any] = {
            "round": rnd,
            "pending_semantic_filings": sum(len(v) for v in col.pending_semantic.values()),
            "jobs": {},
        }
        report["rounds"].append(entry)
        if not todo:
            report["complete"] = not col.pending_semantic
            break
        for name, job in todo.items():
            items = sorted(job.texts.items())
            sample = rng.sample(items, min(cfg.offload.validate_texts, len(items)))
            _save_sample(
                _validate_dir(cfg) / f"text-{name}-r{rnd}.jsonl",
                [
                    {
                        "key": k,
                        "input": t,
                        "embedder": job.embedder,
                        "hf_id": job.hf_id,
                        "dim": job.dim,
                        "normalize": job.normalize,
                        "max_length": job.max_length,
                    }
                    for k, t in sample
                ],
            )
            emb = factory(job, cfg.offload.gpu_batch_size, device, cache)
            t0 = time.time()
            for start in range(0, len(items), TEXT_BLOCK):
                check_deadline(f"text embeddings ({name}, round {rnd})")
                block = [t for _, t in items[start : start + TEXT_BLOCK]]
                vecs = emb._embed(block, "")  # inputs already carry the model's doc prefix
                if not np.isfinite(vecs).all():
                    raise NonFiniteVectors(f"{job.hf_id}: NaN or inf in a text embedding")
                log.info("%s: %d/%d texts", name, min(start + TEXT_BLOCK, len(items)), len(items))
            entry["jobs"][name] = {
                "hf_id": job.hf_id,
                "max_length": job.max_length,
                "texts": len(items),
                "distinct_texts_of_its_indexes": job.n_seen,
                "seconds": round(time.time() - t0, 1),
            }
    (_tables() / "embed_text_report.json").write_text(json.dumps(report, indent=1), "utf-8")
    return report


# ---------------------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------------------


def _vision_cfg(base: Path, inline: dict[str, Any] | None, embedder: str | None) -> dict[str, Any]:
    out = dict(inline or {})
    if embedder:
        out["vision.embedder"] = embedder
    return out


def embed_all_pages(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    embedder: str | None = None,
    device: str | None = None,
    cache: ContentCache | None = None,
    embedder_factory: Any = None,
    fallback_factory: Any = None,
) -> dict[str, Any]:
    """Embed every missing page image of the pipeline B/C documents with one page embedder.

    On a GPU it runs in the dtype and placement vision-bench selected (``vision_runtime``),
    never a configured one the benchmark saw fail. Pages already cached in that dtype are
    skipped, so a rerun continues where a stopped run ended. ``embedder_factory(vm)`` replaces
    the model (tests).

    float16 can overflow on a page (Session A2: ColQwen2.5 returned NaN on ABBV_2024 p90 after
    ~430 finite pages): such a page is recomputed in float32 on the CPU, the reference the
    float16 vectors are checked against, and cached under the same namespace, so the index
    finds every page. Each one is listed in ``fallback-<embedder>.jsonl`` and the report. At
    most ``offload.max_cpu_fallback_pages`` (over reruns); past that, or if the CPU float32
    vectors are not finite either, the step stops with ``NonFiniteVectors``. A float32 run never
    falls back. ``fallback_factory()`` replaces the CPU model (tests)."""
    inline = _vision_cfg(base, inline, embedder)
    cache = cache if cache is not None else get_cache()
    device = device or resolve_device(get_settings().docrag_device)
    cfg, rows = collect_pages(base, inline, cache=cache, device=device)
    if cfg is None:
        return {"pages": 0, "note": "no pipeline B/C run in the sweep"}
    vm = vision_runtime(cfg, device)
    batch_size = gpu_vision_batch(cfg, vm)
    make = embedder_factory or (lambda m: ColPaliEmbedder(m, batch_size=batch_size, device=device))
    emb = make(vm)
    ns = embedder_namespace(emb)
    rng = random.Random(cfg.run.seed)
    sample = rng.sample(rows, min(cfg.offload.validate_pages, len(rows)))
    if sample:  # a rerun with nothing left keeps the earlier sample
        _save_sample(
            _validate_dir(cfg) / f"pages-{cfg.vision.embedder}.jsonl",
            [
                {
                    "key": r.key,
                    "doc_id": r.doc_id,
                    "page": r.page,
                    "embedder": cfg.vision.embedder,
                    "namespace": ns,
                }
                for r in sample
            ],
        )
    dtype = getattr(emb, "effective_dtype", "float32")
    fallback_log = _validate_dir(cfg) / f"fallback-{cfg.vision.embedder}.jsonl"
    # pages a stopped run already recomputed (from this dtype: a float32 run never falls back,
    # and float16 pages carried in from an earlier session are not its own)
    earlier = [e for e in _read_jsonl(fallback_log) if e.get("gpu_dtype") == dtype]
    limit = cfg.offload.max_cpu_fallback_pages
    cpu_emb: Any = None
    t0 = time.time()
    step = batch_size
    done = 0
    for start in range(0, len(rows), step):
        check_deadline(f"page embeddings ({cfg.vision.embedder})")
        batch = rows[start : start + step]
        images = [Image.open(r.path).convert("RGB") for r in batch]
        mvs = emb.embed_images(images)
        for r, img, mv in zip(batch, images, mvs, strict=True):
            if not np.isfinite(mv).all():
                where = f"{vm.hf_id}: NaN or inf on {r.doc_id} p{r.page} in {dtype}"
                if device != "cuda" or dtype == "float32":
                    raise NonFiniteVectors(where)
                if len(earlier) >= limit:
                    raise NonFiniteVectors(
                        f"{where}; {len(earlier)} pages already recomputed in float32 on the "
                        f"CPU, the limit (offload.max_cpu_fallback_pages = {limit})"
                    )
                check_deadline(f"page embeddings ({cfg.vision.embedder}, CPU float32)")
                if cpu_emb is None:
                    cpu_emb = (fallback_factory or (lambda: _cpu_page_embedder(cfg)))()
                t1 = time.time()
                mv = cpu_emb.embed_images([img])[0]
                if not np.isfinite(mv).all():
                    raise NonFiniteVectors(f"{where} and in CPU float32")
                rec = {
                    "key": r.key,
                    "doc_id": r.doc_id,
                    "page": r.page,
                    "embedder": cfg.vision.embedder,
                    "gpu_dtype": dtype,
                    "seconds": round(time.time() - t1, 1),
                }
                _append_jsonl(fallback_log, rec)
                earlier.append(rec)
                log.warning(
                    "%s p%d: %s returned NaN/inf, recomputed in float32 on the CPU in %.0f s "
                    "(%d of at most %d)",
                    r.doc_id,
                    r.page,
                    dtype,
                    rec["seconds"],
                    len(earlier),
                    limit,
                )
            cache.set(ns, r.key, multivector_to_cache(mv))
        done += len(batch)
        if done % 200 < step:
            log.info("%s: %d/%d pages", cfg.vision.embedder, done, len(rows))
    report = {
        "embedder": cfg.vision.embedder,
        "hf_id": vm.hf_id,
        "device": device,
        "dtype": dtype,
        "device_map": vm.device_map if device == "cuda" else device,
        "namespace": ns,
        "pages": len(rows),
        "seconds": round(time.time() - t0, 1),
        # pages whose float16 vectors were NaN/inf, cached from CPU float32 (all runs so far)
        "cpu_float32_fallback": {
            "pages": len(earlier),
            "limit": limit,
            "seconds": round(sum(float(e.get("seconds", 0)) for e in earlier), 1),
            "list": [f"{e['doc_id']} p{e['page']}" for e in earlier],
        },
    }
    out = _tables() / f"embed_pages_{cfg.vision.embedder}.json"
    out.write_text(json.dumps(report, indent=1), "utf-8")
    return report


# ---------------------------------------------------------------------------------------
# GPU vs CPU
# ---------------------------------------------------------------------------------------


def _cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return (a * b).sum(axis=1)


def validate(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    only: list[str] | None = None,
    cache: ContentCache | None = None,
    text_factory: Any = None,
    vision_factory: Any = None,
) -> dict[str, Any]:
    """Recompute the saved samples on the CPU and compare with the cached GPU vectors.

    ``only``: "text" and/or page-embedder names (default: everything sampled). Passes when every
    text vector and the mean patch cosine of every page reach ``offload.min_cosine``.
    """
    cfg = load_config(base, inline=inline)
    cache = cache if cache is not None else get_cache()
    vdir = _validate_dir(cfg)
    results: dict[str, Any] = {"min_cosine": cfg.offload.min_cosine, "checks": []}
    by_model: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if only is None or "text" in only:
        for path in sorted(vdir.glob("text-*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                by_model.setdefault((r["embedder"], r["max_length"]), []).append(r)
    for (name, max_length), rows in sorted(by_model.items()):
        first = rows[0]
        job = TextJob(name, name, first["hf_id"], first["dim"], first["normalize"], "", max_length)
        make = text_factory or _text_embedder
        cpu = make(job, 8, "cpu", ContentCache(directory=vdir / "cpu-cache"))
        cached = [cache.get(embedding_namespace(first["hf_id"]), r["key"]) for r in rows]
        keep = [(r, c) for r, c in zip(rows, cached, strict=True) if c is not None]
        gpu = np.stack([np.frombuffer(c, dtype=np.float32) for _, c in keep])
        ref = cpu._embed([r["input"] for r, _ in keep], "")
        cos = _cos_rows(gpu, ref)
        results["checks"].append(
            {
                "what": f"text {name} (max_length {max_length})",
                "n": len(keep),
                "not_cached": len(rows) - len(keep),
                "min": float(cos.min()),
                "mean": float(cos.mean()),
                "passed": bool(cos.min() >= cfg.offload.min_cosine) and len(keep) == len(rows),
            }
        )
    for path in sorted(vdir.glob("pages-*.jsonl")):
        name = path.stem.removeprefix("pages-")
        if only is not None and name not in only:
            continue
        rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
        if not rows:
            continue
        vcfg = load_config(base, inline=_vision_cfg(base, inline, name))
        make_v = vision_factory or (
            lambda vc=vcfg: ColPaliEmbedder(vc.vision_embedder_model, batch_size=1, device="cpu")
        )
        cpu_v = make_v()
        patch_means: list[float] = []
        worst_patch: float | None = None
        missing = nonfinite = mismatched = fell_back = 0
        # float32 GPU vectors must match the CPU's; float16/bfloat16 ones (the dtype vision-bench
        # selected when float32 did not run) are held to the reduced-precision threshold
        gpu_dtype = rows[0]["namespace"].rpartition("@")[2] if "@" in rows[0]["namespace"] else ""
        float32 = rows[0]["namespace"] == vision_namespace(vcfg.vision_embedder_model.hf_id)
        # a sampled page whose float16 vectors overflowed was cached from CPU float32: comparing
        # it would measure nothing, so it is counted apart (only pages of this dtype's run)
        fallback = {
            e["key"]
            for e in _read_jsonl(vdir / f"fallback-{name}.jsonl")
            if not float32 and e.get("gpu_dtype") == gpu_dtype
        }
        for r in rows:
            if r["key"] in fallback:
                fell_back += 1
                continue
            hit = cache.get(r["namespace"], r["key"])
            if hit is None:
                missing += 1
                continue
            gpu_mv = multivector_from_cache(hit)
            img = Image.open(page_image_path(r["doc_id"], r["page"], vcfg.ingest.dpi)).convert(
                "RGB"
            )
            cpu_mv = cpu_v.embed_images([img])[0]
            if not (np.isfinite(gpu_mv).all() and np.isfinite(cpu_mv).all()):
                nonfinite += 1
                continue
            mismatched += len(gpu_mv) != len(cpu_mv)
            n = min(len(gpu_mv), len(cpu_mv))
            cos = _cos_rows(gpu_mv[:n], cpu_mv[:n])
            patch_means.append(float(cos.mean()))
            worst_patch = min(float(cos.min()), worst_patch if worst_patch is not None else 1.0)
        threshold = cfg.offload.min_cosine if float32 else cfg.offload.min_cosine_half
        worst = min(patch_means) if patch_means else None
        results["checks"].append(
            {
                "what": f"pages {name}" + ("" if float32 else f" ({gpu_dtype} vs CPU float32)"),
                "n": len(patch_means),
                "not_cached": missing,
                "nonfinite": nonfinite,
                "cpu_fallback": fell_back,
                "patch_count_mismatch": mismatched,
                "min": worst,
                "mean": float(np.mean(patch_means)) if patch_means else None,
                "min_patch": worst_patch,
                "threshold": threshold,
                "passed": worst is not None
                and worst >= threshold
                and not missing
                and not nonfinite
                and not mismatched,
            }
        )
    results["passed"] = all(c["passed"] is not False for c in results["checks"])
    _write_validation(results)
    return results


def page_check_embedder(what: str) -> str | None:
    """``colqwen2.5`` for ``pages colqwen2.5`` and ``pages colqwen2.5 (float16 vs CPU float32)``."""
    parts = what.split()
    return parts[1] if len(parts) > 1 and parts[0] == "pages" else None


def supersede_page_checks(merged: dict[str, Any], what: str) -> None:
    """A new page check of an embedder replaces its earlier checks in another dtype: they move
    to ``superseded`` (kept on record, no longer counted), e.g. ColQwen2.5's failed float16 check
    once its float32 vectors are checked (PROGRESS.md D56)."""
    name = page_check_embedder(what)
    if name is None:
        return
    for older in [w for w in merged["checks"] if w != what and page_check_embedder(w) == name]:
        merged.setdefault("superseded", {})[older] = merged["checks"].pop(older)


def _write_validation(results: dict[str, Any]) -> None:
    out = _tables()
    previous = out / "embed_validation.json"
    merged: dict[str, Any] = {"min_cosine": results["min_cosine"], "checks": {}}
    if previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        merged["checks"] = old.get("checks", {})
        if old.get("superseded"):
            merged["superseded"] = old["superseded"]
    for c in results["checks"]:
        supersede_page_checks(merged, c["what"])
        merged["checks"][c["what"]] = c
    merged["passed"] = all(c["passed"] is not False for c in merged["checks"].values())
    previous.write_text(json.dumps(merged, indent=1), "utf-8")
    lines = [
        "# GPU vs CPU embeddings",
        "",
        "Cosine between the cached GPU vectors and the same inputs recomputed on the CPU in "
        f"float32 (threshold {results['min_cosine']}; pages: mean patch cosine per page, its "
        "minimum over the pages; float16 page vectors: their own threshold; worst patch: the "
        "lowest single-patch cosine, for information).",
        "",
        "| check | n | not cached | NaN/inf | min | mean | worst patch | threshold | passed |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in merged["checks"].values():
        fmt = lambda v: "-" if v is None else f"{v:.6f}"  # noqa: E731
        passed = {True: "yes", False: "**no**", None: "-"}[c["passed"]]
        lines.append(
            f"| {c['what']} | {c['n']} | {c['not_cached']} | {c.get('nonfinite', '-')} "
            f"| {fmt(c['min'])} | {fmt(c['mean'])} | {fmt(c.get('min_patch'))} "
            f"| {c.get('threshold', results['min_cosine'])} | {passed} |"
        )
    fell_back = {
        c["what"]: c["cpu_fallback"] for c in merged["checks"].values() if c.get("cpu_fallback")
    }
    for what, k in fell_back.items():
        lines.append(
            f"\n{what}: {k} sampled page(s) left out of n: their float16 vectors were NaN/inf, "
            "so they were computed in float32 on the CPU (embed_pages report, cpu_float32_fallback)."
        )
    for what, c in (merged.get("superseded") or {}).items():
        mn = "-" if c.get("min") is None else f"{c['min']:.6f}"
        lines.append(
            f"\nSuperseded by a later check of the same embedder (kept on record, not counted): "
            f"{what}, n={c.get('n')}, min {mn}, threshold {c.get('threshold')}, "
            f"passed {c.get('passed')}."
        )
    (out / "embed_validation.md").write_text("\n".join(lines) + "\n", "utf-8")


# ---------------------------------------------------------------------------------------
# Page embedder benchmark
# ---------------------------------------------------------------------------------------

BENCH_CANDIDATES: list[dict[str, str]] = [
    {"embedder": "colsmol-256m", "cuda_dtype": "float32", "device_map": "single"},
    {"embedder": "colqwen2.5", "cuda_dtype": "float32", "device_map": "auto"},
    {"embedder": "colqwen2.5", "cuda_dtype": "float16", "device_map": "single"},
]


def _bench_label(cand: dict[str, str]) -> str:
    return f"{cand['embedder']} {cand['cuda_dtype']} ({cand['device_map']})"


def gpu_vision_batch(cfg: PipelineConfig, vm: VisionEmbedderModelConfig) -> int:
    """Pages per GPU batch: fewer for a model spread over the GPUs (``device_map`` auto)."""
    if vm.device_map == "auto":
        return cfg.offload.gpu_vision_batch_size_spread
    return cfg.offload.gpu_vision_batch_size


def sample_pages(cfg: PipelineConfig, n: int) -> list[tuple[str, int, Path]]:
    """``n`` pages spread evenly over the pipeline B/C documents (deterministic)."""
    pages = [
        (pd.doc.doc_id, pg.page, page_image_path(pd.doc.doc_id, pg.page, cfg.ingest.dpi))
        for pd in vision_subset(cfg, load_parsed_corpus(cfg))
        for pg in pd.pages
    ]
    if not pages:
        return []
    step = max(len(pages) / n, 1.0)
    return [pages[int(i * step)] for i in range(min(n, len(pages)))]


def _gpu_memory() -> list[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return [
                round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return []


def _free_gpu() -> None:
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            for i in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(i)
    except Exception:
        pass


def vision_bench(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    n_pages: int = 24,
    candidates: list[dict[str, str]] | None = None,
    embedder_factory: Any = None,
    only: list[str] | None = None,
) -> dict[str, Any]:
    """Time each candidate on the same pages; report NaN/inf, memory and the full-corpus time.
    ``only``: the candidates whose label starts with one of these (``"colqwen2.5 float32"``), so
    a session that must run in float32 never falls back on another dtype."""
    cfg = load_config(base, inline=inline)
    todo = [
        c
        for c in candidates or BENCH_CANDIDATES
        if not only or any(_bench_label(c).startswith(o) for o in only)
    ]
    if not todo:
        raise ValueError(f"no vision-bench candidate matches {only}")
    pages = sample_pages(cfg, n_pages)
    total_pages = sum(len(pd.pages) for pd in vision_subset(cfg, load_parsed_corpus(cfg)))
    images = [Image.open(p).convert("RGB") for _, _, p in pages]
    runs: list[dict[str, Any]] = []
    outputs: dict[str, list[np.ndarray]] = {}
    for cand in todo:
        label = _bench_label(cand)
        vm = cfg.models.vision_embedders[cand["embedder"]].model_copy(
            update={"cuda_dtype": cand["cuda_dtype"], "device_map": cand["device_map"]}
        )
        row: dict[str, Any] = {"candidate": label, **cand, "hf_id": vm.hf_id, "pages": len(images)}
        _free_gpu()
        try:
            check_deadline(f"vision bench ({label})")
            t0 = time.time()
            emb = (
                embedder_factory(vm)
                if embedder_factory
                else ColPaliEmbedder(vm, batch_size=gpu_vision_batch(cfg, vm))
            )
            emb.embed_images(images[:1])  # load + warm-up
            row["load_seconds"] = round(time.time() - t0, 1)
            t1 = time.time()
            mvs = emb.embed_images(images)
            per_page = (time.time() - t1) / max(len(images), 1)
            bad = sum(1 for mv in mvs if not np.isfinite(mv).all())
            row.update(
                {
                    "seconds_per_page": round(per_page, 3),
                    "full_corpus_hours": round(per_page * total_pages / 3600, 2),
                    "nonfinite_pages": bad,
                    "patches_per_page": round(float(np.mean([len(m) for m in mvs])), 1),
                    "gpu_peak_gib": _gpu_memory(),
                    "status": "ok" if bad == 0 else "NaN/inf",
                }
            )
            outputs[label] = mvs
            del emb
        except TimeBudgetStop:
            raise
        except Exception as e:  # OOM, unsupported dtype: recorded, the next candidate runs
            row.update({"status": f"error: {type(e).__name__}: {str(e)[:300]}"})
        runs.append(row)
    fp32 = next((k for k in outputs if k.startswith("colqwen2.5 float32")), None)
    fp16 = next((k for k in outputs if k.startswith("colqwen2.5 float16")), None)
    agreement: float | None = None
    if fp32 and fp16:
        page_cos = [
            float(_cos_rows(a[: min(len(a), len(b))], b[: min(len(a), len(b))]).mean())
            for a, b in zip(outputs[fp32], outputs[fp16], strict=True)
            if np.isfinite(b).all()
        ]
        agreement = float(np.mean(page_cos)) if page_cos else None
    # what every later GPU use of each embedder runs with (docrag.index.vision_runtime, which
    # derives it from "runs" again when it reads this file)
    out = _tables()
    # a benchmark limited by ``only`` replaces every earlier run of the embedders it covers (in
    # any dtype: ColQwen2.5's float16 run is no longer a candidate once float32 is re-run); the
    # other embedders' runs are kept, and the replaced ones stay on record under "superseded"
    superseded: list[dict[str, Any]] = []
    previous = out / "vision_bench.json"
    if only and previous.exists():
        old = json.loads(previous.read_text(encoding="utf-8"))
        covered = {c["embedder"] for c in todo}
        superseded = [
            *(old.get("superseded") or []),
            *(r for r in old.get("runs") or [] if r.get("embedder") in covered),
        ]
        runs = [r for r in old.get("runs") or [] if r.get("embedder") not in covered] + runs
    selected = select(runs)
    report: dict[str, Any] = {
        "pages": [f"{d} p{p}" for d, p, _ in pages],
        "total_pages": total_pages,
        "runs": runs,
        "selected": selected,
        "colqwen_fp16_vs_fp32_mean_patch_cosine": agreement,
    }
    if superseded:
        report["superseded"] = superseded
    previous.write_text(json.dumps(report, indent=1), "utf-8")
    lines = [
        "# Page embedders on the GPU",
        "",
        f"{len(pages)} pages spread over the pipeline B/C documents; the full corpus has "
        f"{total_pages:,} pages. Time per page after loading and one warm-up page.",
        "",
        "| candidate | status | s/page | full corpus | NaN/inf pages | patches/page | GPU peak GiB |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(
            f"| {r['candidate']} | {r['status']} | {r.get('seconds_per_page', '-')} | "
            f"{r.get('full_corpus_hours', '-')} h | {r.get('nonfinite_pages', '-')} | "
            f"{r.get('patches_per_page', '-')} | {r.get('gpu_peak_gib', '-')} |"
        )
    lines += [
        "",
        "Selected for every later GPU use (float32 first, then the fastest working): "
        + ("; ".join(f"{name}: {s['candidate']}" for name, s in selected.items()) or "none")
        + ".",
    ]
    if agreement is not None:
        lines += ["", f"ColQwen2.5 float16 vs float32, mean patch cosine: {agreement:.5f}."]
    if superseded:
        lines += [
            "",
            "Superseded by a later benchmark of the same embedder (kept on record, not selected):",
        ]
        lines += [f"- {r.get('candidate')}: {r.get('status')}" for r in superseded]
    (out / "vision_bench.md").write_text("\n".join(lines) + "\n", "utf-8")
    return report

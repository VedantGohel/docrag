"""``docrag embed-export``: every text (and page image) the sweep's indexes will embed that is not
in the local embedding cache yet, as parquet shards plus a manifest for the Kaggle notebook.

The texts are produced by the same code the indexer runs (``chunk_document`` + ``embeddable``
under each of the 13 index configs), and each row carries the exact string the model receives
(``doc_prefix`` + text) and its cache key, so the GPU vectors land exactly where
``docrag index --all-arms`` looks for them.

Semantic chunking decides chunk boundaries from sentence embeddings. A filing whose sentence
vectors are not cached yet contributes its sentences now and its semantic chunks to the next
export (after the import), so nothing is chunked with vectors other than the ones the index will
use. The manifest records how many filings are waiting for that second round.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from docrag.config import DEFAULT_BASE_CONFIG, PipelineConfig, get_settings, load_config
from docrag.index.chunking import Tokenizer, chunk_document, embeddable
from docrag.index.embedders import embedding_key, embedding_namespace, resolve_device
from docrag.index.index_plan import sweep_configs, text_indexes
from docrag.index.vision_index import page_key, vision_namespace, vision_subset
from docrag.index.vision_runtime import effective_dtype, vision_runtime
from docrag.ingest.pipeline import load_parsed_corpus
from docrag.ingest.render import page_image_path
from docrag.offload.common import (
    DTYPE,
    FORMAT,
    MANIFEST,
    TEXT_LIBRARIES,
    VISION_LIBRARIES,
    adapter_base_model,
    effective_max_length,
    library_versions,
    model_revision,
    native_max_seq_length,
    new_run_id,
    offload_root,
    update_state,
    write_json,
)
from docrag.schemas import ParsedDocument
from docrag.utils.cache import ContentCache, get_cache
from docrag.utils.logging import get_logger

log = get_logger(__name__)

TRUNCATION = (
    "sentence-transformers truncates each input to max_seq_length tokens (special tokens "
    "included); max_seq_length = min(embedder.max_length, the model's own max_seq_length)"
)


@dataclass
class TextJob:
    name: str
    embedder: str
    hf_id: str
    dim: int
    normalize: bool
    doc_prefix: str
    max_length: int
    texts: dict[str, str] = field(default_factory=dict)  # cache key -> exact model input
    indexes: dict[str, list[str]] = field(default_factory=dict)  # index signature -> arms
    n_seen: int = 0  # distinct texts these indexes embed, cached or not


@dataclass
class TextCollection:
    jobs: dict[str, TextJob]
    pending_semantic: dict[str, list[str]]  # index signature -> filings waiting for round 2
    parse_signatures: list[str]


class _CachedOrMissing:
    """Embed function for semantic chunking during export: cached sentence vectors, and a record
    of the sentences that are not cached yet (their filing's chunks wait for the next export)."""

    def __init__(self, cache: ContentCache, job: TextJob) -> None:
        self.cache, self.job = cache, job
        self.ns = embedding_namespace(job.hf_id)
        self.missing: dict[str, str] = {}

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.job.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            encode_input = self.job.doc_prefix + t
            key = embedding_key(encode_input, self.job.max_length)
            hit = self.cache.get(self.ns, key)
            if hit is None:
                self.missing[key] = encode_input
            else:
                out[i] = np.frombuffer(hit, dtype=np.float32)
        return out


def _job_for(cfg: PipelineConfig, jobs: dict[str, TextJob]) -> TextJob:
    name, sel, m = cfg.embedder.name, cfg.embedder, cfg.embedder_model
    for job in jobs.values():
        if job.embedder == name and job.max_length == sel.max_length:
            return job
    job_name = (
        name if not any(j.embedder == name for j in jobs.values()) else f"{name}-L{sel.max_length}"
    )
    job = TextJob(job_name, name, m.hf_id, m.dim, m.normalize, m.doc_prefix, sel.max_length)
    jobs[job_name] = job
    return job


def collect_texts(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    stub: bool = False,
    cache: ContentCache | None = None,
) -> TextCollection:
    cache = cache if cache is not None else get_cache()
    jobs: dict[str, TextJob] = {}
    pending: dict[str, list[str]] = {}
    corpora: dict[str, list[ParsedDocument]] = {}
    seen: dict[str, set[str]] = {}
    for sig, (arms, cfg) in text_indexes(base, inline).items():
        psig = cfg.parse_signature()
        if psig not in corpora:
            # Raises when the (real) enrichment is missing; --stub reads the stub-enriched parse.
            corpora[psig] = load_parsed_corpus(cfg, stub=stub)
        job = _job_for(cfg, jobs)
        job.indexes[sig] = arms
        ns = embedding_namespace(job.hf_id)
        tok = Tokenizer(cfg.chunking.tokenizer)
        job_seen = seen.setdefault(job.name, set())

        def add(text: str, job: TextJob = job, ns: str = ns, job_seen: set[str] = job_seen) -> None:
            encode_input = job.doc_prefix + text
            key = embedding_key(encode_input, job.max_length)
            if key in job_seen:
                return
            job_seen.add(key)
            job.n_seen += 1
            if (ns, key) not in cache:
                job.texts[key] = encode_input

        for pd in corpora[psig]:
            if cfg.chunking.strategy == "semantic":
                rec = _CachedOrMissing(cache, job)
                chunks = chunk_document(pd, cfg.chunking, cfg.ingest, tok, embed_fn=rec)
                for key, encode_input in rec.missing.items():
                    if key not in job_seen:
                        job_seen.add(key)
                        job.n_seen += 1
                        job.texts[key] = encode_input
                if rec.missing:
                    pending.setdefault(sig, []).append(pd.doc.doc_id)
                    continue  # boundaries need the real sentence vectors: next export
            else:
                chunks = chunk_document(pd, cfg.chunking, cfg.ingest, tok)
            for c in embeddable(chunks):
                add(c.text)
        log.info(
            "embed-export: index %s (%s): %d texts to embed so far for %s",
            sig,
            ", ".join(arms[:3]) + ("..." if len(arms) > 3 else ""),
            len(job.texts),
            job.name,
        )
    return TextCollection(jobs, pending, sorted(corpora))


@dataclass
class PageRow:
    key: str
    doc_id: str
    page: int
    path: Path


def collect_pages(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    stub: bool = False,
    cache: ContentCache | None = None,
    device: str | None = None,
) -> tuple[PipelineConfig | None, list[PageRow]]:
    """Page images of the pipeline B/C document subset whose multivectors are not cached in
    the dtype the embedder runs in on ``device`` (on a GPU: the one vision-bench selected)."""
    cache = cache if cache is not None else get_cache()
    vision = [c for _, c in sweep_configs(base, inline) if c.pipeline in ("B", "C")]
    if not vision:
        return None, []
    cfg = vision[0]
    device = device or resolve_device(get_settings().docrag_device)
    vm = vision_runtime(cfg, device)
    model_id = vm.hf_id
    ns = vision_namespace(model_id, effective_dtype(vm, device))
    rows: list[PageRow] = []
    missing_images: list[str] = []
    seen: set[str] = set()
    for pd in vision_subset(cfg, load_parsed_corpus(cfg, stub=stub)):
        for pg in pd.pages:
            path = page_image_path(pd.doc.doc_id, pg.page, cfg.ingest.dpi)
            if not path.exists():
                missing_images.append(f"{pd.doc.doc_id} p{pg.page}")
                continue
            key = page_key(model_id, path.read_bytes())
            if key in seen or (ns, key) in cache:
                continue
            seen.add(key)
            rows.append(PageRow(key, pd.doc.doc_id, pg.page, path))
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} page images missing (e.g. {missing_images[:3]}); they are "
            "rendered by the layout pass (docrag ingest --stub)"
        )
    return cfg, rows


def _write_parquet(path: Path, columns: dict[str, list[Any]]) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, compression="zstd")
    data = path.read_bytes()
    n = len(next(iter(columns.values())))
    return {"file": path.name, "n": n, "sha256": hashlib.sha256(data).hexdigest()}


def export_offload(
    base: Path = DEFAULT_BASE_CONFIG,
    inline: dict[str, Any] | None = None,
    stub: bool = False,
    vision: bool | None = None,
    run_id: str | None = None,
    cache: ContentCache | None = None,
) -> Path | None:
    """Write ``<offload.dir>/<run-id>/input/`` (manifest + shards). Returns the run directory, or
    None when everything is already cached. ``vision=None`` includes the page images only when
    the pipeline B/C subset is chosen (``vision.doc_ids`` or ``vision.max_docs``)."""
    cfg = load_config(base, inline=inline)
    cache = cache if cache is not None else get_cache()
    texts = collect_texts(base, inline, stub, cache)
    subset_chosen = bool(cfg.vision.doc_ids or cfg.vision.max_docs)
    if vision and not subset_chosen:
        raise ValueError(
            "vision.doc_ids (or vision.max_docs) is not set: the page images are exported for "
            "the chosen pipeline B/C subset only"
        )
    vcfg, pages = (
        collect_pages(base, inline, stub, cache)
        if (vision or (vision is None and subset_chosen))
        else (None, [])
    )
    n_texts = sum(len(j.texts) for j in texts.jobs.values())
    if not n_texts and not pages:
        log.info("embed-export: every text and page is already in the embedding cache")
        return None
    run_id = run_id or new_run_id()
    run_dir = offload_root(cfg) / run_id
    inp = run_dir / "input"
    o = cfg.offload
    manifest: dict[str, Any] = {
        "format": FORMAT,
        "run_id": run_id,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "stub": stub,
        "base_config": str(base),
        "inline": inline or {},
        "parse_signatures": texts.parse_signatures,
        "pending_semantic": {k: len(v) for k, v in texts.pending_semantic.items()},
        "libraries": library_versions(TEXT_LIBRARIES + (VISION_LIBRARIES if pages else ())),
        "settings": {
            "dtype": DTYPE,
            "gpu_batch_size": o.gpu_batch_size,
            "gpu_vision_batch_size": o.gpu_vision_batch_size,
            "time_budget_s": round(o.time_budget_hours * 3600),
            "torch_index_urls": o.torch_index_urls,
        },
        "text": [],
        "vision": None,
    }
    for job in texts.jobs.values():
        if not job.texts:
            continue
        native = native_max_seq_length(job.hf_id)
        entry: dict[str, Any] = {
            "job": job.name,
            "embedder": job.embedder,
            "hf_id": job.hf_id,
            "revision": model_revision(job.hf_id),
            "dim": job.dim,
            "normalize": job.normalize,
            "doc_prefix": job.doc_prefix,
            "max_length": job.max_length,
            "native_max_seq_length": native,
            "effective_max_seq_length": effective_max_length(job.max_length, native),
            "truncation": TRUNCATION,
            "namespace": embedding_namespace(job.hf_id),
            "key": "sha256 content_key(encode input incl. prefix, max_length)",
            "indexes": job.indexes,
            "n_distinct": job.n_seen,
            "n_texts": len(job.texts),
            "shards": [],
        }
        items = sorted(job.texts.items())
        for i in range(0, len(items), o.shard_texts):
            part = items[i : i + o.shard_texts]
            entry["shards"].append(
                _write_parquet(
                    inp / f"text__{job.name}__{i // o.shard_texts:05d}.parquet",
                    {"key": [k for k, _ in part], "text": [t for _, t in part]},
                )
            )
        manifest["text"].append(entry)
    if pages and vcfg is not None:
        vm = vcfg.vision_embedder_model
        base_model = adapter_base_model(vm.hf_id)
        ventry: dict[str, Any] = {
            "embedder": vcfg.vision.embedder,
            "hf_id": vm.hf_id,
            "revision": model_revision(vm.hf_id),
            "base_model": {"hf_id": base_model, "revision": model_revision(base_model)}
            if base_model
            else None,
            "arch": vm.arch,
            "dim": vm.dim,
            "dpi": vcfg.ingest.dpi,
            "image_max_side": vcfg.vision.image_max_side,
            "preprocessing": "Image.open(png).convert('RGB') -> the colpali processor's "
            "process_images (it resizes); vision.image_max_side applies to images sent to "
            "the VLM answerer, not to page embeddings",
            "namespace": vision_namespace(vm.hf_id, vm.cuda_dtype),
            "key": "sha256 content_key('page', hf_id, png file bytes)",
            "doc_ids": sorted({p.doc_id for p in pages}),
            "n_pages": len(pages),
            "shards": [],
        }
        for i in range(0, len(pages), o.shard_pages):
            page_part = pages[i : i + o.shard_pages]
            ventry["shards"].append(
                _write_parquet(
                    inp / f"vision__{i // o.shard_pages:05d}.parquet",
                    {
                        "key": [p.key for p in page_part],
                        "doc_id": [p.doc_id for p in page_part],
                        "page": [p.page for p in page_part],
                        "png": [p.path.read_bytes() for p in page_part],
                    },
                )
            )
        manifest["vision"] = ventry
    write_json(inp / MANIFEST, manifest)
    update_state(
        run_dir,
        exported_at=manifest["created_at"],
        stub=stub,
        n_texts={e["job"]: e["n_texts"] for e in manifest["text"]},
        n_pages=len(pages),
        pending_semantic=sum(manifest["pending_semantic"].values()),
    )
    log.info(
        "embed-export: %s texts and %d pages -> %s",
        {e["job"]: e["n_texts"] for e in manifest["text"]},
        len(pages),
        inp,
    )
    return run_dir

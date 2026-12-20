"""Pipeline B: vision-native page retrieval with a late-interaction (multi-vector) embedder.

Page images are embedded into ``[n_patches, dim]`` matrices with a ColPali-family model
(``models.vision_embedders.<name>``) and stored in one float32 page file per index, searched
by exact MaxSim (``docrag.index.page_file``; until D63 an embedded Qdrant multivector
collection, which needed ~47 GB of RAM to reopen the full ColSmol index). On CPU-only hosts
``vision.max_docs`` restricts the indexed subset.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from docrag.config import PipelineConfig, VisionEmbedderModelConfig, get_settings
from docrag.index.embedders import EMBED_STATS, HashEmbedder, resolve_device
from docrag.index.page_file import (
    FORMAT,
    PageFile,
    PageFileError,
    PageFileWriter,
    peak_rss_mb,
    read_manifest,
)
from docrag.index.store import dir_size_bytes, read_jsonl, write_jsonl
from docrag.index.vision_runtime import effective_dtype, vision_runtime
from docrag.ingest.layout import clean_text, page_texts
from docrag.ingest.render import page_image_path, render_document
from docrag.ingest.textrepair import repair_mojibake
from docrag.schemas import Chunk, ParsedDocument, RetrievedItem
from docrag.utils.cache import content_key, get_cache
from docrag.utils.logging import get_logger

log = get_logger(__name__)


def vision_namespace(hf_id: str, dtype: str = "float32") -> str:
    """Cache namespace of a page embedder's multivectors (shared with the GPU offload).
    float32 vectors (CPU, or a GPU in float32) share one namespace; other dtypes are kept apart."""
    return f"vemb:{hf_id}" if dtype == "float32" else f"vemb:{hf_id}@{dtype}"


def embedder_namespace(embedder: Any) -> str:
    """The namespace of the vectors this embedder produces (its model id and effective dtype)."""
    return vision_namespace(embedder.model_id, getattr(embedder, "effective_dtype", "float32"))


def page_key(hf_id: str, image_bytes: bytes) -> str:
    """Cache key of a page's multivector: the page image file's bytes and the model id."""
    return content_key("page", hf_id, image_bytes)


def multivector_to_cache(mv: np.ndarray) -> dict[str, Any]:
    a = np.ascontiguousarray(mv, dtype=np.float32)
    return {"shape": list(a.shape), "vec": a.tobytes()}


def multivector_from_cache(value: dict[str, Any]) -> np.ndarray:
    return np.frombuffer(value["vec"], dtype=np.float32).reshape(value["shape"])


class HalfPrecisionPages(RuntimeError):
    """Page vectors in float16/bfloat16 are never indexed or queried: they stay out of every
    reported result (ColQwen2.5 float16 failed its check against CPU float32, PROGRESS.md D56)."""


def outputs_to_input_device(model: Any) -> Any:
    """Spread over two GPUs, colpali's ColQwen2.5 projects the last hidden states on the GPU
    holding the last layers, then multiplies them by the attention mask, which stays where the
    inputs were sent (``model.device``, the first GPU): "Expected all tensors to be on the same
    device ... cuda:1 and cuda:0" (vision-bench, Session A, PROGRESS.md D51). A forward hook moves
    the projection's output to the inputs' device before that product. Returns the hook handle,
    or None for a model without that head."""
    head = getattr(model, "custom_text_proj", None)
    if head is None:
        return None
    target = model.device
    return head.register_forward_hook(lambda _module, _args, out: out.to(target))


class VisionEmbedder(Protocol):
    model_id: str
    dim: int

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]: ...

    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]: ...


class ColPaliEmbedder:
    """colpali-engine backed embedder; architecture class chosen from ``arch`` in config."""

    def __init__(
        self, model_cfg: VisionEmbedderModelConfig, batch_size: int = 2, device: str | None = None
    ) -> None:
        self.model_cfg = model_cfg
        self.model_id = model_cfg.hf_id
        self.dim = model_cfg.dim
        self.batch_size = batch_size
        self.device = device or resolve_device(get_settings().docrag_device)
        # float32 on the CPU; on a GPU the configured dtype (float32 by default: a T4 has no
        # bfloat16 and float16 can overflow, so the GPU vectors match the CPU's)
        self.effective_dtype = model_cfg.cuda_dtype if self.device == "cuda" else "float32"
        self._model: Any = None
        self._proc: Any = None
        self._head_hook: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from colpali_engine import models as cm

        arch = self.model_cfg.arch
        classes = {
            "idefics3": ("ColIdefics3", "ColIdefics3Processor"),
            "qwen2": ("ColQwen2", "ColQwen2Processor"),
            "qwen2_5": ("ColQwen2_5", "ColQwen2_5_Processor"),
            "paligemma": ("ColPali", "ColPaliProcessor"),
        }
        if arch not in classes:
            raise ValueError(f"unknown vision arch {arch}")
        mcls, pcls = (getattr(cm, n) for n in classes[arch])
        dtype = getattr(torch, self.effective_dtype)
        device_map = (
            "auto" if self.device == "cuda" and self.model_cfg.device_map == "auto" else self.device
        )
        log.info(
            "loading vision embedder %s (%s) on %s (%s, device_map %s)",
            self.model_id,
            arch,
            self.device,
            self.effective_dtype,
            device_map,
        )
        self._model = mcls.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map=device_map,
            cache_dir=str(get_settings().models_dir / "hf"),
        ).eval()
        if device_map == "auto":
            self._head_hook = outputs_to_input_device(self._model)
        self._proc = pcls.from_pretrained(
            self.model_id, cache_dir=str(get_settings().models_dir / "hf")
        )

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        import torch

        self._load()
        out: list[np.ndarray] = []
        for i in range(0, len(images), self.batch_size):
            batch = self._proc.process_images(list(images[i : i + self.batch_size])).to(
                self._model.device
            )
            with torch.no_grad():
                embs = self._model(**batch)
            for e in embs:
                out.append(e.float().cpu().numpy())
        return out

    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]:
        import torch

        self._load()
        batch = self._proc.process_queries(list(queries)).to(self._model.device)
        with torch.no_grad():
            embs = self._model(**batch)
        return [e.float().cpu().numpy() for e in embs]


class HashVisionEmbedder:
    """Offline stand-in: hashes the page *text* into a few pseudo-patch vectors (tests/CI)."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.model_id = "hash-vision"
        self._h = HashEmbedder(dim=dim)
        self._texts: dict[int, str] = {}

    def attach_text(self, image: Image.Image, text: str) -> None:
        self._texts[id(image)] = text

    def embed_images(self, images: Sequence[Image.Image]) -> list[np.ndarray]:
        out = []
        for img in images:
            text = self._texts.get(id(img), "")
            words = re.findall(r"\S+", text)
            parts = [" ".join(words[i : i + 40]) for i in range(0, max(len(words), 1), 40)] or [""]
            out.append(self._h.embed_docs(parts))
        return out

    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]:
        return [self._h.embed_queries([q]) for q in queries]


def get_vision_embedder(
    cfg: PipelineConfig, stub: bool = False, device: str | None = None
) -> VisionEmbedder:
    """The page embedder for indexing and queries; on a GPU in the dtype and placement
    vision-bench selected, so it finds the vectors Session A cached in that dtype. Only float32:
    a selection in float16/bfloat16 is refused (``HalfPrecisionPages``, PROGRESS.md D56)."""
    if stub or cfg.vision_embedder_model.backend == "stub":
        return HashVisionEmbedder(dim=cfg.vision_embedder_model.dim)
    device = device or resolve_device(get_settings().docrag_device)
    vm = vision_runtime(cfg, device)
    dtype = effective_dtype(vm, device)
    if dtype != "float32":
        raise HalfPrecisionPages(
            f"{cfg.vision.embedder}: vision-bench selected {dtype} on the GPU; page vectors in "
            "half precision are kept out of every result (PROGRESS.md D56): compute and check "
            "this embedder's pages in float32 first"
        )
    return ColPaliEmbedder(vm, batch_size=cfg.vision.batch_size, device=device)


# ---------------------------------------------------------------------------------------
# Index build / load
# ---------------------------------------------------------------------------------------


def vision_subset(
    cfg: PipelineConfig, parsed_docs: Sequence[ParsedDocument]
) -> list[ParsedDocument]:
    """Documents pipeline B indexes: an explicit ``vision.doc_ids`` list, else the first
    ``vision.max_docs`` documents (sorted by doc id), else everything."""
    docs = sorted(parsed_docs, key=lambda p: p.doc.doc_id)
    if cfg.vision.doc_ids:
        wanted = set(cfg.vision.doc_ids)
        return [p for p in docs if p.doc.doc_id in wanted]
    if cfg.vision.max_docs:
        return docs[: cfg.vision.max_docs]
    return docs


def vision_dir(cfg: PipelineConfig, stub: bool = False) -> Path:
    """Vision index location; a stub (hash-vision) index lives apart, see ``index_dir``."""
    suffix = "-stub" if stub else ""
    return get_settings().index_root / "vision" / f"{cfg.vision_index_signature()}{suffix}"


def vision_collection(cfg: PipelineConfig, stub: bool = False) -> str:
    """The name the page index had as an embedded Qdrant collection (before D63)."""
    return f"docrag_vision_{cfg.vision_index_signature()}{'_stub' if stub else ''}"


def page_chunk_id(doc_id: str, page: int) -> str:
    return f"{doc_id}:page:{page}"


# Where each page embedder's cached vectors must come from (a JSON file written by the Kaggle
# runner from the session's `page_sources`, configs/kaggle.yaml): with it set, a page index is
# built only from those cached vectors, never by embedding a page (PROGRESS.md D63).
PAGE_SOURCES_ENV = "DOCRAG_PAGE_SOURCES"


class PageSourceError(RuntimeError):
    """The page vectors are not (all) from the session declared for this page embedder."""


def declared_page_source(cfg: PipelineConfig) -> dict[str, Any] | None:
    """The declared source of this config's page embedder, or None when none is declared."""
    path = os.environ.get(PAGE_SOURCES_ENV)
    if not path:
        return None
    sources = json.loads(Path(path).read_text(encoding="utf-8"))
    rec = sources.get(cfg.vision.embedder)
    if rec is None:
        raise PageSourceError(
            f"no source is declared for page embedder {cfg.vision.embedder} in {path} "
            f"(declared: {sorted(sources)})"
        )
    return dict(rec)


def _check_source_report(rec: dict[str, Any], namespace: str, model_id: str) -> None:
    rep = rec.get("report") or {}
    problems = []
    if rep.get("dtype") != "float32":
        problems.append(f"dtype {rep.get('dtype')!r}, not float32")
    if rep.get("namespace") != namespace or "@" in namespace:
        problems.append(f"namespace {rep.get('namespace')!r}, reading {namespace!r}")
    if rep.get("hf_id") != model_id:
        problems.append(f"model {rep.get('hf_id')!r}, indexing {model_id!r}")
    if (rep.get("cpu_float32_fallback") or {}).get("pages", 0):
        problems.append("pages recomputed on the CPU after a half-precision failure")
    if problems:
        raise PageSourceError(
            f"page vectors of {model_id} from session {rec.get('session')}: " + "; ".join(problems)
        )


def build_vision_index(
    cfg: PipelineConfig,
    parsed_docs: Sequence[ParsedDocument],
    stub: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Write the page index of this config: one float32 page file (``page_file``), pages in
    document-id then page-number order, each page's vectors from the content cache (computed
    with the page embedder only when missing, and never when a source is declared)."""
    out = vision_dir(cfg, stub)
    meta_path = out / "meta.json"
    docs = vision_subset(cfg, parsed_docs)
    expected = sum(len(p.pages) for p in docs)
    manifest = read_manifest(out)
    if (
        not force
        and meta_path.exists()
        and manifest is not None
        and manifest.get("n_pages") == expected
    ):
        try:
            PageFile(out)
        except PageFileError as e:
            log.warning("vision index %s: %s; rebuilding", cfg.vision_index_signature(), e)
        else:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            log.info(
                "vision index %s already built (%d pages)", cfg.vision_index_signature(), expected
            )
            return dict(meta)
    embedder = get_vision_embedder(cfg, stub=stub)
    namespace = embedder_namespace(embedder)
    source = None if stub else declared_page_source(cfg)
    if source is not None:
        _check_source_report(source, namespace, embedder.model_id)
    writer = PageFileWriter(out, cfg.vision_embedder_model.dim)
    t0 = time.time()
    page_chunks: list[Chunk] = []
    keys: set[str] = set()
    n_new = 0
    # Page multivectors are content-cached by image bytes (filled locally or by the GPU offload)
    cache = None if stub else get_cache()
    stats = EMBED_STATS.setdefault(f"vision:{embedder.model_id}", {"cached": 0, "embedded": 0})
    for pd in docs:
        texts = page_texts(pd.doc, cfg.corpus.max_pages_per_doc)
        if cfg.ingest.repair_mojibake:
            texts = {page: clean_text(repair_mojibake(t)) for page, t in texts.items()}
        render_document(pd.doc, cfg.ingest.dpi, cfg.corpus.max_pages_per_doc)
        vectors: dict[int, np.ndarray] = {}
        pending: list[tuple[int, Image.Image, str | None]] = []
        for pg in pd.pages:
            page_chunks.append(
                Chunk(
                    chunk_id=page_chunk_id(pd.doc.doc_id, pg.page),
                    doc_id=pd.doc.doc_id,
                    kind="page",
                    text=texts.get(pg.page, ""),
                    element_ids=[e.element_id for e in pd.elements if e.page == pg.page],
                    pages=[pg.page],
                    token_count=0,
                    order=pg.page,
                )
            )
            path = page_image_path(pd.doc.doc_id, pg.page, cfg.ingest.dpi)
            key = None
            if cache is not None:
                key = page_key(embedder.model_id, path.read_bytes())
                keys.add(key)
                hit = cache.get(namespace, key)
                if hit is not None:
                    vectors[pg.page] = multivector_from_cache(hit)
                    continue
            if source is not None:
                raise PageSourceError(
                    f"{pd.doc.doc_id} p{pg.page}: not in the cache ({namespace}); the page "
                    f"vectors must all come from session {source.get('session')}, so none is "
                    "computed here"
                )
            img = Image.open(path).convert("RGB")
            if isinstance(embedder, HashVisionEmbedder):
                embedder.attach_text(img, texts.get(pg.page, ""))
            pending.append((pg.page, img, key))
        stats["cached"] += len(vectors)
        for i in range(0, len(pending), 8):
            batch = pending[i : i + 8]
            mvs = embedder.embed_images([b[1] for b in batch])
            for (page, _img, key), mv in zip(batch, mvs, strict=True):
                if cache is not None and key is not None:
                    cache.set(namespace, key, multivector_to_cache(mv))
                vectors[page] = mv
            stats["embedded"] += len(batch)
            n_new += len(batch)
        for pg in pd.pages:
            writer.add(vectors[pg.page])
        log.info(
            "vision index: %s done (%d pages, %d new)", pd.doc.doc_id, len(pd.pages), len(pending)
        )
    if source is not None and len(keys) != int(source["report"]["pages"]):
        raise PageSourceError(
            f"{len(keys)} distinct page images in the index, but session {source.get('session')} "
            f"embedded {source['report']['pages']}: the cache is not that session's"
        )
    src_note: dict[str, Any] = (
        {k: source.get(k) for k in ("session", "slug", "origin", "commit", "started_at")}
        | {
            "report_sha256": source.get("report_sha256"),
            "report": {
                k: source["report"].get(k) for k in ("hf_id", "dtype", "namespace", "pages")
            },
        }
        if source is not None
        else {"session": None, "note": "no declared source: vectors from the local content cache"}
    )
    manifest = writer.finish(
        {
            "vision_index_signature": cfg.vision_index_signature(),
            "embedder": cfg.vision.embedder,
            "hf_id": embedder.model_id,
            "namespace": namespace,
            "n_unique_images": len(keys) if cache is not None else None,
            "n_new_pages": n_new,
            "source": src_note,
            "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    write_jsonl(out / "pages.jsonl", page_chunks)
    meta = {
        "vision_index_signature": cfg.vision_index_signature(),
        "format": FORMAT,
        "embedder": embedder.model_id,
        "n_docs": len(docs),
        "n_pages": len(page_chunks),
        "n_patches": manifest["n_patches"],
        "n_unique_images": manifest["n_unique_images"],
        "n_new_pages": n_new,
        "source_session": src_note.get("session"),
        "build_seconds": round(time.time() - t0, 1),
        "index_bytes": dir_size_bytes(out),
        "peak_rss_mb": peak_rss_mb(),
        "stub": stub,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


class VisionIndex:
    def __init__(self, cfg: PipelineConfig, embedder: VisionEmbedder, stub: bool = False) -> None:
        self.cfg = cfg
        self.embedder = embedder
        out = vision_dir(cfg, stub)
        self.meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.page_list = [Chunk.model_validate(c) for c in read_jsonl(out / "pages.jsonl")]
        self.pages: dict[str, Chunk] = {c.chunk_id: c for c in self.page_list}
        self.file = PageFile(out)
        if len(self.page_list) != self.file.n_pages:
            raise PageFileError(
                f"{out}: pages.jsonl lists {len(self.page_list)} pages, the page file "
                f"{self.file.n_pages}"
            )

    def search(self, query: str, k: int) -> list[RetrievedItem]:
        qv = self.embedder.embed_queries([query])[0]
        out = []
        for rank, (i, score) in enumerate(self.file.search(qv, k), start=1):
            c = self.page_list[i]
            out.append(
                RetrievedItem(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    score=score,
                    rank=rank,
                    source="vision",
                    element_ids=list(c.element_ids),
                    pages=list(c.pages),
                    kind="page",
                )
            )
        return out


def load_vision_index(cfg: PipelineConfig, stub: bool = False) -> VisionIndex:
    return VisionIndex(cfg, get_vision_embedder(cfg, stub=stub), stub=stub)

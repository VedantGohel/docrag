"""Pipeline B: vision-native page retrieval with a late-interaction (multi-vector) embedder.

Page images are embedded into ``[n_patches, dim]`` matrices with a ColPali-family model
(``models.vision_embedders.<name>``) and stored in a Qdrant multivector collection scored with
MaxSim. On CPU-only hosts ``vision.max_docs`` restricts the indexed subset.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from docrag.config import PipelineConfig, VisionEmbedderModelConfig, get_settings
from docrag.index.embedders import EMBED_STATS, HashEmbedder, resolve_device
from docrag.index.store import (
    MultiVectorStore,
    dir_size_bytes,
    qdrant_local_path,
    read_jsonl,
    write_jsonl,
)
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
    return f"docrag_vision_{cfg.vision_index_signature()}{'_stub' if stub else ''}"


def page_chunk_id(doc_id: str, page: int) -> str:
    return f"{doc_id}:page:{page}"


def build_vision_index(
    cfg: PipelineConfig,
    parsed_docs: Sequence[ParsedDocument],
    stub: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    out = vision_dir(cfg, stub)
    meta_path = out / "meta.json"
    store = MultiVectorStore(vision_collection(cfg, stub), cfg.vision_embedder_model.dim)
    docs = vision_subset(cfg, parsed_docs)
    expected = sum(len(p.pages) for p in docs)
    if meta_path.exists() and not force and store.exists() and store.count() == expected:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        log.info("vision index %s already built (%d pages)", cfg.vision_index_signature(), expected)
        return meta
    embedder = get_vision_embedder(cfg, stub=stub)
    if force or not store.exists():
        store.recreate()
    have = store.existing_ids()
    t0 = time.time()
    page_chunks: list[Chunk] = []
    n_new = 0
    # Page multivectors are content-cached by image bytes (filled locally or by the GPU offload)
    cache = None if stub else get_cache()
    stats = EMBED_STATS.setdefault(f"vision:{embedder.model_id}", {"cached": 0, "embedded": 0})
    for pd in docs:
        texts = page_texts(pd.doc, cfg.corpus.max_pages_per_doc)
        if cfg.ingest.repair_mojibake:
            texts = {page: clean_text(repair_mojibake(t)) for page, t in texts.items()}
        render_document(pd.doc, cfg.ingest.dpi, cfg.corpus.max_pages_per_doc)
        pending: list[tuple[str, int, Image.Image]] = []
        cached: list[tuple[str, int, np.ndarray]] = []
        for pg in pd.pages:
            cid = page_chunk_id(pd.doc.doc_id, pg.page)
            page_chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=pd.doc.doc_id,
                    kind="page",
                    text=texts.get(pg.page, ""),
                    element_ids=[e.element_id for e in pd.elements if e.page == pg.page],
                    pages=[pg.page],
                    token_count=0,
                    order=pg.page,
                )
            )
            if cid in have:
                continue
            path = page_image_path(pd.doc.doc_id, pg.page, cfg.ingest.dpi)
            if cache is not None:
                key = page_key(embedder.model_id, path.read_bytes())
                hit = cache.get(embedder_namespace(embedder), key)
                if hit is not None:
                    cached.append((cid, pg.page, multivector_from_cache(hit)))
                    continue
            img = Image.open(path).convert("RGB")
            if isinstance(embedder, HashVisionEmbedder):
                embedder.attach_text(img, texts.get(pg.page, ""))
            pending.append((cid, pg.page, img))
        stats["cached"] += len(cached)
        if cached:
            store.upsert_pages((cid, pd.doc.doc_id, page, mv) for cid, page, mv in cached)
            n_new += len(cached)
        for i in range(0, len(pending), 8):
            batch = pending[i : i + 8]
            mvs = embedder.embed_images([b[2] for b in batch])
            if cache is not None:
                for (_cid, page, _), mv in zip(batch, mvs, strict=True):
                    path = page_image_path(pd.doc.doc_id, page, cfg.ingest.dpi)
                    cache.set(
                        embedder_namespace(embedder),
                        page_key(embedder.model_id, path.read_bytes()),
                        multivector_to_cache(mv),
                    )
            store.upsert_pages(
                (cid, pd.doc.doc_id, page, mv)
                for (cid, page, _), mv in zip(batch, mvs, strict=True)
            )
            stats["embedded"] += len(batch)
            n_new += len(batch)
        log.info(
            "vision index: %s done (%d pages, %d new)", pd.doc.doc_id, len(pd.pages), len(pending)
        )
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "pages.jsonl", page_chunks)
    meta = {
        "vision_index_signature": cfg.vision_index_signature(),
        "collection": vision_collection(cfg, stub),
        "embedder": embedder.model_id,
        "n_docs": len(docs),
        "n_pages": len(page_chunks),
        "n_new_pages": n_new,
        "build_seconds": round(time.time() - t0, 1),
        "index_bytes": dir_size_bytes(out)
        + dir_size_bytes(qdrant_local_path() / "collection" / vision_collection(cfg, stub)),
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
        self.pages: dict[str, Chunk] = {
            c["chunk_id"]: Chunk.model_validate(c) for c in read_jsonl(out / "pages.jsonl")
        }
        self.store = MultiVectorStore(vision_collection(cfg, stub), cfg.vision_embedder_model.dim)

    def search(self, query: str, k: int) -> list[RetrievedItem]:
        qv = self.embedder.embed_queries([query])[0]
        hits = self.store.search(qv, k)
        out = []
        for rank, (cid, score) in enumerate(hits, start=1):
            c = self.pages.get(cid)
            if c is None:
                continue
            out.append(
                RetrievedItem(
                    chunk_id=cid,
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

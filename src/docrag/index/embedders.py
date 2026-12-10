"""Dense text embedders (config-selected) with a content-addressed embedding cache.

* :class:`STEmbedder`   - any sentence-transformers model from ``models.embedders.<name>.hf_id``
* :class:`HashEmbedder` - deterministic feature-hashing embedder for tests/CI (no downloads)
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from docrag.config import EmbedderModelConfig, EmbedderSelection, PipelineConfig, get_settings
from docrag.utils.cache import ContentCache, content_key, get_cache
from docrag.utils.logging import get_logger

log = get_logger(__name__)

# Texts encoded per block before their vectors are written to the cache
ENCODE_BLOCK = 256
# Per model id: texts served from the cache vs. embedded on this machine, this process.
# `docrag index --all-arms` prints it (zero embedded after a GPU offload import).
EMBED_STATS: dict[str, dict[str, int]] = {}


def embedding_namespace(hf_id: str) -> str:
    """Cache namespace of a text embedder's vectors (shared with the GPU offload)."""
    return f"emb:{hf_id}"


def embedding_key(encode_input: str, max_length: int) -> str:
    """Cache key of one vector: the exact string given to the model (prefix included) and
    ``embedder.max_length``. The GPU offload exports and imports by this key."""
    return content_key(encode_input, max_length)


class BaseEmbedder(Protocol):
    model_id: str
    dim: int

    def embed_docs(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray: ...


def resolve_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


class STEmbedder:
    """sentence-transformers embedder with per-text caching (keyed by model id + text)."""

    def __init__(
        self,
        model_cfg: EmbedderModelConfig,
        selection: EmbedderSelection,
        device: str | None = None,
        cache: ContentCache | None = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.selection = selection
        self.model_id = model_cfg.hf_id
        self.dim = model_cfg.dim
        self.device = device or resolve_device(get_settings().docrag_device)
        self.cache = cache if cache is not None else get_cache()
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            log.info("loading embedder %s on %s", self.model_id, self.device)
            self._model = SentenceTransformer(
                self.model_id,
                device=self.device,
                cache_folder=str(get_settings().models_dir / "hf"),
            )
            # Never past what the model can encode: bge-small and e5-base have 512 positions,
            # while embedder.max_length (1024) is chosen for BGE-M3 (8192) and shared by the arms.
            native = int(self._model.max_seq_length or self.selection.max_length)
            self._model.max_seq_length = min(self.selection.max_length, native)
        return self._model

    def _embed(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        ns = embedding_namespace(self.model_id)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        todo: list[int] = []
        for i, t in enumerate(texts):
            hit = self.cache.get(ns, embedding_key(prefix + t, self.selection.max_length))
            if hit is not None:
                out[i] = np.frombuffer(hit, dtype=np.float32)
            else:
                todo.append(i)
        stats = EMBED_STATS.setdefault(self.model_id, {"cached": 0, "embedded": 0})
        stats["cached"] += len(texts) - len(todo)
        if todo:
            model = self._load()
            # Encode and cache block by block, so an interrupted run keeps what it computed.
            for start in range(0, len(todo), ENCODE_BLOCK):
                block = todo[start : start + ENCODE_BLOCK]
                batch = [prefix + texts[i] for i in block]
                vecs = model.encode(
                    batch,
                    batch_size=self.selection.batch_size,
                    normalize_embeddings=self.model_cfg.normalize,
                    convert_to_numpy=True,
                    show_progress_bar=len(batch) > 64,
                ).astype(np.float32)
                for j, i in enumerate(block):
                    out[i] = vecs[j]
                    self.cache.set(
                        ns, embedding_key(batch[j], self.selection.max_length), vecs[j].tobytes()
                    )
                stats["embedded"] += len(block)
                if len(todo) > ENCODE_BLOCK:
                    log.info(
                        "%s: embedded %d/%d texts on this machine",
                        self.model_id,
                        min(start + ENCODE_BLOCK, len(todo)),
                        len(todo),
                    )
        return out

    def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, self.model_cfg.doc_prefix)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed(texts, self.model_cfg.query_prefix)


_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


class HashEmbedder:
    """Feature-hashing bag-of-words embedder: deterministic, offline, lexical-overlap similarity."""

    def __init__(self, dim: int = 256, model_id: str = "hash-embedder") -> None:
        self.dim = dim
        self.model_id = model_id

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in _TOKEN_RE.findall(text.lower()):
            h = hash(tok) if False else int.from_bytes(tok.encode()[:8].ljust(8, b"\0"), "little")
            v[(h * 2654435761) % self.dim] += 1.0
            # bigram-ish signal from token length bucket to reduce collisions
            v[(h * 40503 + len(tok)) % self.dim] += 0.5
        n = float(np.linalg.norm(v))
        return v / n if n else v

    def embed_docs(self, texts: Sequence[str]) -> np.ndarray:
        return (
            np.stack([self._vec(t) for t in texts])
            if texts
            else np.zeros((0, self.dim), np.float32)
        )

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        return self.embed_docs(texts)


def get_embedder(cfg: PipelineConfig, stub: bool = False) -> BaseEmbedder:
    if stub:
        return HashEmbedder(dim=cfg.embedder_model.dim, model_id=f"hash:{cfg.embedder.name}")
    return STEmbedder(cfg.embedder_model, cfg.embedder)

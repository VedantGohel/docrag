"""Cross-encoder reranking (on/off via ``retrieval.rerank``) with score caching."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Protocol

from docrag.config import PipelineConfig, RerankerModelConfig, get_settings
from docrag.index.embedders import resolve_device
from docrag.schemas import RetrievedItem
from docrag.utils.cache import ContentCache, content_key, get_cache
from docrag.utils.logging import get_logger

log = get_logger(__name__)


class BaseReranker(Protocol):
    model_id: str

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_cfg: RerankerModelConfig,
        cache: ContentCache | None = None,
        device: str | None = None,
    ) -> None:
        self.model_cfg = model_cfg
        self.model_id = model_cfg.hf_id
        self.cache = cache if cache is not None else get_cache()
        self.device = device or resolve_device(get_settings().docrag_device)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            log.info("loading reranker %s on %s", self.model_id, self.device)
            self._model = CrossEncoder(
                self.model_id, max_length=self.model_cfg.max_length, device=self.device
            )
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        ns = f"rerank:{self.model_id}"
        out: list[float | None] = [None] * len(texts)
        todo: list[int] = []
        for i, t in enumerate(texts):
            hit = self.cache.get(ns, content_key(query, t, self.model_cfg.max_length))
            if hit is None:
                todo.append(i)
            else:
                out[i] = float(hit)
        if todo:
            model = self._load()
            scores = model.predict(
                [(query, texts[i]) for i in todo], batch_size=8, show_progress_bar=False
            )
            for j, i in enumerate(todo):
                out[i] = float(scores[j])
                self.cache.set(
                    ns, content_key(query, texts[i], self.model_cfg.max_length), float(scores[j])
                )
        return [float(s) if s is not None else 0.0 for s in out]


_WORD = re.compile(r"[a-z0-9]+")


class OverlapReranker:
    """Offline stand-in: token-overlap score. Used by tests and ``--stub`` runs."""

    model_id = "overlap-reranker"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        q = set(_WORD.findall(query.lower()))
        out = []
        for t in texts:
            w = set(_WORD.findall(t.lower()))
            out.append(len(q & w) / (len(q) or 1))
        return out


def rerank(
    items: Sequence[RetrievedItem],
    texts: Sequence[str],
    query: str,
    reranker: BaseReranker,
    top_k: int,
) -> list[RetrievedItem]:
    scores = reranker.score(query, texts)
    order = sorted(range(len(items)), key=lambda i: (-scores[i], items[i].chunk_id))
    out = []
    for rank, i in enumerate(order[:top_k], start=1):
        out.append(
            items[i].model_copy(update={"score": scores[i], "rank": rank, "source": "reranked"})
        )
    return out


def get_reranker(cfg: PipelineConfig, stub: bool = False) -> BaseReranker | None:
    if not cfg.retrieval.rerank:
        return None
    return OverlapReranker() if stub else CrossEncoderReranker(cfg.reranker_model)

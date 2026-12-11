"""Retrieval router: builds the retrieval stack for pipeline A, B or C from the config.

A: (dense | sparse | hybrid) over text chunks, optional query transform, optional reranking
B: late-interaction page retrieval (vision index), pages returned as image "chunks"
C: A's candidate list and B's page list fused with RRF *before* reranking
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from docrag.config import PipelineConfig
from docrag.index.embedders import BaseEmbedder, get_embedder
from docrag.index.store import LoadedIndex, load_index
from docrag.index.vision_index import VisionIndex, load_vision_index
from docrag.retrieve.dense import DenseRetriever
from docrag.retrieve.fusion import fuse_results
from docrag.retrieve.query_transform import QueryTransformer
from docrag.retrieve.rerank import BaseReranker, get_reranker, rerank
from docrag.retrieve.sparse import SparseRetriever
from docrag.schemas import Chunk, RetrievedItem, Usage


@dataclass
class RetrievalOutput:
    items: list[RetrievedItem]
    queries: list[str] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)  # query-transform LLM call, if any
    candidates: list[RetrievedItem] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return self.usage.cost_usd


class Retriever:
    def __init__(
        self,
        cfg: PipelineConfig,
        index: LoadedIndex | None,
        embedder: BaseEmbedder | None,
        reranker: BaseReranker | None,
        transformer: QueryTransformer,
        vision: VisionIndex | None,
    ) -> None:
        self.cfg = cfg
        self.index = index
        self.vision = vision
        self.reranker = reranker
        self.transformer = transformer
        self.dense = (
            DenseRetriever(index, embedder) if index is not None and embedder is not None else None
        )
        self.sparse = SparseRetriever(index) if index is not None else None

    # -- lookups ------------------------------------------------------------------------
    def chunk(self, chunk_id: str) -> Chunk | None:
        if self.index is not None and chunk_id in self.index.chunks:
            return self.index.chunks[chunk_id]
        if self.vision is not None and chunk_id in self.vision.pages:
            return self.vision.pages[chunk_id]
        return None

    def text_of(self, item: RetrievedItem) -> str:
        if item.kind == "page" and self.vision is not None:
            return self.vision.pages[item.chunk_id].text
        assert self.index is not None
        return self.index.generation_text(item.chunk_id)

    # -- pipelines ----------------------------------------------------------------------
    def _text_candidates(self, queries: Sequence[str]) -> list[RetrievedItem]:
        r = self.cfg.retrieval
        lists: list[list[RetrievedItem]] = []
        for q in queries:
            if r.mode in ("dense", "hybrid") and self.dense is not None:
                lists.append(self.dense.search(q, r.candidate_k))
            if r.mode in ("sparse", "hybrid") and self.sparse is not None:
                lists.append(self.sparse.search(q, r.candidate_k))
        if not lists:
            return []
        if len(lists) == 1:
            return lists[0]
        return fuse_results(
            lists,
            k=r.rrf_k,
            top_n=r.candidate_k,
            source="hybrid" if r.mode == "hybrid" else "fused",
        )

    def _finish(
        self, candidates: list[RetrievedItem], question: str, top_k: int
    ) -> list[RetrievedItem]:
        if self.reranker is not None and candidates:
            pool = candidates[: self.cfg.retrieval.rerank_top_n]
            return rerank(pool, [self.text_of(it) for it in pool], question, self.reranker, top_k)
        return [it.model_copy(update={"rank": i + 1}) for i, it in enumerate(candidates[:top_k])]

    def retrieve(self, question: str) -> RetrievalOutput:
        queries, usage = self.transformer.transform(question)
        return self.search(question, queries, usage)

    def search(self, question: str, queries: list[str], usage: Usage) -> RetrievalOutput:
        """The local part of :meth:`retrieve` (indexes, embedders, reranker; no API call):
        parallel evaluation runs it for one question at a time."""
        cfg = self.cfg
        if cfg.pipeline == "A":
            cands = self._text_candidates(queries)
            return RetrievalOutput(
                self._finish(cands, question, cfg.retrieval.top_k), queries, usage, cands
            )
        if cfg.pipeline == "B":
            assert self.vision is not None, "pipeline B needs a vision index"
            pages = self.vision.search(queries[0], cfg.vision.top_k_pages)
            return RetrievalOutput(pages, queries, usage, pages)
        if cfg.pipeline == "C":
            assert self.vision is not None, "pipeline C needs a vision index"
            cands = self._text_candidates(queries)
            pages = self.vision.search(queries[0], cfg.retrieval.candidate_k)
            fused = fuse_results(
                [cands, pages],
                k=cfg.retrieval.rrf_k,
                top_n=cfg.retrieval.candidate_k,
                source="fused",
            )
            return RetrievalOutput(
                self._finish(fused, question, cfg.retrieval.top_k), queries, usage, fused
            )
        raise ValueError(f"unknown pipeline {cfg.pipeline}")


def build_retriever(cfg: PipelineConfig, stub: bool = False) -> Retriever:
    needs_text = cfg.pipeline in ("A", "C")
    needs_vision = cfg.pipeline in ("B", "C")
    index = load_index(cfg, stub=stub) if needs_text else None
    embedder = get_embedder(cfg, stub=stub) if needs_text else None
    vision = load_vision_index(cfg, stub=stub) if needs_vision else None
    reranker = get_reranker(cfg, stub=stub) if cfg.pipeline != "B" else None
    return Retriever(cfg, index, embedder, reranker, QueryTransformer(cfg, stub=stub), vision)

"""Dense retrieval over the Qdrant chunk collection."""

from __future__ import annotations

from docrag.index.embedders import BaseEmbedder
from docrag.index.store import LoadedIndex
from docrag.schemas import RetrievedItem


class DenseRetriever:
    def __init__(self, index: LoadedIndex, embedder: BaseEmbedder) -> None:
        self.index = index
        self.embedder = embedder

    def search(self, query: str, k: int) -> list[RetrievedItem]:
        vec = self.embedder.embed_queries([query])[0]
        hits = self.index.vectors.search(vec, k)
        return to_items(self.index, hits, "dense")


def to_items(index: LoadedIndex, hits: list[tuple[str, float]], source: str) -> list[RetrievedItem]:
    out: list[RetrievedItem] = []
    for rank, (cid, score) in enumerate(hits, start=1):
        c = index.chunks.get(cid)
        if c is None:
            continue
        out.append(
            RetrievedItem(
                chunk_id=cid,
                doc_id=c.doc_id,
                score=score,
                rank=rank,
                source=source,
                element_ids=list(c.element_ids),
                pages=list(c.pages),
                kind=c.kind,
            )
        )
    return out

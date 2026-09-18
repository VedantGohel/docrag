"""BM25 sparse retrieval."""

from __future__ import annotations

from docrag.index.store import LoadedIndex
from docrag.retrieve.dense import to_items
from docrag.schemas import RetrievedItem


class SparseRetriever:
    def __init__(self, index: LoadedIndex) -> None:
        self.index = index

    def search(self, query: str, k: int) -> list[RetrievedItem]:
        return to_items(self.index, self.index.bm25.search(query, k), "sparse")

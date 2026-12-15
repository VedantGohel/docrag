"""Embedded Qdrant keeps each collection in its own folder and at most two clients open, so a
run loads only the collections it searches (Session B was killed for memory when one shared
folder loaded all 13 text indexes and the page index at once; PROGRESS.md D58)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from qdrant_client import models

from docrag.index import store


@pytest.fixture(autouse=True)
def _fresh_clients() -> Iterator[None]:
    store.reset_qdrant()
    yield
    store.reset_qdrant()


def _make(name: str) -> None:
    client = store.get_qdrant(name)
    client.create_collection(
        name, vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE)
    )
    client.upsert(name, points=[models.PointStruct(id=1, vector=[1.0, 0.0, 0.0, 0.0])])


def test_each_collection_has_its_own_folder_and_few_clients_stay_open() -> None:
    assert store.LOCAL_CLIENTS_OPEN == 2  # pipeline C searches a text and a page collection
    _make("docrag_a")
    _make("docrag_b")
    assert store.get_qdrant("docrag_a") is store.get_qdrant("docrag_a")  # reused, now newest
    assert store.open_local_collections() == ["docrag_b", "docrag_a"]
    _make("docrag_c")  # a third: the least recently used client (b) is closed
    assert store.open_local_collections() == ["docrag_a", "docrag_c"]
    root = store.qdrant_local_path()
    assert sorted(p.name for p in root.iterdir()) == ["docrag_a", "docrag_b", "docrag_c"]
    for name in ("docrag_a", "docrag_b", "docrag_c"):
        assert store.qdrant_collection_dir(name).is_dir()

    # a client sees only its own collection: opening one never loads the others
    store.reset_qdrant()
    assert store.open_local_collections() == []
    client = store.get_qdrant("docrag_b")
    assert [c.name for c in client.get_collections().collections] == ["docrag_b"]
    assert client.count("docrag_b", exact=True).count == 1  # persisted across the close


def test_the_stores_use_their_collections_client() -> None:
    text = store.VectorStore("docrag_t", 4)
    pages = store.MultiVectorStore("vision_p", 4)
    assert text.client is store.get_qdrant("docrag_t")
    assert pages.client is store.get_qdrant("vision_p")
    assert text.client is not pages.client
    assert not text.exists() and not pages.exists()

"""Index storage: chunk store (JSONL), BM25 (pickle) and Qdrant vectors.

One text index per ``index_signature`` (corpus + ingest + chunking + embedder) lives under
``data/processed/index/<signature>/``; the Qdrant collection is named after the signature so
ablation arms that share an index re-use it. Qdrant runs in server mode when ``QDRANT_URL`` is
set (Docker) and in embedded local mode otherwise.
"""

from __future__ import annotations

import contextlib
import json
import pickle
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from docrag.config import PipelineConfig, get_settings
from docrag.index.chunking import Tokenizer, chunk_document, embeddable
from docrag.index.embedders import get_embedder
from docrag.schemas import Chunk, Element, ParsedDocument
from docrag.utils.logging import get_logger

log = get_logger(__name__)

_BM25_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def bm25_tokenize(text: str) -> list[str]:
    return _BM25_TOKEN.findall(text.lower())


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


# ---------------------------------------------------------------------------------------
# Qdrant
# ---------------------------------------------------------------------------------------

# Embedded local mode loads every collection in its folder into memory as soon as a client
# opens it. With one shared folder, Session B's first run loaded the sweep's 13 text indexes
# (about 457 MB each on disk) and the page index at once, and the machine ran out of RAM (the
# step was killed, exit -9; PROGRESS.md D58). So each collection has its own folder, and at
# most LOCAL_CLIENTS_OPEN embedded clients stay open (pipeline C searches a text and a page
# collection together); the least recently used one is closed first.
LOCAL_CLIENTS_OPEN = 2
_server: QdrantClient | None = None
_local: OrderedDict[str, QdrantClient] = OrderedDict()
_qdrant_lock = threading.Lock()


def qdrant_local_path(collection: str | None = None) -> Path:
    """The embedded-mode root, or the folder of one collection under it."""
    root = get_settings().index_root / "qdrant"
    return root if collection is None else root / collection


def qdrant_collection_dir(collection: str) -> Path:
    """Where embedded mode keeps a collection's data (for the index size)."""
    return qdrant_local_path(collection) / "collection" / collection


def get_qdrant(collection: str) -> QdrantClient:
    """The Qdrant client for ``collection``: in server mode (QDRANT_URL) one client for all; in
    embedded local mode a client on the collection's own folder, so only that collection is
    loaded into memory."""
    global _server
    with _qdrant_lock:
        s = get_settings()
        if s.qdrant_url:
            if _server is None:
                _server = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=60)
                log.info("qdrant: server mode %s", s.qdrant_url)
            return _server
        if collection in _local:
            _local.move_to_end(collection)
            return _local[collection]
        while len(_local) >= LOCAL_CLIENTS_OPEN:
            old, client = _local.popitem(last=False)
            with contextlib.suppress(Exception):
                client.close()
            log.info("qdrant: closed the embedded client of %s", old)
        path = qdrant_local_path(collection)
        path.mkdir(parents=True, exist_ok=True)
        _local[collection] = QdrantClient(path=str(path))
        log.info("qdrant: embedded local mode at %s", path)
        return _local[collection]


def open_local_collections() -> list[str]:
    """Collections whose embedded client is open, least recently used first."""
    with _qdrant_lock:
        return list(_local)


def reset_qdrant() -> None:
    global _server
    with _qdrant_lock:
        for client in [*_local.values(), *([_server] if _server is not None else [])]:
            with contextlib.suppress(Exception):
                client.close()
        _local.clear()
        _server = None


class VectorStore:
    """Single-vector collection for text chunks."""

    def __init__(self, name: str, dim: int, client: QdrantClient | None = None) -> None:
        self.name = name
        self.dim = dim
        self.client = client or get_qdrant(name)

    def exists(self) -> bool:
        return bool(self.client.collection_exists(self.name))

    def count(self) -> int:
        return int(self.client.count(self.name, exact=True).count) if self.exists() else 0

    def recreate(self) -> None:
        if self.exists():
            self.client.delete_collection(self.name)
        self.client.create_collection(
            self.name,
            vectors_config=models.VectorParams(size=self.dim, distance=models.Distance.COSINE),
        )

    def upsert(self, chunks: Sequence[Chunk], vectors: np.ndarray, batch: int = 256) -> None:
        for i in range(0, len(chunks), batch):
            pts = [
                models.PointStruct(
                    id=point_id(c.chunk_id),
                    vector=vectors[j].tolist(),
                    payload={
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "kind": c.kind,
                        "pages": c.pages,
                        "element_ids": c.element_ids,
                    },
                )
                for j, c in enumerate(chunks[i : i + batch], start=i)
            ]
            self.client.upsert(self.name, points=pts, wait=True)

    def search(
        self, vector: np.ndarray, k: int, doc_id: str | None = None
    ) -> list[tuple[str, float]]:
        flt = None
        if doc_id:
            flt = models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
            )
        res = self.client.query_points(
            self.name, query=vector.tolist(), limit=k, query_filter=flt, with_payload=["chunk_id"]
        )
        return [(str(p.payload["chunk_id"]), float(p.score)) for p in res.points if p.payload]


class MultiVectorStore:
    """Late-interaction (multi-vector, MaxSim) collection for page images (pipeline B)."""

    def __init__(self, name: str, dim: int, client: QdrantClient | None = None) -> None:
        self.name = name
        self.dim = dim
        self.client = client or get_qdrant(name)

    def exists(self) -> bool:
        return bool(self.client.collection_exists(self.name))

    def count(self) -> int:
        return int(self.client.count(self.name, exact=True).count) if self.exists() else 0

    def recreate(self) -> None:
        if self.exists():
            self.client.delete_collection(self.name)
        self.client.create_collection(
            self.name,
            vectors_config=models.VectorParams(
                size=self.dim,
                distance=models.Distance.COSINE,
                multivector_config=models.MultiVectorConfig(
                    comparator=models.MultiVectorComparator.MAX_SIM
                ),
            ),
        )

    def upsert_pages(self, items: Iterable[tuple[str, str, int, np.ndarray]]) -> None:
        """items: (page_chunk_id, doc_id, page_no, [n_patches, dim]) ."""
        pts = []
        for cid, doc_id, page, mv in items:
            pts.append(
                models.PointStruct(
                    id=point_id(cid),
                    vector=mv.astype(np.float32).tolist(),
                    payload={"chunk_id": cid, "doc_id": doc_id, "page": page},
                )
            )
            if len(pts) >= 16:
                self.client.upsert(self.name, points=pts, wait=True)
                pts = []
        if pts:
            self.client.upsert(self.name, points=pts, wait=True)

    def search(self, query_mv: np.ndarray, k: int) -> list[tuple[str, float]]:
        res = self.client.query_points(
            self.name,
            query=query_mv.astype(np.float32).tolist(),
            limit=k,
            with_payload=["chunk_id"],
        )
        return [(str(p.payload["chunk_id"]), float(p.score)) for p in res.points if p.payload]

    def existing_ids(self) -> set[str]:
        out: set[str] = set()
        if not self.exists():
            return out
        offset = None
        while True:
            pts, offset = self.client.scroll(
                self.name, limit=512, offset=offset, with_payload=["chunk_id"], with_vectors=False
            )
            out.update(str(p.payload["chunk_id"]) for p in pts if p.payload)
            if offset is None:
                break
        return out


# ---------------------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------------------


class BM25Index:
    def __init__(self, chunk_ids: list[str], bm25: BM25Okapi) -> None:
        self.chunk_ids = chunk_ids
        self.bm25 = bm25

    @classmethod
    def build(cls, chunks: Sequence[Chunk]) -> BM25Index:
        corpus = [bm25_tokenize(c.text) for c in chunks]
        return cls([c.chunk_id for c in chunks], BM25Okapi(corpus))

    def search(self, query: str, k: int) -> list[tuple[str, float]]:
        if not self.chunk_ids:
            return []
        scores = self.bm25.get_scores(bm25_tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.chunk_ids[i], float(scores[i])) for i in top if scores[i] > 0]

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"chunk_ids": self.chunk_ids, "bm25": self.bm25}, f)

    @classmethod
    def load(cls, path: Path) -> BM25Index:
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["chunk_ids"], d["bm25"])


# ---------------------------------------------------------------------------------------
# Chunk / element stores and index build
# ---------------------------------------------------------------------------------------


def index_dir(cfg: PipelineConfig, stub: bool = False) -> Path:
    """Index location; an index built with the offline stub embedder gets its own ``-stub``
    directory (like stub enrichment), so a real run can never pick it up."""
    suffix = "-stub" if stub else ""
    return get_settings().index_root / "index" / f"{cfg.index_signature()}{suffix}"


def collection_name(cfg: PipelineConfig, stub: bool = False) -> str:
    return f"docrag_{cfg.index_signature()}{'_stub' if stub else ''}"


@dataclass
class LoadedIndex:
    cfg: PipelineConfig
    chunks: dict[str, Chunk]
    elements: dict[str, Element]
    vectors: VectorStore
    bm25: BM25Index
    meta: dict[str, Any]

    def chunk(self, chunk_id: str) -> Chunk:
        return self.chunks[chunk_id]

    def generation_text(self, chunk_id: str) -> str:
        """Text the generator sees: the parent for small-to-big, else the chunk itself."""
        c = self.chunks[chunk_id]
        if c.parent_id and c.parent_id in self.chunks:
            return self.chunks[c.parent_id].generation_text
        return c.generation_text


def write_jsonl(path: Path, rows: Iterable[Any]) -> int:
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.model_dump(mode="json") if hasattr(r, "model_dump") else r) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_index(
    cfg: PipelineConfig,
    parsed_docs: Sequence[ParsedDocument] | None = None,
    stub: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Chunk + embed + store the parsed corpus for ``cfg``. Idempotent per index signature."""
    from docrag.ingest.pipeline import load_parsed_corpus

    out = index_dir(cfg, stub)
    meta_path = out / "meta.json"
    vs = VectorStore(collection_name(cfg, stub), cfg.embedder_model.dim)
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            vs.exists()
            and vs.count() == meta.get("n_embedded", -1)
            and bool(meta.get("stub")) == stub
        ):
            log.info("index %s already built (%d chunks)", cfg.index_signature(), meta["n_chunks"])
            return meta
    parsed_docs = parsed_docs if parsed_docs is not None else load_parsed_corpus(cfg, stub=stub)
    embedder = get_embedder(cfg, stub=stub)
    tok = Tokenizer(cfg.chunking.tokenizer)
    t0 = time.time()
    all_chunks: list[Chunk] = []
    all_elements: list[Element] = []
    for pd in parsed_docs:
        all_chunks.extend(
            chunk_document(pd, cfg.chunking, cfg.ingest, tok, embed_fn=embedder.embed_docs)
        )
        all_elements.extend(pd.elements)
    emb_chunks = embeddable(all_chunks)
    log.info(
        "index %s: %d chunks (%d embeddable) from %d docs",
        cfg.index_signature(),
        len(all_chunks),
        len(emb_chunks),
        len(parsed_docs),
    )
    vectors = (
        embedder.embed_docs([c.text for c in emb_chunks])
        if emb_chunks
        else np.zeros((0, cfg.embedder_model.dim), np.float32)
    )
    vs.recreate()
    vs.upsert(emb_chunks, vectors)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "chunks.jsonl", all_chunks)
    write_jsonl(out / "elements.jsonl", all_elements)
    BM25Index.build(emb_chunks).save(out / "bm25.pkl")
    kinds: dict[str, int] = {}
    for c in all_chunks:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    meta = {
        "index_signature": cfg.index_signature(),
        "collection": collection_name(cfg, stub),
        "embedder": embedder.model_id,
        "n_docs": len(parsed_docs),
        "n_chunks": len(all_chunks),
        "n_embedded": len(emb_chunks),
        "chunks_by_kind": kinds,
        "build_seconds": round(time.time() - t0, 1),
        "index_bytes": dir_size_bytes(out)
        + dir_size_bytes(qdrant_collection_dir(collection_name(cfg, stub))),
        "stub": stub,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info("index built in %.0fs: %s", meta["build_seconds"], kinds)
    return meta


def load_index(cfg: PipelineConfig, stub: bool = False) -> LoadedIndex:
    out = index_dir(cfg, stub)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    chunks = {c["chunk_id"]: Chunk.model_validate(c) for c in read_jsonl(out / "chunks.jsonl")}
    elements = {
        e["element_id"]: Element.model_validate(e) for e in read_jsonl(out / "elements.jsonl")
    }
    return LoadedIndex(
        cfg=cfg,
        chunks=chunks,
        elements=elements,
        vectors=VectorStore(collection_name(cfg, stub), cfg.embedder_model.dim),
        bm25=BM25Index.load(out / "bm25.pkl"),
        meta=meta,
    )

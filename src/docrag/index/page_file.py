"""Page indexes (pipelines B and C): one float32 file per page index, searched exactly.

Embedded Qdrant keeps a whole multivector collection in memory, and a client that reopens one
reads every stored point at once and rebuilds each vector as Python lists first: about 50 bytes
per stored number at the peak (measured, PROGRESS.md D62). The ColSmol page index (8.5 GB on
disk) needed about 47 GB, and Session B's sweep was killed opening it. A page index is therefore
a plain file in the index folder:

* ``vectors.f32``: every page's patch vectors, row-major ``[n_patches, dim]`` float32, pages in
  index order, each vector L2-normalised in float32 exactly as Qdrant stores vectors in a cosine
  collection;
* ``offsets.npy``: int64 ``[n_pages + 1]``; page ``i`` owns rows ``offsets[i]:offsets[i + 1]``;
* ``manifest.json``: counts, dim, dtype, where the vectors came from, SHA-256 of both files.

Search is exact MaxSim over every page, computed the way Qdrant's local mode computes it (the
query normalised in float64, each page's vectors normalised again in float32, their dot products
in float64, each query vector's best patch summed), so the scores equal Qdrant's. The file is
read through memory maps of at most ``WINDOW_BYTES`` at a time, so memory stays bounded whatever
the index size. Ties are broken by page position (document id, then page number): lower first.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

FORMAT = "docrag-page-file/1"
VECTORS = "vectors.f32"
OFFSETS = "offsets.npy"
MANIFEST = "manifest.json"
# float32 machine epsilon: Qdrant's divisor for a zero-norm vector (qdrant_client.local)
EPSILON = 1.1920929e-7
WINDOW_BYTES = 256 * 2**20  # one memory map at a time while searching
NORMALIZATION = (
    "each vector L2-normalised in float32 (numpy, as Qdrant stores a cosine collection), "
    "again at search time as Qdrant does; dot products in float64"
)


class PageFileError(RuntimeError):
    """A page file is missing, incomplete, or does not match its manifest."""


def normalize_rows32(mv: np.ndarray) -> np.ndarray:
    """A copy of ``mv`` as float32 with every row L2-normalised, as Qdrant's local mode stores a
    multivector in a cosine collection (a zero row is divided by EPSILON, i.e. stays zero)."""
    v = np.array(mv, dtype=np.float32)
    if v.ndim != 2 or v.shape[0] == 0:
        raise ValueError(f"a page multivector must be [n_patches, dim], got shape {v.shape}")
    norm = np.linalg.norm(v, axis=-1)[:, np.newaxis]
    v /= np.where(norm != 0.0, norm, EPSILON)
    return v


def _normalize_query(query_mv: np.ndarray) -> np.ndarray:
    """The query as Qdrant sees it (float32 values sent as a list, read back as float64),
    normalised per row in float64."""
    q = np.asarray(query_mv, dtype=np.float32).astype(np.float64)
    if q.ndim != 2 or q.shape[0] == 0:
        raise ValueError(f"a query multivector must be [n_tokens, dim], got shape {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("query multivector must not contain NaN or inf")
    norm = np.linalg.norm(q, axis=-1)[:, np.newaxis]
    return q / np.where(norm != 0.0, norm, EPSILON)


def maxsim(query: np.ndarray, page: np.ndarray) -> float:
    """Qdrant local's MaxSim for one page: ``page`` (float32, renormalised in place on a copy)
    against an already normalised float64 ``query``."""
    v = np.array(page, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1)[:, np.newaxis]
    v /= np.where(norm != 0.0, norm, EPSILON)
    return float(np.sum(np.max(np.dot(query, v.T), axis=-1)))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(16 * 2**20):
            h.update(chunk)
    return h.hexdigest()


class PageFileWriter:
    """Writes a page file page by page, in index order; ``finish`` makes it visible."""

    def __init__(self, directory: Path, dim: int) -> None:
        self.directory = directory
        self.dim = dim
        directory.mkdir(parents=True, exist_ok=True)
        for name in (VECTORS, OFFSETS, MANIFEST):  # a rebuild: the old file is not valid now
            (directory / name).unlink(missing_ok=True)
        self._tmp = directory / f"{VECTORS}.partial"
        self._f = open(self._tmp, "wb")  # noqa: SIM115 - closed in finish()
        self._sha = hashlib.sha256()
        self._offsets = [0]
        self._t0 = time.time()

    def add(self, mv: np.ndarray) -> None:
        v = normalize_rows32(mv)
        if v.shape[1] != self.dim:
            raise ValueError(f"page vectors have dim {v.shape[1]}, the index has {self.dim}")
        if not np.isfinite(v).all():
            raise ValueError("page vectors must not contain NaN or inf")
        b = v.tobytes()
        self._f.write(b)
        self._sha.update(b)
        self._offsets.append(self._offsets[-1] + v.shape[0])

    def finish(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        self._f.close()
        offsets = np.asarray(self._offsets, dtype=np.int64)
        np.save(self.directory / OFFSETS, offsets)
        os.replace(self._tmp, self.directory / VECTORS)
        sizes = np.diff(offsets)
        manifest: dict[str, Any] = {
            "format": FORMAT,
            "dim": self.dim,
            "dtype": "float32",
            "normalization": NORMALIZATION,
            "page_order": "document id, then page number (the order of pages.jsonl)",
            "n_pages": len(sizes),
            "n_patches": int(offsets[-1]),
            "patches_per_page": {
                "min": int(sizes.min()) if len(sizes) else 0,
                "max": int(sizes.max()) if len(sizes) else 0,
                "mean": round(float(sizes.mean()), 1) if len(sizes) else 0.0,
            },
            "files": {
                VECTORS: {
                    "bytes": (self.directory / VECTORS).stat().st_size,
                    "sha256": self._sha.hexdigest(),
                },
                OFFSETS: {
                    "bytes": (self.directory / OFFSETS).stat().st_size,
                    "sha256": _sha256(self.directory / OFFSETS),
                },
            },
            "build_seconds": round(time.time() - self._t0, 1),
            **(extra or {}),
        }
        (self.directory / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        return manifest


def read_manifest(directory: Path) -> dict[str, Any] | None:
    path = directory / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


class PageFile:
    """A built page file, opened for exact MaxSim search. Thread-safe: every search maps the
    windows it reads itself."""

    def __init__(self, directory: Path, verify_sha: bool = False) -> None:
        self.directory = directory
        manifest = read_manifest(directory)
        if manifest is None or manifest.get("format") != FORMAT:
            raise PageFileError(f"{directory}: no page file ({MANIFEST} of format {FORMAT})")
        self.manifest = manifest
        self.dim = int(manifest["dim"])
        self.n_pages = int(manifest["n_pages"])
        self.n_patches = int(manifest["n_patches"])
        self.path = directory / VECTORS
        self.offsets = np.load(directory / OFFSETS)
        size = self.path.stat().st_size if self.path.exists() else -1
        if (
            len(self.offsets) != self.n_pages + 1
            or int(self.offsets[-1]) != self.n_patches
            or size != self.n_patches * self.dim * 4
        ):
            raise PageFileError(
                f"{directory}: the page file does not match its manifest ({self.n_pages} pages, "
                f"{self.n_patches} patches of dim {self.dim}; file {size} bytes)"
            )
        if verify_sha:
            for name, rec in manifest["files"].items():
                if _sha256(directory / name) != rec["sha256"]:
                    raise PageFileError(f"{directory / name}: SHA-256 differs from the manifest")
        self.windows = self._windows()

    def _windows(self) -> list[tuple[int, int]]:
        """Consecutive page ranges of at most WINDOW_BYTES each (a page never straddles two)."""
        out: list[tuple[int, int]] = []
        row_bytes = self.dim * 4
        start = 0
        while start < self.n_pages:
            end = start + 1
            while (
                end < self.n_pages
                and (int(self.offsets[end + 1]) - int(self.offsets[start])) * row_bytes
                <= WINDOW_BYTES
            ):
                end += 1
            out.append((start, end))
            start = end
        return out

    def scores(self, query_mv: np.ndarray, pages: Sequence[int] | None = None) -> np.ndarray:
        """MaxSim of the query against every page (or only ``pages``), in page order; pages not
        asked for score -inf."""
        q = _normalize_query(query_mv)
        if q.shape[1] != self.dim:
            raise ValueError(f"query dim {q.shape[1]}, the page index has dim {self.dim}")
        wanted = None
        if pages is not None:
            wanted = np.zeros(self.n_pages, dtype=bool)
            wanted[np.asarray(list(pages), dtype=np.int64)] = True
        out = np.full(self.n_pages, -np.inf, dtype=np.float64)
        for start, end in self.windows:
            if wanted is not None and not wanted[start:end].any():
                continue
            base = int(self.offsets[start])
            rows = int(self.offsets[end]) - base
            mm = np.memmap(
                self.path,
                dtype=np.float32,
                mode="r",
                offset=base * self.dim * 4,
                shape=(rows, self.dim),
            )
            try:
                for i in range(start, end):
                    if wanted is not None and not wanted[i]:
                        continue
                    a, b = int(self.offsets[i]) - base, int(self.offsets[i + 1]) - base
                    out[i] = maxsim(q, mm[a:b])
            finally:
                del mm
        return out

    def page_vectors(self, i: int) -> np.ndarray:
        """Page ``i``'s stored (normalized) vectors, copied out of the file."""
        a, b = int(self.offsets[i]), int(self.offsets[i + 1])
        mm = np.memmap(
            self.path, dtype=np.float32, mode="r", offset=a * self.dim * 4, shape=(b - a, self.dim)
        )
        try:
            return np.array(mm)
        finally:
            del mm

    def search(
        self, query_mv: np.ndarray, k: int, pages: Sequence[int] | None = None
    ) -> list[tuple[int, float]]:
        """The ``k`` best pages as (page position, score), best first; equal scores in page
        order."""
        s = self.scores(query_mv, pages)
        idx = np.arange(self.n_pages) if pages is None else np.unique(np.asarray(pages))
        sub = s[idx]
        order = np.lexsort((idx, -sub))[: max(0, k)]
        return [(int(idx[j]), float(sub[j])) for j in order]


def peak_rss_mb() -> float | None:
    """This process's peak resident memory so far, in MB (ru_maxrss), where the OS reports it."""
    try:
        import resource
    except ImportError:  # Windows
        try:
            import psutil

            peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return round(peak / 2**20, 1) if peak else None
        except Exception:
            return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB, macOS bytes
    return round(rss / (2**20 if sys.platform == "darwin" else 1024), 1)

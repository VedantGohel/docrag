"""Content-addressed cache for expensive calls (VLM/LLM responses, embeddings).

Keys are SHA-256 digests of the *inputs* (image bytes, prompt text, model id, prompt version),
so re-running ingestion or evaluation re-uses previous outputs byte-for-byte. Hit/miss counts
are tracked per namespace so the cache hit rate can be reported after a run.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import diskcache

from docrag.config import get_settings


def content_key(*parts: bytes | str | int | float | dict[str, Any] | list[Any] | None) -> str:
    """Stable SHA-256 over heterogeneous parts (bytes hashed raw, others canonical-JSON)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, bytes):
            h.update(b"\x00b:")
            h.update(hashlib.sha256(p).digest())
        else:
            h.update(b"\x00j:")
            h.update(json.dumps(p, sort_keys=True, separators=(",", ":"), default=str).encode())
    return h.hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    by_namespace: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.total if self.total else 0.0

    def bump(self, namespace: str, hit: bool) -> None:
        ns = self.by_namespace.setdefault(namespace, {"hits": 0, "misses": 0})
        if hit:
            self.hits += 1
            ns["hits"] += 1
        else:
            self.misses += 1
            ns["misses"] += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hit_rate, 4),
            "by_namespace": self.by_namespace,
        }


class ContentCache:
    """Process-safe SQLite-backed cache keyed by content hash."""

    def __init__(self, directory: Path | None = None, size_limit_gb: float = 20.0) -> None:
        directory = directory or (get_settings().cache_dir / "content")
        directory.mkdir(parents=True, exist_ok=True)
        self.directory = directory
        self._cache = diskcache.Cache(str(directory), size_limit=int(size_limit_gb * 1024**3))
        self.stats = CacheStats()
        self._lock = threading.Lock()

    def get(self, namespace: str, key: str, count: bool = True) -> Any | None:
        """The cached value or None; ``count=False`` leaves the hit/miss stats alone (the
        caller reports the lookup's outcome once with :meth:`count`)."""
        val = self._cache.get(f"{namespace}:{key}")
        if count:
            self.count(namespace, hit=val is not None)
        return val

    def count(self, namespace: str, hit: bool) -> None:
        with self._lock:
            self.stats.bump(namespace, hit=hit)

    def set(self, namespace: str, key: str, value: Any) -> None:
        self._cache.set(f"{namespace}:{key}", value)

    def get_or_call(self, namespace: str, key: str, fn: Callable[[], Any]) -> tuple[Any, bool]:
        """Return ``(value, was_cached)``."""
        val = self.get(namespace, key)
        if val is not None:
            return val, True
        val = fn()
        self.set(namespace, key, val)
        return val, False

    def __contains__(self, item: tuple[str, str]) -> bool:
        return f"{item[0]}:{item[1]}" in self._cache

    def reset_stats(self) -> None:
        with self._lock:
            self.stats = CacheStats()

    def close(self) -> None:
        self._cache.close()

    def __len__(self) -> int:
        return len(self._cache)


_shared: ContentCache | None = None
_shared_lock = threading.Lock()


def get_cache() -> ContentCache:
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = ContentCache()
        return _shared


def reset_cache_singleton() -> None:
    global _shared
    with _shared_lock:
        if _shared is not None:
            _shared.close()
        _shared = None

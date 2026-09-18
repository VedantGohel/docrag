"""Reciprocal Rank Fusion."""

from __future__ import annotations

from collections.abc import Sequence

from docrag.schemas import RetrievedItem


def rrf_scores(
    rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None
) -> dict[str, float]:
    """RRF score per id: sum over lists of ``w / (k + rank)`` with 1-based ranks.

    Ids missing from a list contribute nothing from that list (standard RRF).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights must match rankings")
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return scores


def rrf_rank(
    rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """Fused ranking, best first. Ties broken by id for determinism."""
    scores = rrf_scores(rankings, k, weights)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


def fuse_results(
    lists: Sequence[Sequence[RetrievedItem]],
    k: int = 60,
    top_n: int | None = None,
    source: str = "fused",
) -> list[RetrievedItem]:
    """Fuse several retrieval lists (dense/sparse/vision) with RRF into one ranked list."""
    by_id: dict[str, RetrievedItem] = {}
    rankings: list[list[str]] = []
    for lst in lists:
        ids = []
        for it in sorted(lst, key=lambda r: r.rank):
            ids.append(it.chunk_id)
            by_id.setdefault(it.chunk_id, it)
        rankings.append(ids)
    fused = rrf_rank(rankings, k)
    out: list[RetrievedItem] = []
    for rank, (cid, score) in enumerate(fused, start=1):
        base = by_id[cid]
        out.append(base.model_copy(update={"score": score, "rank": rank, "source": source}))
        if top_n and len(out) >= top_n:
            break
    return out

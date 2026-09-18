"""Spend tracking with a hard ceiling.

Every API call reports its token usage here. The running total is stored in a process-safe
diskcache (SQLite) so the ceiling applies across all processes in this checkout, and the run
aborts with :class:`SpendCeilingExceeded` the moment the ceiling is crossed.

Prices come from the model config (``models.<key>.input_price_per_m`` etc.), never from code.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import diskcache

from docrag.config import LLMModelConfig, get_settings
from docrag.schemas import Usage

_SPEND_KEY = "spend_microusd_total"
_CALLS_KEY = "api_calls_total"
_MICRO = 1_000_000


class SpendCeilingExceeded(RuntimeError):
    """Raised when cumulative API spend would exceed the configured ceiling."""


@dataclass(frozen=True)
class CostEstimate:
    input_tokens: int
    output_tokens: int
    cost_usd: float


def price(
    cfg: LLMModelConfig, input_tokens: int, output_tokens: int, cache_read_tokens: int = 0
) -> float:
    """Dollar cost for a call. Cache reads are billed at 10% of input price (Anthropic)."""
    uncached = max(0, input_tokens - cache_read_tokens)
    return (
        uncached * cfg.input_price_per_m / _MICRO
        + cache_read_tokens * cfg.input_price_per_m * 0.1 / _MICRO
        + output_tokens * cfg.output_price_per_m / _MICRO
    )


def estimate(cfg: LLMModelConfig, input_tokens: int, output_tokens: int) -> CostEstimate:
    return CostEstimate(input_tokens, output_tokens, price(cfg, input_tokens, output_tokens))


class SpendTracker:
    """Cumulative spend ledger with a hard ceiling. Thread- and process-safe."""

    def __init__(self, ledger_dir: Path | None = None, ceiling_usd: float | None = None) -> None:
        settings = get_settings()
        self.ceiling_usd = float(
            settings.docrag_spend_ceiling_usd if ceiling_usd is None else ceiling_usd
        )
        ledger_dir = ledger_dir or (settings.cache_dir / "spend")
        ledger_dir.mkdir(parents=True, exist_ok=True)
        self._cache = diskcache.Cache(str(ledger_dir))
        self._lock = threading.Lock()
        self._session_usd = 0.0
        self._session_calls = 0

    # -- reads --------------------------------------------------------------------------
    @property
    def total_usd(self) -> float:
        return int(self._cache.get(_SPEND_KEY, 0)) / _MICRO

    @property
    def session_usd(self) -> float:
        return self._session_usd

    @property
    def session_calls(self) -> int:
        return self._session_calls

    @property
    def total_calls(self) -> int:
        return int(self._cache.get(_CALLS_KEY, 0))

    @property
    def remaining_usd(self) -> float:
        return self.ceiling_usd - self.total_usd

    # -- writes -------------------------------------------------------------------------
    def check_projection(self, projected_usd: float, what: str = "planned work") -> None:
        """Abort *before* starting work whose projected spend would cross the ceiling."""
        if self.total_usd + projected_usd > self.ceiling_usd:
            raise SpendCeilingExceeded(
                f"{what}: projected ${projected_usd:.2f} + spent ${self.total_usd:.2f} "
                f"exceeds ceiling ${self.ceiling_usd:.2f}"
            )

    def record(self, usage: Usage) -> float:
        """Add a call's cost to the ledger; raise if the ceiling is now exceeded."""
        micro = round(usage.cost_usd * _MICRO)
        with self._lock:
            total = int(self._cache.incr(_SPEND_KEY, micro, default=0))
            self._cache.incr(_CALLS_KEY, 1, default=0)
            self._session_usd += usage.cost_usd
            self._session_calls += 1
        if total / _MICRO > self.ceiling_usd:
            raise SpendCeilingExceeded(
                f"Spend ${total / _MICRO:.2f} exceeds ceiling ${self.ceiling_usd:.2f}; aborting."
            )
        return total / _MICRO

    def reset(self) -> None:
        with self._lock:
            self._cache.set(_SPEND_KEY, 0)
            self._cache.set(_CALLS_KEY, 0)
            self._session_usd = 0.0
            self._session_calls = 0

    def close(self) -> None:
        self._cache.close()


_tracker: SpendTracker | None = None
_tracker_lock = threading.Lock()


def get_tracker() -> SpendTracker:
    global _tracker
    with _tracker_lock:
        if _tracker is None:
            _tracker = SpendTracker()
        return _tracker


def reset_tracker_singleton() -> None:
    """Testing hook: drop the cached tracker so settings changes take effect."""
    global _tracker
    with _tracker_lock:
        if _tracker is not None:
            _tracker.close()
        _tracker = None

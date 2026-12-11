"""Bounded parallel API work: per-provider concurrency gates and an ordered parallel map.

* :class:`ProviderGate` - at most ``limits.max_concurrency`` requests in flight per provider
  account (concurrency group). A per-minute 429 halves the group's current limit and pauses the
  whole group for the provider's Retry-After; every success adds ``1 / limit``, so the limit
  climbs back by one per window of successes (AIMD). A billing stop (HTTP 402) closes the gate:
  queued and later requests of the group fail fast instead of being sent.
* :func:`parallel_map` - runs a function over items on a thread pool and returns the results
  in input order. The first failure stops the map: items not started yet are skipped, items in
  flight finish (their API calls are paid for and cached), then the failure is raised.

The rate limits themselves (rps / rpm / tpm, daily quotas) stay in
:class:`docrag.utils.usage.RateLimiter`, which is thread- and process-safe; spend is reserved
per request by :class:`docrag.utils.cost.SpendTracker`.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import cast

from docrag.utils.logging import get_logger
from docrag.utils.usage import QuotaStop

log = get_logger(__name__)


def _now() -> float:
    """Wall clock (a module-level seam so tests can move time)."""
    return time.time()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


class ProviderStopped(QuotaStop):
    """An earlier request of the same provider account was refused for billing reasons."""


@dataclass
class GateStats:
    peak_in_flight: int = 0
    rate_limited: int = 0  # per-minute 429s seen by the group
    lowest_limit: float = 0.0
    wait_s: float = 0.0  # time requests spent waiting for a slot or a pause


class ProviderGate:
    """Concurrency limit of one provider account, with AIMD on per-minute 429s."""

    def __init__(self, name: str, max_concurrency: int) -> None:
        self.name = name
        self.max_concurrency = max(1, int(max_concurrency))
        self.limit = float(self.max_concurrency)
        self.in_flight = 0
        self.paused_until = 0.0
        self.stats = GateStats(lowest_limit=self.limit)
        self._stopped: str | None = None
        self._cond = threading.Condition()

    def acquire(self) -> float:
        """Block until a request of this group may be sent; returns the seconds waited."""
        waited = 0.0
        while True:
            with self._cond:
                if self._stopped is not None:
                    raise ProviderStopped(self._stopped)
                pause = self.paused_until - _now()
                if pause <= 0:
                    if self.in_flight < int(self.limit):
                        self.in_flight += 1
                        self.stats.peak_in_flight = max(self.stats.peak_in_flight, self.in_flight)
                        self.stats.wait_s += waited
                        return waited
                    t0 = time.monotonic()
                    self._cond.wait(timeout=1.0)  # a release or a stop wakes us earlier
                    waited += time.monotonic() - t0
                    continue
            _sleep(pause)  # the group is paused after a 429: sleep it off, then look again
            waited += pause

    def release(self, ok: bool) -> None:
        """A request of this group finished (``ok``: served without a 429)."""
        with self._cond:
            self.in_flight = max(0, self.in_flight - 1)
            if ok and self.limit < self.max_concurrency:
                self.limit = min(float(self.max_concurrency), self.limit + 1.0 / self.limit)
            self._cond.notify_all()

    def rate_limited(self, delay_s: float) -> None:
        """A per-minute 429: halve the limit and pause the whole group for ``delay_s``."""
        with self._cond:
            self.limit = max(1.0, self.limit / 2.0)
            self.paused_until = max(self.paused_until, _now() + max(0.0, delay_s))
            self.stats.rate_limited += 1
            self.stats.lowest_limit = min(self.stats.lowest_limit, self.limit)
            self._cond.notify_all()
        log.warning(
            "%s: HTTP 429, concurrency now %d of %d, group paused %.1f s",
            self.name,
            int(self.limit),
            self.max_concurrency,
            delay_s,
        )

    def narrow(self, max_concurrency: int) -> None:
        """Two configs in one process disagree on the group's maximum: keep the smaller."""
        with self._cond:
            new = max(1, min(self.max_concurrency, int(max_concurrency)))
            if new != self.max_concurrency:
                log.warning(
                    "%s: max_concurrency %d and %d configured; using %d",
                    self.name,
                    self.max_concurrency,
                    max_concurrency,
                    new,
                )
            self.max_concurrency = new
            self.limit = min(self.limit, float(new))

    def stop(self, reason: BaseException) -> None:
        """Close the gate: no request of this group is sent any more in this process."""
        with self._cond:
            if self._stopped is None:
                self._stopped = f"{self.name}: not sent, an earlier request was refused: {reason}"
            self._cond.notify_all()


_gates: dict[str, ProviderGate] = {}
_gates_lock = threading.Lock()


def gate_for(group: str, max_concurrency: int) -> ProviderGate:
    """The process-wide gate of a concurrency group (created on first use)."""
    with _gates_lock:
        gate = _gates.get(group)
        if gate is None:
            gate = _gates[group] = ProviderGate(group, max_concurrency)
        elif gate.max_concurrency != max(1, int(max_concurrency)):
            gate.narrow(max_concurrency)
        return gate


def gate_stats() -> dict[str, GateStats]:
    with _gates_lock:
        return {name: g.stats for name, g in _gates.items()}


def reset_gates() -> None:
    """Testing hook (and a fresh start): forget every gate, its limit and any stop."""
    with _gates_lock:
        _gates.clear()


def parallel_map[T, R](fn: Callable[[T], R], items: Sequence[T], workers: int) -> list[R]:
    """``[fn(x) for x in items]`` on up to ``workers`` threads, results in input order.

    ``workers <= 1`` runs strictly sequentially in the calling thread. Otherwise the first
    exception stops the map: items not yet started are skipped, running ones finish, and the
    exception that happened first is raised (later ones are logged).
    """
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    results: list[R | None] = [None] * len(items)
    errors: list[tuple[float, int, BaseException]] = []
    stop = threading.Event()
    lock = threading.Lock()

    def run(i: int) -> None:
        if stop.is_set():
            return
        try:
            results[i] = fn(items[i])
        except BaseException as e:
            with lock:
                errors.append((time.monotonic(), i, e))
            stop.set()

    ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="docrag-worker")
    try:
        for f in [ex.submit(run, i) for i in range(len(items))]:
            f.result()
    except BaseException:
        # Interrupted in the calling thread (the session runner's deadline stop sends SIGINT):
        # items not yet started are dropped and only the running ones finish.
        stop.set()
        ex.shutdown(wait=True, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    if errors:
        errors.sort(key=lambda e: e[0])
        first = errors[0]
        if len(errors) > 1:
            log.warning(
                "%d items failed; raising the first (item %d): %s",
                len(errors),
                first[1],
                first[2],
            )
        raise first[2]
    return cast(list[R], results)

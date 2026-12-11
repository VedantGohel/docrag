"""Spend tracking with hard ceilings: one for all API calls, optional ones per model family.

Every API call reports its cost here. The ledger is a process-safe diskcache (SQLite), so the
ceilings apply across all processes using it. It keeps one counter per *origin* (this laptop,
each Kaggle session run) and model family, and every origin only ever increases its own
counters. Ledgers from different machines therefore merge by taking the larger value of each
counter (:meth:`SpendTracker.merge_from`), and a ceiling checked against the merged ledger is
global: the laptop and every Kaggle session share one budget. Spend the meter missed can be added
by hand, under a labelled ``estimate:`` origin (:meth:`SpendTracker.record_estimate`); the
ceilings count it and every report marks it as an estimate.

Prices come from the model config (``models.<key>.input_price_per_m``, ``price_changes``),
never from code.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import diskcache

from docrag.config import LLMModelConfig, get_settings
from docrag.schemas import Usage
from docrag.utils.logging import get_logger

log = get_logger(__name__)

_LEGACY_SPEND_KEY = "spend_microusd_total"
_LEGACY_CALLS_KEY = "api_calls_total"
_SPEND = "spend"
_CALLS = "calls"
_SEP = "|"
_MICRO = 1_000_000
UNKNOWN_FAMILY = "unknown"
# An origin holding an amount set by hand (spend the meter missed), not metered calls.
ESTIMATE_ORIGIN = "estimate:"


def estimate_entries(counters: dict[str, int]) -> list[dict[str, Any]]:
    """The amounts in a ledger that were set by hand (:meth:`SpendTracker.record_estimate`):
    label, family and USD each."""
    out = []
    for k, v in sorted(counters.items()):
        kind, origin, family = k.split(_SEP, 2)
        if kind == _SPEND and origin.startswith(ESTIMATE_ORIGIN):
            out.append(
                {"label": origin[len(ESTIMATE_ORIGIN) :], "family": family, "usd": v / _MICRO}
            )
    return out


def estimate_text(entry: dict[str, Any]) -> str:
    """How every spend report names an estimated amount."""
    return f"estimated {entry['label']}: ${entry['usd']:.2f} (not console-verified)"


class SpendCeilingExceeded(RuntimeError):
    """Raised when cumulative API spend would exceed a configured ceiling."""


@dataclass(frozen=True)
class Reservation:
    """Worst-case cost of one request, held against the ceilings while it is in flight."""

    id: int
    family: str
    micro: int


@dataclass(frozen=True)
class CostEstimate:
    input_tokens: int
    output_tokens: int
    cost_usd: float


def prices_on(cfg: LLMModelConfig, day: dt.date | None = None) -> tuple[float, float]:
    """(input, output) USD per 1M tokens on ``day`` (UTC today by default): the base prices,
    replaced by the latest ``price_changes`` entry that has started."""
    day = day or dt.datetime.now(dt.UTC).date()
    inp, out = cfg.input_price_per_m, cfg.output_price_per_m
    for change in sorted(cfg.price_changes, key=lambda c: c.from_date):
        if dt.date.fromisoformat(change.from_date) <= day:
            inp, out = change.input_price_per_m, change.output_price_per_m
    return inp, out


def price(
    cfg: LLMModelConfig,
    input_tokens: int,
    output_tokens: int,
    cache_read_tokens: int = 0,
    day: dt.date | None = None,
) -> float:
    """Dollar cost for a call. Cache reads are billed at 10% of input price (Anthropic)."""
    inp, out = prices_on(cfg, day)
    uncached = max(0, input_tokens - cache_read_tokens)
    return (
        uncached * inp / _MICRO
        + cache_read_tokens * inp * 0.1 / _MICRO
        + output_tokens * out / _MICRO
    )


def estimate(cfg: LLMModelConfig, input_tokens: int, output_tokens: int) -> CostEstimate:
    return CostEstimate(input_tokens, output_tokens, price(cfg, input_tokens, output_tokens))


def _key(kind: str, origin: str, family: str) -> str:
    return _SEP.join((kind, origin, family))


class SpendTracker:
    """Cumulative spend ledger with hard ceilings. Thread- and process-safe."""

    def __init__(
        self,
        ledger_dir: Path | None = None,
        ceiling_usd: float | None = None,
        family_ceilings_usd: dict[str, float] | None = None,
        origin: str | None = None,
    ) -> None:
        settings = get_settings()
        self.ceiling_usd = float(
            settings.docrag_spend_ceiling_usd if ceiling_usd is None else ceiling_usd
        )
        self.family_ceilings_usd = dict(
            settings.spend_family_ceilings() if family_ceilings_usd is None else family_ceilings_usd
        )
        self.origin = origin or settings.docrag_ledger_origin
        self.ledger_dir = ledger_dir or (settings.cache_dir / "spend")
        self.ledger_dir.mkdir(parents=True, exist_ok=True)
        self._cache = diskcache.Cache(str(self.ledger_dir))
        self._lock = threading.Lock()
        self._session_usd = 0.0
        self._session_calls = 0
        # In-flight reservations of this process (threads), by family, in micro-USD.
        self._reserved: dict[str, int] = {}
        self._reservations: dict[int, Reservation] = {}
        self._next_reservation = 0
        self._settled = threading.Condition(threading.Lock())
        self._migrate_legacy()

    def _migrate_legacy(self) -> None:
        """Ledgers written before per-origin counters kept one total: keep it as 'legacy'."""
        with self._lock, self._cache.transact():
            spend = self._cache.pop(_LEGACY_SPEND_KEY, None)
            calls = self._cache.pop(_LEGACY_CALLS_KEY, None)
            if spend:
                self._cache.incr(_key(_SPEND, "legacy", UNKNOWN_FAMILY), int(spend), default=0)
            if calls:
                self._cache.incr(_key(_CALLS, "legacy", UNKNOWN_FAMILY), int(calls), default=0)

    # -- reads --------------------------------------------------------------------------
    def counters(self) -> dict[str, int]:
        return {
            str(k): int(self._cache.get(k, 0))
            for k in self._cache.iterkeys()
            if str(k).startswith((_SPEND + _SEP, _CALLS + _SEP))
        }

    def _sum(self, kind: str, family: str | None = None, origin: str | None = None) -> int:
        total = 0
        for k, v in self.counters().items():
            k_kind, k_origin, k_family = k.split(_SEP, 2)
            if k_kind != kind or (family and k_family != family) or (origin and k_origin != origin):
                continue
            total += v
        return total

    @property
    def total_usd(self) -> float:
        return self._sum(_SPEND) / _MICRO

    def family_usd(self, family: str) -> float:
        return self._sum(_SPEND, family=family) / _MICRO

    def by_family(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in self.counters().items():
            kind, _, family = k.split(_SEP, 2)
            if kind == _SPEND:
                out[family] = out.get(family, 0.0) + v / _MICRO
        return out

    def by_origin(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in self.counters().items():
            kind, origin, _ = k.split(_SEP, 2)
            if kind == _SPEND:
                out[origin] = out.get(origin, 0.0) + v / _MICRO
        return out

    @property
    def session_usd(self) -> float:
        return self._session_usd

    @property
    def session_calls(self) -> int:
        return self._session_calls

    @property
    def total_calls(self) -> int:
        return self._sum(_CALLS)

    @property
    def remaining_usd(self) -> float:
        return self.ceiling_usd - self.total_usd

    # -- writes -------------------------------------------------------------------------
    def check_projection(
        self,
        projected_usd: float,
        what: str = "planned work",
        by_family: dict[str, float] | None = None,
    ) -> None:
        """Abort *before* starting work whose projected spend would cross a ceiling."""
        if self.total_usd + projected_usd > self.ceiling_usd:
            raise SpendCeilingExceeded(
                f"{what}: projected ${projected_usd:.2f} + spent ${self.total_usd:.2f} "
                f"exceeds ceiling ${self.ceiling_usd:.2f}"
            )
        for family, usd in (by_family or {}).items():
            cap = self.family_ceilings_usd.get(family)
            if cap is not None and self.family_usd(family) + usd > cap:
                raise SpendCeilingExceeded(
                    f"{what}: projected ${usd:.2f} for {family} + spent "
                    f"${self.family_usd(family):.2f} exceeds the {family} ceiling ${cap:.2f}"
                )

    def record(self, usage: Usage, family: str | None = None) -> float:
        """Add a call's cost to the ledger; raise if a ceiling is now exceeded."""
        family = family or UNKNOWN_FAMILY
        micro = round(usage.cost_usd * _MICRO)
        with self._lock:
            self._cache.incr(_key(_SPEND, self.origin, family), micro, default=0)
            self._cache.incr(_key(_CALLS, self.origin, family), 1, default=0)
            self._session_usd += usage.cost_usd
            self._session_calls += 1
        total = self.total_usd
        if total > self.ceiling_usd:
            raise SpendCeilingExceeded(
                f"Spend ${total:.2f} exceeds ceiling ${self.ceiling_usd:.2f}; aborting."
            )
        cap = self.family_ceilings_usd.get(family)
        if cap is not None and self.family_usd(family) > cap:
            raise SpendCeilingExceeded(
                f"{family} spend ${self.family_usd(family):.2f} exceeds the {family} ceiling "
                f"${cap:.2f} (DOCRAG_SPEND_CEILING_BY_FAMILY_USD); aborting."
            )
        return total

    # -- reservations (parallel calls) --------------------------------------------------
    @property
    def reserved_usd(self) -> float:
        """Worst-case cost of the requests in flight in this process."""
        with self._settled:
            return sum(self._reserved.values()) / _MICRO

    def _refusal(self, micro: int, family: str, what: str) -> tuple[str, bool] | None:
        """Why reserving ``micro`` more would break a ceiling, and whether waiting for the
        requests in flight could make room (they usually settle below their reservation)."""
        held = sum(self._reserved.values())
        spent = self._sum(_SPEND)
        limits: list[tuple[str | None, float, int, int]] = [(None, self.ceiling_usd, spent, held)]
        cap = self.family_ceilings_usd.get(family)
        if cap is not None:
            limits.append(
                (family, cap, self._sum(_SPEND, family=family), self._reserved.get(family, 0))
            )
        for fam, ceiling, used, in_flight in limits:
            limit = round(ceiling * _MICRO)
            if used + in_flight + micro <= limit:
                continue
            name = f"the {fam} ceiling" if fam else "the ceiling"
            return (
                f"{what}: worst case ${micro / _MICRO:.4f} + in flight ${in_flight / _MICRO:.4f} "
                f"+ spent ${used / _MICRO:.4f} would exceed {name} ${ceiling:.2f}",
                used + micro <= limit and in_flight > 0,
            )
        return None

    def reserve(
        self, usd: float, family: str | None = None, what: str = "the next request"
    ) -> Reservation:
        """Hold a request's worst-case cost against the ceilings BEFORE it is sent.

        Waits while requests in flight could still make room; raises
        :class:`SpendCeilingExceeded` (nothing sent) when the request cannot fit. Every
        reservation ends with :meth:`settle` (the request was served) or :meth:`release`.
        """
        family = family or UNKNOWN_FAMILY
        micro = max(0, math.ceil(usd * _MICRO))
        with self._settled:
            while True:
                refusal = self._refusal(micro, family, what)
                if refusal is None:
                    self._next_reservation += 1
                    r = Reservation(self._next_reservation, family, micro)
                    self._reservations[r.id] = r
                    self._reserved[family] = self._reserved.get(family, 0) + micro
                    return r
                reason, may_fit = refusal
                if not may_fit:
                    raise SpendCeilingExceeded(f"{reason}; stopping before sending it")
                self._settled.wait(timeout=5.0)

    def release(self, r: Reservation) -> None:
        """Drop a reservation whose request was not served (nothing is billed)."""
        with self._settled:
            if self._reservations.pop(r.id, None) is not None:
                self._reserved[r.family] -= r.micro
                if not self._reserved[r.family]:
                    del self._reserved[r.family]
            self._settled.notify_all()

    def settle(self, r: Reservation, usage: Usage) -> float:
        """Record a served request's real cost, then drop its reservation.

        Recorded first, so the cost is never invisible to other threads in between. Raises
        :class:`SpendCeilingExceeded` like :meth:`record` if the real cost came out above
        the reservation and crossed a ceiling."""
        if round(usage.cost_usd * _MICRO) > r.micro:
            log.warning(
                "%s request cost $%.6f, above its reservation $%.6f",
                r.family,
                usage.cost_usd,
                r.micro / _MICRO,
            )
        try:
            return self.record(usage, family=r.family)
        finally:
            self.release(r)

    def merge_counters(self, counters: dict[str, int]) -> dict[str, int]:
        """Fold counters from another ledger in (e.g. a Kaggle session's): per counter, keep
        the larger value. Returns the counters that changed."""
        changed: dict[str, int] = {}
        with self._lock, self._cache.transact():
            for key, value in counters.items():
                if not str(key).startswith((_SPEND + _SEP, _CALLS + _SEP)):
                    continue
                if int(value) > int(self._cache.get(key, 0)):
                    self._cache.set(key, int(value))
                    changed[key] = int(value)
        return changed

    def record_estimate(self, family: str, usd: float, label: str) -> dict[str, int]:
        """Add spend the meter missed as an amount set by hand, under its own origin
        (``estimate:<label>``). Every ceiling counts it, every spend report shows it as an
        estimate (:func:`estimate_text`), and it travels to and from the Kaggle sessions like
        any counter. Recording it again changes nothing; counters merge by maximum, so it can be
        raised but never lowered. Returns the counters that changed."""
        if not label.strip() or _SEP in label:
            raise ValueError(f"an estimate needs a label without {_SEP!r}: {label!r}")
        if not family.strip() or _SEP in family:
            raise ValueError(f"not a model family: {family!r}")
        if not math.isfinite(usd) or usd <= 0:
            raise ValueError(f"an estimate is a positive amount in USD, not {usd!r}")
        key = _key(_SPEND, ESTIMATE_ORIGIN + label.strip(), family.strip())
        return self.merge_counters({key: round(usd * _MICRO)})

    def merge_from(self, other_dir: Path) -> dict[str, int]:
        """Fold another ledger directory in (see :meth:`merge_counters`)."""
        other = diskcache.Cache(str(other_dir))
        try:
            counters = {str(k): int(other.get(k, 0)) for k in other.iterkeys()}
        finally:
            other.close()
        return self.merge_counters(counters)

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

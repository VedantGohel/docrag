"""Usage ledger and client-side rate limiter for (free-tier) API models.

One SQLite file under ``data/cache/usage/`` holds, per model:

* ``usage_daily``     - requests and input/output tokens per quota day (the ledger shown by
                        ``docrag status``; prices may be 0 on free tiers but usage still counts)
* ``recent_requests`` - a 60-second sliding window used to pace rps / rpm / tpm
* ``quota_stops``     - "the provider said the daily (monthly) quota is used up" markers

Every update runs in a ``BEGIN IMMEDIATE`` transaction, so the limits hold across all
processes of this checkout, like the spend ceiling does.

Behaviour (see ``RateLimitConfig``):

* per-minute limits: :meth:`RateLimiter.acquire` sleeps until the request fits;
* daily / monthly quota used up (local counter, or a marker set from the provider's 429 body):
  :class:`QuotaExhausted` is raised. Nothing retries and nothing falls back to another model;
  the CLI prints the message and exits, and re-running the same command resumes from the
  content cache.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from docrag.config import LLMModelConfig, RateLimitConfig, get_settings
from docrag.utils.logging import get_logger

log = get_logger(__name__)

WINDOW_S = 60.0
EXIT_CODE_QUOTA_STOP = 3


def _now() -> float:
    """Wall clock (a module-level seam so tests can move time)."""
    return time.time()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS usage_daily (
    model TEXT NOT NULL,
    day TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (model, day)
);
CREATE TABLE IF NOT EXISTS recent_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    model TEXT NOT NULL,
    ts REAL NOT NULL,
    tokens INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS recent_requests_model_ts ON recent_requests (model, ts);
CREATE TABLE IF NOT EXISTS quota_stops (
    model TEXT NOT NULL,
    period TEXT NOT NULL,
    until_ts REAL NOT NULL,
    PRIMARY KEY (model, period)
);
-- Usage made elsewhere (other machines, earlier Kaggle sessions), merged in by origin. Each
-- origin's counters only grow, so a merge keeps the larger value and never double counts.
CREATE TABLE IF NOT EXISTS usage_imported (
    origin TEXT NOT NULL,
    model TEXT NOT NULL,
    day TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (origin, model, day)
);
"""


class QuotaStop(RuntimeError):
    """A clean, expected stop: the work is resumable by re-running the same command."""


class QuotaExhausted(QuotaStop):
    """The daily or monthly quota of a model is used up."""

    def __init__(self, model: str, period: str, resets_at: datetime) -> None:
        self.model = model
        self.period = period
        self.resets_at = resets_at
        super().__init__(
            f"{model} {period} quota used; resets at {format_local(resets_at)}; "
            "rerun the same command to continue"
        )


class BillingStop(QuotaStop):
    """The provider refused the request for billing reasons (no credits, monthly budget or
    spending limit reached). Waiting does not help, so nothing is retried."""

    def __init__(self, model: str, status_code: int, detail: str) -> None:
        self.model = model
        self.status_code = status_code
        super().__init__(
            f"{model}: the provider refused the request with HTTP {status_code} ({detail}). "
            "This is a billing or budget limit (credits, monthly budget or spending limit), "
            "not a rate limit, and it does not clear by waiting. Check the provider console; "
            "then rerun the same command to continue"
        )


class RateLimitStop(QuotaStop):
    """The provider kept answering 429 (or asked for a very long wait); we stop, never spin."""


def format_local(dt: datetime) -> str:
    """``dt`` in the user's display time zone (``DOCRAG_DISPLAY_TZ``), e.g. ``2026-11-12 13:30 IST``."""
    return dt.astimezone(ZoneInfo(get_settings().docrag_display_tz)).strftime("%Y-%m-%d %H:%M %Z")


@dataclass(frozen=True)
class DayUsage:
    model: str
    day: str
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class UsageStore:
    """SQLite-backed ledger + limiter state. Thread- and process-safe."""

    def __init__(self, path: Path | None = None, read_only: bool = False) -> None:
        self.path = path or default_store_path()
        self.read_only = read_only
        self._lock = threading.RLock()
        if read_only:
            uri = f"file:{self.path.as_posix()}?mode=ro"
            self._con = sqlite3.connect(uri, uri=True, timeout=30, check_same_thread=False)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._con = self._open()
            except sqlite3.DatabaseError:
                # A ledger damaged by a power loss must not block every later run: the
                # provider still enforces its quotas, so start a fresh one and keep the old.
                broken = self.path.with_name(f"{self.path.name}.corrupt-{int(time.time())}")
                self.path.replace(broken)
                log.warning("usage ledger was unreadable; moved to %s and recreated", broken)
                self._con = self._open()

    def _open(self) -> sqlite3.Connection:
        """Open for writing. ``synchronous=OFF``: every call commits two or three times and a
        synced commit costs ~170 ms on a hard disk (measured: 1.3 s per API call), so commits
        are not fsynced. An application crash cannot corrupt the file; an OS crash could,
        which the integrity check here catches on the next start."""
        con = sqlite3.connect(
            str(self.path), timeout=30, isolation_level=None, check_same_thread=False
        )
        try:
            con.execute("PRAGMA synchronous=OFF")
            if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise sqlite3.DatabaseError("usage ledger failed its integrity check")
            con.executescript(_SCHEMA)
        except sqlite3.DatabaseError:
            con.close()
            raise
        return con

    # -- reads (this origin's usage plus what was merged in from others) -----------------
    def _usage_view(self) -> str:
        """A subquery over local and imported usage (old read-only ledgers lack the table)."""
        with self._lock:
            has = self._con.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'usage_imported'"
            ).fetchone()
        local = "SELECT model, day, requests, input_tokens, output_tokens FROM usage_daily"
        if not has:
            return f"({local})"
        return (
            f"({local} UNION ALL SELECT model, day, requests, input_tokens, output_tokens "
            "FROM usage_imported)"
        )

    def day_usage(self, model: str, day: str) -> DayUsage:
        view = self._usage_view()
        with self._lock:
            row = self._con.execute(
                "SELECT COALESCE(SUM(requests), 0), COALESCE(SUM(input_tokens), 0), "
                f"COALESCE(SUM(output_tokens), 0) FROM {view} WHERE model = ? AND day = ?",
                (model, day),
            ).fetchone()
        return DayUsage(model, day, *row) if row else DayUsage(model, day)

    def month_tokens(self, model: str, month: str) -> int:
        """Tokens used in a calendar month (``YYYY-MM``)."""
        view = self._usage_view()
        with self._lock:
            row = self._con.execute(
                "SELECT COALESCE(SUM(input_tokens + output_tokens), 0) "
                f"FROM {view} WHERE model = ? AND day LIKE ?",
                (model, f"{month}-%"),
            ).fetchone()
        return int(row[0])

    def all_usage(self) -> list[DayUsage]:
        view = self._usage_view()
        with self._lock:
            rows = self._con.execute(
                "SELECT model, day, SUM(requests), SUM(input_tokens), SUM(output_tokens) "
                f"FROM {view} GROUP BY model, day ORDER BY model, day"
            ).fetchall()
        return [DayUsage(*r) for r in rows]

    # -- merging across machines --------------------------------------------------------
    def export_rows(self, origin: str) -> list[dict[str, object]]:
        """This ledger's usage by origin: its own rows under ``origin``, plus the imported
        rows under theirs (so usage passes along a chain of sessions)."""
        with self._lock:
            own = self._con.execute(
                "SELECT model, day, requests, input_tokens, output_tokens FROM usage_daily"
            ).fetchall()
            other = self._con.execute(
                "SELECT origin, model, day, requests, input_tokens, output_tokens "
                "FROM usage_imported"
            ).fetchall()
        rows = [
            {
                "origin": origin,
                "model": m,
                "day": d,
                "requests": r,
                "input_tokens": i,
                "output_tokens": o,
            }
            for m, d, r, i, o in own
        ]
        rows += [
            {
                "origin": g,
                "model": m,
                "day": d,
                "requests": r,
                "input_tokens": i,
                "output_tokens": o,
            }
            for g, m, d, r, i, o in other
        ]
        return rows

    def merge_rows(self, rows: list[dict[str, object]], own_origin: str) -> int:
        """Merge usage from elsewhere, keeping per (origin, model, day) the larger counts.
        Rows of ``own_origin`` are skipped: this ledger's own counts are authoritative."""
        n = 0
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                for r in rows:
                    if r["origin"] == own_origin:
                        continue
                    self._con.execute(
                        "INSERT INTO usage_imported (origin, model, day, requests, input_tokens, "
                        "output_tokens) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (origin, model, day) "
                        "DO UPDATE SET requests = MAX(requests, excluded.requests), "
                        "input_tokens = MAX(input_tokens, excluded.input_tokens), "
                        "output_tokens = MAX(output_tokens, excluded.output_tokens)",
                        (
                            r["origin"],
                            r["model"],
                            r["day"],
                            r["requests"],
                            r["input_tokens"],
                            r["output_tokens"],
                        ),
                    )
                    n += 1
                self._con.execute("COMMIT")
            except BaseException:
                self._con.execute("ROLLBACK")
                raise
        return n

    def merge_stops(self, stops: list[tuple[str, str, float]]) -> None:
        """Quota stops recorded elsewhere apply here too (the provider's quota is shared)."""
        for model, period, until in stops:
            current = self.stop_until(model, period)
            if current is None or until > current:
                self.set_stop(model, period, until)

    def stop_until(self, model: str, period: str) -> float | None:
        with self._lock:
            row = self._con.execute(
                "SELECT until_ts FROM quota_stops WHERE model = ? AND period = ?", (model, period)
            ).fetchone()
        return float(row[0]) if row else None

    # -- writes -------------------------------------------------------------------------
    def set_stop(self, model: str, period: str, until_ts: float) -> None:
        with self._lock:
            self._con.execute(
                "INSERT INTO quota_stops (model, period, until_ts) VALUES (?, ?, ?) "
                "ON CONFLICT (model, period) DO UPDATE SET until_ts = excluded.until_ts",
                (model, period, until_ts),
            )

    def clear_stops(self, model: str | None = None) -> int:
        """Forget recorded quota stops (all models, or one ``family/model`` key); returns how
        many were removed. For when the cause is gone early, e.g. billing was enabled."""
        with self._lock:
            if model is None:
                cur = self._con.execute("DELETE FROM quota_stops")
            else:
                cur = self._con.execute("DELETE FROM quota_stops WHERE model = ?", (model,))
        return int(cur.rowcount or 0)

    def stops(self) -> list[tuple[str, str, float]]:
        with self._lock:
            rows = self._con.execute(
                "SELECT model, period, until_ts FROM quota_stops ORDER BY model, period"
            ).fetchall()
        return [(str(m), str(p), float(t)) for m, p, t in rows]

    def settle_request(
        self, request_id: int, model: str, day: str, input_tokens: int, output_tokens: int
    ) -> None:
        """Replace a request's token estimate with its real usage and add it to the day."""
        with self._lock:
            self._con.execute("BEGIN IMMEDIATE")
            try:
                self._con.execute(
                    "UPDATE recent_requests SET tokens = ? WHERE id = ?",
                    (input_tokens + output_tokens, request_id),
                )
                self._con.execute(
                    "INSERT INTO usage_daily (model, day, input_tokens, output_tokens) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT (model, day) DO UPDATE SET "
                    "input_tokens = input_tokens + excluded.input_tokens, "
                    "output_tokens = output_tokens + excluded.output_tokens",
                    (model, day, input_tokens, output_tokens),
                )
                self._con.execute("COMMIT")
            except BaseException:
                self._con.execute("ROLLBACK")
                raise

    def close(self) -> None:
        with self._lock:
            self._con.close()


def default_store_path() -> Path:
    return get_settings().cache_dir / "usage" / "usage.sqlite3"


def next_daily_reset(limits: RateLimitConfig, ts: float) -> datetime:
    """First daily reset (``daily_reset_time`` in ``daily_reset_tz``) strictly after ``ts``."""
    tz = ZoneInfo(limits.daily_reset_tz)
    hh, mm = limits.daily_reset_time.split(":")
    offset = timedelta(hours=int(hh), minutes=int(mm))
    day = (datetime.fromtimestamp(ts, tz) - offset).date() + timedelta(days=1)
    return datetime(day.year, day.month, day.day, tzinfo=tz) + offset


class RateLimiter:
    """Paces one model's calls and enforces its daily / monthly quota across processes."""

    def __init__(
        self,
        model_key: str,
        model_name: str,
        limits: RateLimitConfig,
        store: UsageStore,
        clock: Callable[[], float] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        self.key = model_key
        self.model_name = model_name
        self.limits = limits
        self.store = store
        self.clock = clock or (lambda: _now())
        self.sleep = sleep or (lambda s: _sleep(s))
        self._tz = ZoneInfo(limits.daily_reset_tz)
        hh, mm = limits.daily_reset_time.split(":")
        self._reset_offset = timedelta(hours=int(hh), minutes=int(mm))

    # -- quota calendar -------------------------------------------------------------------
    def quota_day(self, ts: float | None = None) -> str:
        """Label (``YYYY-MM-DD``) of the quota day containing ``ts``."""
        local = datetime.fromtimestamp(self.clock() if ts is None else ts, self._tz)
        return (local - self._reset_offset).date().isoformat()

    def next_daily_reset(self, ts: float | None = None) -> datetime:
        return next_daily_reset(self.limits, self.clock() if ts is None else ts)

    def next_monthly_reset(self, ts: float | None = None) -> datetime:
        local = datetime.fromtimestamp(self.clock() if ts is None else ts, self._tz)
        year, month = (local.year + 1, 1) if local.month == 12 else (local.year, local.month + 1)
        return datetime(year, month, 1, tzinfo=self._tz)

    def _month(self, ts: float) -> str:
        return datetime.fromtimestamp(ts, self._tz).strftime("%Y-%m")

    # -- quota checks ---------------------------------------------------------------------
    def _check_quota(self, now: float, est_tokens: int) -> None:
        lim = self.limits
        for period in ("daily", "monthly"):  # the provider already told us the quota is used up
            until = self.store.stop_until(self.key, period)
            if until is not None and until > now:
                raise QuotaExhausted(
                    self.model_name, period, datetime.fromtimestamp(until, self._tz)
                )
        used = self.store.day_usage(self.key, self.quota_day(now))
        if (lim.rpd is not None and used.requests >= lim.rpd) or (
            lim.tpd is not None and used.tokens + est_tokens > lim.tpd
        ):
            raise QuotaExhausted(self.model_name, "daily", self.next_daily_reset(now))
        if (
            lim.tpmo is not None
            and self.store.month_tokens(self.key, self._month(now)) + est_tokens > lim.tpmo
        ):
            raise QuotaExhausted(self.model_name, "monthly", self.next_monthly_reset(now))

    def _wait_needed(self, now: float, rows: list[tuple[float, int]], est_tokens: int) -> float:
        """Seconds until one more request of ``est_tokens`` fits the rps / rpm / tpm limits."""
        lim = self.limits
        wait = 0.0
        if lim.rps is not None and rows:
            wait = max(wait, rows[-1][0] + 1.0 / lim.rps - now)
        if lim.rpm is not None and len(rows) >= lim.rpm:
            wait = max(wait, rows[len(rows) - lim.rpm][0] + WINDOW_S - now)
        if lim.tpm is not None and rows:
            excess = sum(t for _, t in rows) + est_tokens - lim.tpm
            for ts, tokens in rows:  # oldest first: wait until enough of the window expires
                if excess <= 0:
                    break
                excess -= tokens
                wait = max(wait, ts + WINDOW_S - now)
        return wait

    # -- public ---------------------------------------------------------------------------
    def acquire(self, est_tokens: int = 0) -> tuple[int, float]:
        """Block until a request may be sent; returns ``(request_id, seconds_waited)``.

        Raises :class:`QuotaExhausted` when the daily / monthly quota is used up. The request
        is counted against the day at this point (a failed call still used a request).
        """
        waited = 0.0
        con = self.store._con
        while True:
            with self.store._lock:
                con.execute("BEGIN IMMEDIATE")
                try:
                    now = self.clock()
                    self._check_quota(now, est_tokens)
                    con.execute(
                        "DELETE FROM recent_requests WHERE model = ? AND ts <= ?",
                        (self.key, now - WINDOW_S),
                    )
                    rows = con.execute(
                        "SELECT ts, tokens FROM recent_requests WHERE model = ? ORDER BY ts, id",
                        (self.key,),
                    ).fetchall()
                    wait = self._wait_needed(now, rows, est_tokens)
                    if wait <= 0:
                        cur = con.execute(
                            "INSERT INTO recent_requests (model, ts, tokens) VALUES (?, ?, ?)",
                            (self.key, now, est_tokens),
                        )
                        con.execute(
                            "INSERT INTO usage_daily (model, day, requests) VALUES (?, ?, 1) "
                            "ON CONFLICT (model, day) DO UPDATE SET requests = requests + 1",
                            (self.key, self.quota_day(now)),
                        )
                        con.execute("COMMIT")
                        return int(cur.lastrowid or 0), waited
                    con.execute("COMMIT")
                except BaseException:
                    con.execute("ROLLBACK")
                    raise
            self.sleep(wait)
            waited += wait

    def settle(self, request_id: int, input_tokens: int, output_tokens: int) -> None:
        """Record the real token usage of a finished request."""
        self.store.settle_request(
            request_id, self.key, self.quota_day(), input_tokens, output_tokens
        )

    def classify_429(self, body: str) -> str:
        """``"daily"``, ``"monthly"`` or ``"minute"`` from the provider's 429 body."""
        for pat in self.limits.daily_quota_patterns:
            if re.search(pat, body, re.I):
                return "daily"
        for pat in self.limits.monthly_quota_patterns:
            if re.search(pat, body, re.I):
                return "monthly"
        return "minute"

    def retry_after_from_body(self, body: str) -> float | None:
        pat = self.limits.retry_after_body_pattern
        if pat:
            m = re.search(pat, body)
            if m:
                try:
                    return float(m.group(1))
                except ValueError:
                    return None
        return None

    def mark_exhausted(self, period: str) -> QuotaExhausted:
        """Remember that the provider reported the quota as used up; returns the exception to raise."""
        reset = self.next_monthly_reset() if period == "monthly" else self.next_daily_reset()
        self.store.set_stop(self.key, period, reset.timestamp())
        return QuotaExhausted(self.model_name, period, reset)

    def snapshot(self) -> dict[str, object]:
        """Today's usage and what is left (for ``docrag status``)."""
        now = self.clock()
        lim = self.limits
        used = self.store.day_usage(self.key, self.quota_day(now))
        stop = self.store.stop_until(self.key, "daily")
        stopped = stop is not None and stop > now
        return {
            "model": self.model_name,
            "quota_day": used.day,
            "requests": used.requests,
            "input_tokens": used.input_tokens,
            "output_tokens": used.output_tokens,
            "rpd": lim.rpd,
            "requests_left": None
            if lim.rpd is None
            else (0 if stopped else max(0, lim.rpd - used.requests)),
            "tpd": lim.tpd,
            "tokens_left_today": None
            if lim.tpd is None
            else (0 if stopped else max(0, lim.tpd - used.tokens)),
            "tpmo": lim.tpmo,
            "tokens_left_month": None
            if lim.tpmo is None
            else max(0, lim.tpmo - self.store.month_tokens(self.key, self._month(now))),
            "provider_reported_exhausted": stopped,
            "resets_at": self.next_daily_reset(now),
        }


# -- process-wide singletons --------------------------------------------------------------

_store: UsageStore | None = None
_store_lock = threading.Lock()


def get_usage_store() -> UsageStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = UsageStore()
        return _store


def reset_usage_store() -> None:
    """Testing hook: drop the cached store so settings changes take effect."""
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
        _store = None


def limiter_for(cfg: LLMModelConfig, store: UsageStore | None = None) -> RateLimiter:
    return RateLimiter(cfg.usage_key, cfg.model, cfg.limits, store or get_usage_store())

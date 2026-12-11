"""Free-tier rate limits: config, the cross-process limiter, 429 handling, clean quota stops."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from docrag.config import DEFAULT_BASE_CONFIG, PAID_BASE_CONFIG, RateLimitConfig, load_config
from docrag.generate.llm import LLMClient, LLMError, Message, get_llm
from docrag.utils.cache import ContentCache
from docrag.utils.usage import (
    QuotaExhausted,
    QuotaStop,
    RateLimiter,
    RateLimitStop,
    UsageStore,
    get_usage_store,
)
from tests.fakes import (
    GEMINI_DAILY_429,
    GEMINI_MINUTE_429,
    FakeOpenAI,
    FakeTime,
    rate_limit_error,
)

# 2026-11-11 10:00 UTC = 02:00 in Los Angeles (PST) = 15:30 in India (IST)
T0 = datetime(2026, 11, 11, 10, 0, tzinfo=UTC).timestamp()
GOOGLE_ROLES = ("chart_vlm", "question_generator", "judge")


class Verdict(BaseModel):
    correct: bool
    rationale: str = ""


def _limiter(tmp_path: Path, ft: FakeTime, **limits: Any) -> RateLimiter:
    store = UsageStore(tmp_path / "usage.sqlite3")
    return RateLimiter(
        "google/test", "gemini-test", RateLimitConfig(**limits), store, clock=ft.now, sleep=ft.sleep
    )


# ---------------------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------------------


def test_free_stack_has_limits_for_every_role_and_the_paid_stack_has_none() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    for role in cfg.models.llm_keys():
        assert cfg.models.llm(role).limits.has_limits, role
    g = cfg.models.llm("judge").limits
    assert (g.daily_reset_time, g.daily_reset_tz) == ("00:00", "America/Los_Angeles")
    assert g.rpm is not None and g.paid and g.billing_stop_status_codes == [402]
    assert g.rpd is not None and g.tpm is not None
    m = cfg.models.llm("answerer").limits
    # from Mistral's rate-limit headers: per-minute requests and tokens, nothing per second
    assert m.rps is None and m.rpm is not None and m.rpd is None and m.tpm is not None
    assert m.confirmed and g.confirmed
    assert m.billing_stop_status_codes == [402]
    paid = load_config(PAID_BASE_CONFIG)
    assert not any(paid.models.llm(r).limits.has_limits for r in paid.models.llm_keys())


def test_limits_are_not_part_of_the_run_hash_and_must_agree_per_model() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    changed = load_config(
        DEFAULT_BASE_CONFIG, inline={f"models.{r}.limits.rpd": 20 for r in GOOGLE_ROLES}
    )
    assert changed.models.llm("judge").limits.rpd == 20
    assert changed.run_hash() == base.run_hash()
    assert changed.parse_signature() == base.parse_signature()
    with pytest.raises(ValueError, match="one model has one set of limits"):
        load_config(DEFAULT_BASE_CONFIG, inline={"models.judge.limits.rpd": 20})


def test_limit_config_is_validated() -> None:
    with pytest.raises(ValueError, match="unknown time zone"):
        RateLimitConfig(daily_reset_tz="Mars/Olympus")
    with pytest.raises(ValueError):
        RateLimitConfig(daily_reset_time="25:00")
    with pytest.raises(ValueError, match="one capture group"):
        RateLimitConfig(retry_after_body_pattern="retry in [0-9]+s")
    with pytest.raises(ValueError):
        RateLimitConfig(requests_per_day=5)  # type: ignore[call-arg]  # unknown key


# ---------------------------------------------------------------------------------------
# Limiter
# ---------------------------------------------------------------------------------------


def test_rpm_waits_for_the_window(tmp_path: Path) -> None:
    ft = FakeTime(T0)
    lim = _limiter(tmp_path, ft, rpm=2)
    assert lim.acquire()[1] == 0 and lim.acquire()[1] == 0
    _, waited = lim.acquire()
    assert waited == pytest.approx(60.0) and ft.sleeps == [pytest.approx(60.0)]
    assert lim.store.day_usage("google/test", "2026-11-11").requests == 3


def test_rps_spaces_requests(tmp_path: Path) -> None:
    ft = FakeTime(T0)
    lim = _limiter(tmp_path, ft, rps=2)
    assert lim.acquire()[1] == 0
    assert lim.acquire()[1] == pytest.approx(0.5)
    ft.advance(10)
    assert lim.acquire()[1] == 0


def test_tpm_uses_estimates_then_real_usage(tmp_path: Path) -> None:
    ft = FakeTime(T0)
    lim = _limiter(tmp_path, ft, tpm=1000)
    rid, _ = lim.acquire(600)
    lim.settle(rid, 300, 100)  # the call really used 400 tokens
    assert lim.acquire(500)[1] == 0  # 400 + 500 fits
    ft.advance(10)
    _, waited = lim.acquire(500)  # 400 + 500 + 500 does not: wait for the first to expire
    assert waited == pytest.approx(50.0)
    used = lim.store.day_usage("google/test", "2026-11-11")
    assert (used.requests, used.input_tokens, used.output_tokens) == (3, 300, 100)


def test_daily_quota_stops_with_the_reset_time_in_ist(tmp_path: Path) -> None:
    ft = FakeTime(T0)
    lim = _limiter(tmp_path, ft, rpd=2, daily_reset_tz="America/Los_Angeles")
    lim.acquire()
    lim.acquire()
    with pytest.raises(QuotaExhausted) as exc:
        lim.acquire()
    assert str(exc.value) == (
        "gemini-test daily quota used; resets at 2026-11-12 13:30 IST; "
        "rerun the same command to continue"
    )
    assert isinstance(exc.value, QuotaStop) and exc.value.period == "daily"
    assert ft.sleeps == []  # it stops, it does not wait
    # midnight Pacific has passed: a fresh quota day
    ft.t = datetime(2026, 11, 12, 8, 1, tzinfo=UTC).timestamp()
    assert lim.quota_day() == "2026-11-12"
    lim.acquire()
    assert lim.store.day_usage("google/test", "2026-11-12").requests == 1
    assert lim.store.day_usage("google/test", "2026-11-11").requests == 2


def test_custom_reset_time_defines_the_quota_day(tmp_path: Path) -> None:
    ft = FakeTime(T0)  # 10:00 UTC
    lim = _limiter(tmp_path, ft, rpd=1, daily_reset_time="12:30", daily_reset_tz="UTC")
    assert lim.quota_day() == "2026-11-10"  # before today's 12:30 reset
    assert lim.next_daily_reset() == datetime(2026, 11, 11, 12, 30, tzinfo=UTC)
    lim.acquire()
    with pytest.raises(QuotaExhausted, match="resets at 2026-11-11 18:00 IST"):
        lim.acquire()


def test_token_quotas_per_day_and_per_month(tmp_path: Path) -> None:
    ft = FakeTime(T0)
    lim = _limiter(tmp_path, ft, tpmo=1000)
    rid, _ = lim.acquire(100)
    lim.settle(rid, 600, 300)
    with pytest.raises(QuotaExhausted) as exc:
        lim.acquire(200)  # 900 used + 200 > 1000
    assert exc.value.period == "monthly"
    assert "monthly quota used; resets at 2026-12-01 05:30 IST" in str(exc.value)
    daily = RateLimiter(
        "google/other", "m2", RateLimitConfig(tpd=500), lim.store, clock=ft.now, sleep=ft.sleep
    )
    rid, _ = daily.acquire(100)
    daily.settle(rid, 400, 50)
    with pytest.raises(QuotaExhausted, match="m2 daily quota used"):
        daily.acquire(100)


def test_limits_hold_across_store_instances_and_processes(tmp_path: Path) -> None:
    path = tmp_path / "usage.sqlite3"
    limits = RateLimitConfig(rpd=3)
    a = RateLimiter("google/x", "gemini-x", limits, UsageStore(path), clock=time.time)
    b = RateLimiter("google/x", "gemini-x", limits, UsageStore(path), clock=time.time)
    a.acquire()
    b.acquire()
    child = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from docrag.config import RateLimitConfig\n"
        "from docrag.utils.usage import RateLimiter, UsageStore\n"
        "lim = RateLimiter('google/x', 'gemini-x', RateLimitConfig(rpd=3),"
        " UsageStore(Path(sys.argv[1])), clock=time.time)\n"
        "lim.acquire()\n"
        "try:\n"
        "    lim.acquire()\n"
        "except Exception as e:\n"
        "    print(type(e).__name__)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", child, str(path)], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "QuotaExhausted"  # third request fit, the fourth did not
    with pytest.raises(QuotaExhausted):
        a.acquire()
    assert a.store.day_usage("google/x", a.quota_day()).requests == 3


def test_429_bodies_are_classified_by_configured_patterns() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    gemini = RateLimiter("g", "g", cfg.models.llm("judge").limits, get_usage_store())
    assert gemini.classify_429(json.dumps(GEMINI_DAILY_429)) == "daily"
    assert gemini.classify_429(json.dumps(GEMINI_MINUTE_429)) == "minute"
    assert gemini.retry_after_from_body(json.dumps(GEMINI_MINUTE_429)) == 7.0
    assert gemini.retry_after_from_body("Please retry in 34.5s.") == 34.5
    mistral = RateLimiter("m", "m", cfg.models.llm("answerer").limits, get_usage_store())
    assert mistral.classify_429('{"message": "Requests rate limit exceeded"}') == "minute"
    assert mistral.classify_429('{"message": "Monthly token limit exceeded"}') == "monthly"
    assert mistral.retry_after_from_body('{"message": "Requests rate limit exceeded"}') is None


# ---------------------------------------------------------------------------------------
# LLM client: 429 handling through a fake SDK client
# ---------------------------------------------------------------------------------------


def _judge_client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake: FakeOpenAI,
    role: str = "judge",
    **limit_overrides: Any,
) -> LLMClient:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm(role)
    if limit_overrides:
        cfg = cfg.model_copy(update={"limits": cfg.limits.model_copy(update=limit_overrides)})
    store = UsageStore(tmp_path / "usage.sqlite3")
    client = LLMClient(
        cfg,
        cache=ContentCache(directory=tmp_path / "llm-cache"),
        limiter=RateLimiter(cfg.usage_key, cfg.model, cfg.limits, store),
    )
    monkeypatch.setattr(client, "_get_openai_client", lambda: fake)
    return client


def _failing(errors: list[Exception | None]) -> Any:
    """``before`` hook: raises the next scheduled error (``None`` = let the request through)."""
    schedule = list(errors)

    def before(kwargs: dict[str, Any]) -> None:
        err = schedule.pop(0) if schedule else None
        if err is not None:
            raise err

    return before


def test_per_minute_429_honours_retry_after_header(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    fake = FakeOpenAI(
        before=_failing([rate_limit_error(GEMINI_MINUTE_429, {"retry-after": "3"}), None])
    )
    client = _judge_client(monkeypatch, tmp_path, fake)
    resp = client.complete([Message.user("grade")], schema=Verdict)
    assert isinstance(resp.parsed, Verdict)
    assert len(fake.requests) == 2 and fake_time.sleeps == [3.0]  # header wins over the body's 7 s
    assert resp.usage.wait_ms == pytest.approx(3000.0)
    used = client.limiter.store.day_usage(client.cfg.usage_key, client.limiter.quota_day())
    assert (used.requests, used.input_tokens, used.output_tokens) == (2, 100, 20)


def test_per_minute_429_uses_body_hint_then_exponential_backoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    plain = {"message": "Requests rate limit exceeded"}
    fake = FakeOpenAI(
        before=_failing(
            [rate_limit_error(GEMINI_MINUTE_429), rate_limit_error(plain), rate_limit_error(plain)]
        )
    )
    client = _judge_client(monkeypatch, tmp_path, fake)
    client.complete([Message.user("grade")], schema=Verdict)
    # 7 s from the body's retryDelay, then backoff_initial_s * 2**(attempt-1) for attempts 2 and 3
    assert fake_time.sleeps == [7.0, 4.0, 8.0]
    assert len(fake.requests) == 4


def test_daily_quota_429_stops_immediately_and_is_remembered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    fake_time.t = T0
    fake = FakeOpenAI(before=_failing([None, rate_limit_error(GEMINI_DAILY_429)]))
    client = _judge_client(monkeypatch, tmp_path, fake)
    client.complete([Message.user("first")], schema=Verdict)
    with pytest.raises(QuotaExhausted) as exc:
        client.complete([Message.user("second")], schema=Verdict)
    assert str(exc.value) == (
        f"{client.cfg.model} daily quota used; resets at 2026-11-12 13:30 IST; "
        "rerun the same command to continue"
    )
    assert len(fake.requests) == 2 and fake_time.sleeps == []  # no retry, no waiting
    # further calls stop locally, without contacting the provider - also from another process
    with pytest.raises(QuotaExhausted):
        client.complete([Message.user("third")], schema=Verdict)
    other = RateLimiter(
        client.cfg.usage_key,
        client.cfg.model,
        client.cfg.limits,
        UsageStore(tmp_path / "usage.sqlite3"),
    )
    with pytest.raises(QuotaExhausted):
        other.acquire()
    assert len(fake.requests) == 2
    # finished work is served from the cache while the quota is exhausted
    assert client.complete([Message.user("first")], schema=Verdict).cached
    # after the reset the same command simply continues
    fake_time.t = datetime(2026, 11, 12, 8, 5, tzinfo=UTC).timestamp()
    assert not client.complete([Message.user("second")], schema=Verdict).cached
    assert len(fake.requests) == 3


def test_repeated_429_stops_after_max_retries_and_never_spins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    plain = {"message": "Requests rate limit exceeded"}
    fake = FakeOpenAI(before=_failing([rate_limit_error(plain) for _ in range(50)]))
    client = _judge_client(monkeypatch, tmp_path, fake, max_retries=3)
    with pytest.raises(RateLimitStop, match="still rate-limited after 3 retries") as exc:
        client.complete([Message.user("grade")], schema=Verdict)
    assert isinstance(exc.value, QuotaStop)
    assert "rerun the same command to continue" in str(exc.value)
    assert len(fake.requests) == 4 and fake_time.sleeps == [2.0, 4.0, 8.0]


def test_very_long_retry_after_is_a_stop_not_a_sleep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    fake = FakeOpenAI(
        before=_failing([rate_limit_error({"message": "slow down"}, {"retry-after": "900"})])
    )
    client = _judge_client(monkeypatch, tmp_path, fake)
    with pytest.raises(RateLimitStop, match="asked to wait 900 s"):
        client.complete([Message.user("grade")], schema=Verdict)
    assert len(fake.requests) == 1 and fake_time.sleeps == []


def test_transient_server_errors_are_retried_with_backoff(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    import httpx
    import openai

    def boom() -> Exception:
        request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
        return openai.InternalServerError(
            "upstream error", response=httpx.Response(503, request=request), body=None
        )

    fake = FakeOpenAI(before=_failing([boom(), None]))
    client = _judge_client(monkeypatch, tmp_path, fake)
    assert client.complete([Message.user("grade")], schema=Verdict).parsed is not None
    assert fake_time.sleeps == [2.0] and len(fake.requests) == 2
    always = FakeOpenAI(before=_failing([boom() for _ in range(20)]))
    client = _judge_client(monkeypatch, tmp_path, always, max_retries=2)
    with pytest.raises(LLMError, match="gave up after 2 retries"):
        client.complete([Message.user("other")], schema=Verdict)
    assert len(always.requests) == 3


def test_local_daily_counter_stops_before_the_provider_is_called(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    fake = FakeOpenAI()
    client = _judge_client(monkeypatch, tmp_path, fake, rpd=2, rpm=None)
    client.complete([Message.user("one")], schema=Verdict)
    client.complete([Message.user("two")], schema=Verdict)
    with pytest.raises(QuotaExhausted, match="daily quota used"):
        client.complete([Message.user("three")], schema=Verdict)
    assert len(fake.requests) == 2


def test_no_fallback_to_another_model_when_one_runs_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    gemini = FakeOpenAI(before=_failing([rate_limit_error(GEMINI_DAILY_429)]))
    mistral = FakeOpenAI()
    judge = _judge_client(monkeypatch, tmp_path, gemini, role="judge")
    answerer = _judge_client(monkeypatch, tmp_path, mistral, role="answerer")
    with pytest.raises(QuotaExhausted, match=judge.cfg.model):
        judge.complete([Message.user("grade")], schema=Verdict)
    assert len(gemini.requests) == 1
    assert mistral.requests == []  # nothing was rerouted to the other provider
    assert all(r["model"] == judge.cfg.model for r in gemini.requests)
    del answerer


def test_pacing_waits_are_reported_separately_from_latency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: FakeTime
) -> None:
    fake = FakeOpenAI()
    client = _judge_client(monkeypatch, tmp_path, fake, rpm=1)
    first = client.complete([Message.user("one")], schema=Verdict)
    second = client.complete([Message.user("two")], schema=Verdict)
    assert first.usage.wait_ms == 0 and second.usage.wait_ms == pytest.approx(60_000.0)
    assert second.usage.latency_ms < 5_000  # the provider call itself, not the wait
    replay = client.complete([Message.user("two")], schema=Verdict)
    assert replay.cached and replay.usage.wait_ms == 0
    assert replay.usage.replayed_latency_ms == replay.usage.latency_ms == second.usage.latency_ms
    assert (replay.usage.input_tokens, replay.usage.output_tokens) == (100, 20)


def test_unusable_reply_is_an_error_and_is_not_cached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    replies = iter(['{"correct": tru', '{"correct": true, "rationale": "ok"}'])
    fake = FakeOpenAI(reply=lambda kw: next(replies))
    client = _judge_client(monkeypatch, tmp_path, fake)
    with pytest.raises(LLMError, match=r"unusable .judge. reply .* not cached"):
        client.complete([Message.user("grade")], schema=Verdict, namespace="judge")
    resp = client.complete([Message.user("grade")], schema=Verdict, namespace="judge")
    assert resp.parsed.correct and not resp.cached and len(fake.requests) == 2


def test_stub_calls_are_never_limited_or_recorded() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("judge")
    for i in range(40):  # more than rpm=15; no waiting, nothing in the ledger
        get_llm(cfg, stub=True).complete([Message.user(f"q{i}")], schema=Verdict)
    assert get_usage_store().all_usage() == []


def test_ledger_commits_are_not_fsynced_and_a_damaged_ledger_is_replaced(tmp_path: Path) -> None:
    """A synced SQLite commit costs ~170 ms on a hard disk (1.3 s per API call was measured);
    the ledger trades that for an integrity check at start-up."""
    path = tmp_path / "usage" / "usage.sqlite3"
    store = UsageStore(path)
    assert store._con.execute("PRAGMA synchronous").fetchone()[0] == 0
    lim = RateLimiter("google/x", "gemini-x", RateLimitConfig(rpd=5), store)
    rid, _ = lim.acquire(50)
    lim.settle(rid, 30, 10)
    assert store.day_usage("google/x", lim.quota_day()).tokens == 40
    store.close()

    path.write_bytes(b"this is not a sqlite database" * 200)
    fresh = UsageStore(path)  # does not raise
    assert fresh.all_usage() == []
    RateLimiter("google/x", "gemini-x", RateLimitConfig(rpd=5), fresh).acquire()
    fresh.close()
    kept = list(path.parent.glob("usage.sqlite3.corrupt-*"))
    assert len(kept) == 1 and kept[0].read_bytes().startswith(b"this is not a sqlite")

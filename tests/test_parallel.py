"""Parallel API calls (eval.workers > 1): acceptance tests with fake providers, no real calls.

* a parallel run gives byte-identical results to a sequential one (timings aside);
* the spend ceilings are never exceeded under concurrent load, retries and failures included,
  and nothing is charged twice;
* a storm of per-minute 429s halves the concurrency, honours Retry-After, and recovers;
* a 402 (credit gone) stops cleanly: nothing more of that provider account is sent;
* an interrupted parallel run resumes without repeating a finished call;
* the throughput gain on a fake provider with real latency.
"""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from docrag.config import DEFAULT_BASE_CONFIG, LLMModelConfig, get_settings, load_config
from docrag.eval.judge import Judge
from docrag.eval.runner import run_eval
from docrag.generate.llm import LLMClient, Message
from docrag.ingest.pipeline import ingest_corpus
from docrag.retrieve.query_transform import QueryTransformer
from docrag.schemas import GoldRecord
from docrag.utils.cache import reset_cache_singleton
from docrag.utils.cost import (
    SpendCeilingExceeded,
    SpendTracker,
    get_tracker,
    reset_tracker_singleton,
)
from docrag.utils.parallel import ProviderStopped, parallel_map
from docrag.utils.usage import BillingStop, QuotaStop, reset_usage_store
from tests.fakes import GEMINI_MINUTE_429, completion, default_reply, rate_limit_error
from tests.test_integration import GOLD, _cfg, corpus  # noqa: F401  (fixture re-export)

# ---------------------------------------------------------------------------------------
# A thread-safe fake chat endpoint
# ---------------------------------------------------------------------------------------


def _fingerprint(kwargs: dict[str, Any]) -> str:
    return json.dumps(
        {"model": kwargs["model"], "messages": kwargs["messages"]}, sort_keys=True, default=str
    )


class Provider:
    """``openai.OpenAI`` look-alike for many threads: real latency, scripted failures, and
    usage per request. ``fail(n, kwargs)`` may raise for the n-th request (0-based)."""

    def __init__(
        self,
        latency: float | Callable[[int], float] = 0.0,
        fail: Callable[[int, dict[str, Any]], None] | None = None,
        usage: Callable[[int, dict[str, Any]], tuple[int, int]] | None = None,
        during: Callable[[], None] | None = None,
    ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.served: list[str] = []  # fingerprints of requests that got a reply
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self._latency = latency
        self._fail = fail
        self._usage = usage
        self._during = during
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        with self.lock:
            n = len(self.requests)
            self.requests.append(kwargs)
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        try:
            delay = self._latency(n) if callable(self._latency) else self._latency
            if delay:
                time.sleep(delay)
            if self._during is not None:
                self._during()
            if self._fail is not None:
                self._fail(n, kwargs)
            pt, ct = self._usage(n, kwargs) if self._usage else (100, 20)
            reply = completion(default_reply(kwargs), pt, ct)
            with self.lock:
                self.served.append(_fingerprint(kwargs))
            return reply
        finally:
            with self.lock:
                self.in_flight -= 1


def _status_error(status: int, message: str) -> Exception:
    import httpx
    import openai

    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    response = httpx.Response(status, json={"message": message}, request=request)
    return openai.APIStatusError(message, response=response, body={"message": message})


def _model(key: str = "judge", **limits: Any) -> LLMModelConfig:
    """A configured model, with its limits overridden (no reasoning reserve, so the
    worst case of a small request is small and many fit under a test ceiling)."""
    m = load_config(DEFAULT_BASE_CONFIG).models.llm(key)
    return m.model_copy(
        update={
            "limits": m.limits.model_copy(update=limits),
            "reasoning_reserve_tokens": 0,
            "max_tokens": 64,
        }
    )


def _client(
    monkeypatch: pytest.MonkeyPatch,
    provider: Provider,
    model: LLMModelConfig,
    tracker: SpendTracker | None = None,
) -> LLMClient:
    client = LLMClient(model, tracker=tracker)
    monkeypatch.setattr(client, "_get_openai_client", lambda: provider)
    return client


# ---------------------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------------------


def test_parallel_map_keeps_input_order_and_stops_at_the_first_failure() -> None:
    def slow_square(x: int) -> int:
        time.sleep(random.random() / 200)
        return x * x

    assert parallel_map(slow_square, list(range(50)), 8) == [x * x for x in range(50)]
    assert parallel_map(slow_square, list(range(5)), 1) == [0, 1, 4, 9, 16]

    started: list[int] = []

    def boom(x: int) -> int:
        started.append(x)
        time.sleep(0.01)
        if x == 3:
            raise RuntimeError("item 3 failed")
        return x

    with pytest.raises(RuntimeError, match="item 3 failed"):
        parallel_map(boom, list(range(200)), 4)
    assert len(started) < 200  # items not started when it failed were skipped


def test_models_of_one_provider_must_agree_on_max_concurrency() -> None:
    with pytest.raises(ValueError, match="concurrency group 'mistral'"):
        load_config(DEFAULT_BASE_CONFIG, inline={"models.answerer.limits.max_concurrency": 4})


def test_workers_do_not_change_the_run_hash() -> None:
    a = load_config(DEFAULT_BASE_CONFIG)
    b = load_config(DEFAULT_BASE_CONFIG, inline={"eval.workers": 8})
    assert b.eval.workers == 8 and a.run_hash() == b.run_hash()


def test_identical_requests_in_flight_are_sent_and_charged_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = Provider(latency=0.05)
    client = _client(monkeypatch, provider, _model(max_concurrency=8))
    with ThreadPoolExecutor(8) as ex:
        replies = list(ex.map(lambda _: client.complete([Message.user("same")]), range(8)))
    assert len(provider.requests) == 1
    tracker = get_tracker()
    assert tracker.total_calls == 1 and tracker.reserved_usd == 0
    assert len({r.text for r in replies}) == 1
    leader = [r for r in replies if not r.cached]
    assert len(leader) == 1
    # the others are exactly what a sequential run's cache hits would be
    for r in replies:
        assert r.usage.cost_usd == leader[0].usage.cost_usd
    assert client.cache.stats.hits == 7 and client.cache.stats.misses == 1


# ---------------------------------------------------------------------------------------
# Spend ceilings under concurrent load
# ---------------------------------------------------------------------------------------


def test_spend_ceilings_are_never_exceeded_under_concurrent_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    rng = random.Random(7)
    rng_lock = threading.Lock()
    tracker = SpendTracker(
        ledger_dir=tmp_path / "spend", ceiling_usd=0.02, family_ceilings_usd={"google": 0.012}
    )
    watched: list[float] = []

    def during() -> None:
        # Sampled while requests are in flight: spend never crosses a ceiling.
        watched.append(tracker.total_usd)
        assert tracker.total_usd <= 0.012

    def fail(n: int, kwargs: dict[str, Any]) -> None:
        with rng_lock:
            roll = rng.random()
        if roll < 0.15:
            raise rate_limit_error(GEMINI_MINUTE_429, {"retry-after": "1"})
        if roll < 0.25:
            raise _status_error(503, "overloaded")

    def usage(n: int, kwargs: dict[str, Any]) -> tuple[int, int]:
        # Real usage, at most the worst case reserved for it.
        text = json.dumps(kwargs["messages"])
        with rng_lock:
            return rng.randint(10, len(text)), rng.randint(1, 64)

    provider = Provider(latency=lambda n: 0.002, fail=fail, usage=usage, during=during)
    model = _model(max_concurrency=16, max_retries=50, rpm=None, tpm=None, rpd=None)
    client = _client(monkeypatch, provider, model, tracker=tracker)

    outcomes: list[str] = []
    costs: list[float] = []
    lock = threading.Lock()

    def one(i: int) -> None:
        try:
            r = client.complete([Message.user(f"request {i} " + "x" * (i % 50))])
        except SpendCeilingExceeded:
            with lock:
                outcomes.append("refused")
            return
        with lock:
            outcomes.append("served")
            costs.append(r.usage.cost_usd)

    with ThreadPoolExecutor(24) as ex:
        list(ex.map(one, range(400)))

    assert "refused" in outcomes  # the family ceiling was reached
    assert tracker.family_usd("google") <= 0.012 and tracker.total_usd <= 0.02
    # every served request was charged exactly once; 429s and 503s were never charged
    assert tracker.total_calls == outcomes.count("served") == len(provider.served)
    assert tracker.total_usd == pytest.approx(sum(costs), abs=1e-6 * len(costs))
    assert tracker.reserved_usd == 0
    assert len(provider.requests) > len(provider.served)  # retries happened
    assert watched and max(watched) <= 0.012


# ---------------------------------------------------------------------------------------
# 429 storms, 402 stops
# ---------------------------------------------------------------------------------------


def test_a_429_storm_backs_off_honours_retry_after_and_recovers(
    monkeypatch: pytest.MonkeyPatch, fake_time: Any
) -> None:
    storm = 10

    def fail(n: int, kwargs: dict[str, Any]) -> None:
        if n < storm:
            raise rate_limit_error(GEMINI_MINUTE_429, {"retry-after": "2"})

    provider = Provider(latency=0.005, fail=fail)
    client = _client(
        monkeypatch, provider, _model(max_concurrency=8, max_retries=20, rpm=None, tpm=None)
    )
    replies = parallel_map(
        lambda i: client.complete([Message.user(f"question {i}")]), list(range(60)), 8
    )
    assert len(replies) == 60 and not any(r.cached for r in replies)
    assert len(provider.requests) == 60 + storm  # each 429 retried once, nothing more
    gate = client.gate
    assert gate.stats.rate_limited == storm
    assert gate.stats.lowest_limit == 1.0  # 8 -> 4 -> 2 -> 1
    assert gate.limit == 8.0  # recovered after enough successes
    assert 2.0 in fake_time.sleeps  # the Retry-After was honoured
    assert get_tracker().total_calls == 60


def test_a_402_stops_cleanly_and_nothing_more_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    first_refused = 5

    def fail(n: int, kwargs: dict[str, Any]) -> None:
        if n >= first_refused:
            raise _status_error(402, "Out of credits")

    provider = Provider(latency=0.01, fail=fail)
    client = _client(monkeypatch, provider, _model(max_concurrency=4, rpm=None, tpm=None))
    with pytest.raises((BillingStop, ProviderStopped)) as exc:
        parallel_map(lambda i: client.complete([Message.user(f"q {i}")]), list(range(100)), 8)
    assert isinstance(exc.value, QuotaStop)  # the CLI's clean stop (exit code 3)
    # only requests already in flight when the first 402 came back were sent after it
    assert len(provider.requests) <= first_refused + 4
    refused = provider.requests[first_refused:]
    assert len({_fingerprint(r) for r in refused}) == len(refused)  # a 402 is never retried
    tracker = get_tracker()
    assert tracker.total_calls == len(provider.served) == first_refused
    assert tracker.reserved_usd == 0
    # a later request of the same account is refused without being sent
    n = len(provider.requests)
    with pytest.raises(ProviderStopped):
        client.complete([Message.user("after the stop")])
    assert len(provider.requests) == n
    # another provider account is not affected
    other = Provider()
    mistral = _client(monkeypatch, other, _model("answerer", rps=None, tpm=None))
    assert mistral.complete([Message.user("still fine")]).text
    assert len(other.requests) == 1


# ---------------------------------------------------------------------------------------
# Whole runs: parallel == sequential, resume, throughput
# ---------------------------------------------------------------------------------------

LATENCY_KEYS = ("latency_p50_ms", "latency_p95_ms")


def _goldset() -> list[GoldRecord]:
    """The integration goldset three times over: new wording per copy (distinct requests),
    plus exact repeats of a question under another id (identical requests in flight)."""
    out: list[GoldRecord] = []
    for copy in range(3):
        for g in GOLD:
            q = g.question if copy == 0 else f"{g.question} (asked again, take {copy})"
            out.append(g.model_copy(update={"qid": f"{g.qid}_{copy}", "question": q}))
    out += [g.model_copy(update={"qid": f"{g.qid}_dup"}) for g in GOLD[:4]]
    return out


@pytest.fixture
def api_backed(monkeypatch: pytest.MonkeyPatch) -> Callable[[Provider], None]:
    """Answers, judge and query transforms go through the configured API models (Mistral,
    Gemini) and their gates, limiters and spend reservations, served by a fake provider;
    embeddings and reranking stay on the offline stubs."""
    import docrag.eval.judge as judge_mod
    import docrag.eval.runner as runner
    import docrag.generate.answerer as answerer_mod
    import docrag.generate.llm as llm
    import docrag.retrieve.query_transform as qt_mod
    import docrag.retrieve.router as router

    real_get_llm = llm.get_llm

    def get_llm(cfg: LLMModelConfig, prompt_version: str = "v1", stub: bool = False) -> Any:
        return real_get_llm(cfg, prompt_version, stub=False)

    for mod in (judge_mod, answerer_mod, qt_mod):
        monkeypatch.setattr(mod, "get_llm", get_llm)

    def judge(cfg: Any, stub: bool = False) -> Judge:
        j = Judge(cfg, stub=True)
        j.stub = False
        return j

    def transformer(cfg: Any, stub: bool = False) -> QueryTransformer:
        t = QueryTransformer(cfg, stub=True)
        t.stub = False
        return t

    monkeypatch.setattr(runner, "Judge", judge)
    monkeypatch.setattr(router, "QueryTransformer", transformer)

    def use(provider: Provider) -> None:
        monkeypatch.setattr(LLMClient, "_get_openai_client", lambda self: provider)

    return use


def _fresh_state(monkeypatch: pytest.MonkeyPatch, cache_dir: Path) -> None:
    """A new cache, ledgers and gates: as if on another machine (nothing to replay)."""
    from docrag.generate.llm import reset_llm_clients

    monkeypatch.setenv("DOCRAG_CACHE_DIR", str(cache_dir))
    get_settings.cache_clear()
    reset_cache_singleton()
    reset_tracker_singleton()
    reset_usage_store()
    reset_llm_clients()


def _run(
    manifest: Path, gold_path: Path, workers: int, db: Path, timing: list[float] | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = _cfg(
        manifest,
        gold_path,
        **{
            "retrieval.query_transform": "rewrite",
            **{f"models.{k}.limits.max_concurrency": 6 for k in _llm_keys()},
        },
    )
    ingest_corpus(cfg, stub=True)
    t0 = time.perf_counter()
    summary = run_eval(cfg, stub=True, goldset=_goldset(), workers=workers, db_path=db)
    if timing is not None:
        timing.append(time.perf_counter() - t0)
    run_json = get_settings().results_dir / "runs" / f"{summary.run_hash}_{summary.run_name}.json"
    data = json.loads(run_json.read_text(encoding="utf-8"))
    return data["summary"], {"questions": data["questions"]}


def _llm_keys() -> list[str]:
    return load_config(DEFAULT_BASE_CONFIG).models.llm_keys()


def _comparable(summary: dict[str, Any], questions: dict[str, Any]) -> str:
    """Everything a run reports except the wall-clock measurements (which differ between two
    sequential runs as well)."""
    s = {
        k: v
        for k, v in summary.items()
        if k
        not in ("started_at", "finished_at", "latency_p50_ms", "latency_p95_ms", "ingest_seconds")
    }
    s["metrics"] = {k: v for k, v in s["metrics"].items() if k not in LATENCY_KEYS}
    s["per_category"] = {
        c: {k: v for k, v in m.items() if k not in LATENCY_KEYS}
        for c, m in s["per_category"].items()
    }
    qs = [{k: v for k, v in q.items() if k != "latency_ms"} for q in questions["questions"]]
    return json.dumps({"summary": s, "questions": qs}, sort_keys=True)


@pytest.mark.integration
def test_parallel_run_is_identical_to_sequential_and_resumes_without_repeats(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_backed: Callable[[Provider], None],
) -> None:
    manifest, gold = corpus
    jitter = random.Random(3)
    jitter_lock = threading.Lock()

    def latency(n: int) -> float:
        with jitter_lock:  # replies come back in a different order than they were sent
            return jitter.random() * 0.01

    # 1. sequential reference
    _fresh_state(monkeypatch, tmp_path / "cache_seq")
    seq_provider = Provider(latency=latency)
    api_backed(seq_provider)
    seq = _run(manifest, gold, 1, tmp_path / "seq.duckdb")
    seq_spend = get_tracker().total_usd
    assert len(seq_provider.requests) > len(_goldset())  # transforms, answers, judge

    # 2. parallel, from scratch
    _fresh_state(monkeypatch, tmp_path / "cache_par")
    par_provider = Provider(latency=latency)
    api_backed(par_provider)
    par = _run(manifest, gold, 8, tmp_path / "par.duckdb")
    assert _comparable(*par) == _comparable(*seq)  # byte-identical
    assert len(par_provider.requests) == len(seq_provider.requests)
    assert get_tracker().total_usd == pytest.approx(seq_spend)
    assert par_provider.peak > 1  # it really ran in parallel

    # 3. parallel, interrupted by a 402 partway, then resumed after a "top-up"
    _fresh_state(monkeypatch, tmp_path / "cache_resume")
    cut = len(seq_provider.requests) // 2

    def refuse_after_cut(n: int, kwargs: dict[str, Any]) -> None:
        if n >= cut:
            raise _status_error(402, "Out of credits")

    broken = Provider(latency=latency, fail=refuse_after_cut)
    api_backed(broken)
    with pytest.raises(QuotaStop):
        _run(manifest, gold, 8, tmp_path / "resume.duckdb")
    from docrag.generate.llm import reset_llm_clients

    reset_llm_clients()  # a new process: the provider gates start open again
    resumed = Provider(latency=latency)
    api_backed(resumed)
    res = _run(manifest, gold, 8, tmp_path / "resume.duckdb")
    assert _comparable(*res) == _comparable(*seq)
    served = broken.served + resumed.served
    assert len(served) == len(set(served)) == len(seq_provider.requests)  # nothing paid twice


def test_throughput_gain_at_the_api_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    """48 distinct requests of 50 ms each: one at a time vs 8 in flight."""
    timings: dict[int, float] = {}
    for workers in (1, 8):
        provider = Provider(latency=0.05)
        client = _client(
            monkeypatch, provider, _model(max_concurrency=8, rpm=None, tpm=None, rpd=None)
        )
        t0 = time.perf_counter()
        parallel_map(
            lambda i, c=client, w=workers: c.complete([Message.user(f"{w}: request {i}")]),
            list(range(48)),
            workers,
        )
        timings[workers] = time.perf_counter() - t0
        assert len(provider.requests) == 48 and provider.peak == workers
    speedup = timings[1] / timings[8]
    print(
        f"\nAPI layer: sequential {timings[1]:.2f} s, 8 in flight {timings[8]:.2f} s: {speedup:.1f}x"
    )
    assert speedup >= 5.0


@pytest.mark.integration
def test_throughput_gain_of_a_whole_run(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    api_backed: Callable[[Provider], None],
) -> None:
    """The evaluation loop (transform, retrieval, answer, judge per question) with 50 ms per
    API call. Retrieval stays one question at a time; each question's three calls are serial."""
    manifest, gold = corpus
    timings: dict[int, list[float]] = {1: [], 8: []}
    for workers in (1, 8):
        _fresh_state(monkeypatch, tmp_path / f"cache_{workers}")
        provider = Provider(latency=0.05)
        api_backed(provider)
        _run(manifest, gold, workers, tmp_path / f"t{workers}.duckdb", timings[workers])
    seq, par = timings[1][0], timings[8][0]
    print(f"\nwhole run: sequential {seq:.2f} s, 8 workers {par:.2f} s: {seq / par:.1f}x")
    assert seq / par >= 3.0


# ---------------------------------------------------------------------------------------
# Rate-limit headers (the real openai SDK over a mock transport: no network)
# ---------------------------------------------------------------------------------------


def _sdk_client(monkeypatch: pytest.MonkeyPatch, handler: Callable[[Any], Any]) -> LLMClient:
    import httpx
    import openai

    sdk = openai.OpenAI(
        api_key="test",
        base_url="https://provider.test/v1",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    client = LLMClient(_model("answerer", rps=None, tpm=None))
    monkeypatch.setattr(client, "_get_openai_client", lambda: sdk)
    return client


def test_rate_limit_headers_are_kept_and_errors_still_map(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    body = {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "mistral-small-2603",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
    }
    headers = {"x-ratelimit-limit-tokens-minute": "500000", "X-RateLimit-Remaining-Req": "5"}
    status = {"code": 200}

    def handler(request: Any) -> Any:
        if status["code"] == 200:
            return httpx.Response(200, json=body, headers=headers)
        if status["code"] == 429:
            return httpx.Response(429, json={"message": "slow down"}, headers={"retry-after": "3"})
        return httpx.Response(402, json={"message": "Out of credits"})

    client = _sdk_client(monkeypatch, handler)
    r = client.complete([Message.user("hello")])
    assert r.text == "hi" and (r.usage.input_tokens, r.usage.output_tokens) == (5, 2)
    assert client.rate_limit_headers == {
        "x-ratelimit-limit-tokens-minute": "500000",
        "x-ratelimit-remaining-req": "5",
    }

    from docrag.generate.llm import ProviderRateLimited

    status["code"] = 429
    with pytest.raises(ProviderRateLimited) as rl:
        client._openai([Message.user("again")], None, None, 16, None)
    assert rl.value.retry_after == 3.0
    status["code"] = 402
    with pytest.raises(BillingStop):
        client.complete([Message.user("and again")])

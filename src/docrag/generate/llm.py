"""Provider-agnostic LLM/VLM client with content caching and spend tracking.

Providers:

* ``anthropic``          - official ``anthropic`` SDK (Claude models)
* ``openai_compatible``  - official ``openai`` SDK against any OpenAI-compatible endpoint
                           (Mistral, Gemini's compatibility endpoint, OpenAI, OpenRouter, ...).
                           Endpoint differences (token-limit parameter name, temperature,
                           structured-output mode, reasoning effort, image limits) come from
                           the model's config entry, never from branches on a provider name.
* ``stub``               - deterministic offline responses for tests and CI

Every call is cached by the SHA-256 of (model, system, messages incl. image bytes, schema,
sampling params, prompt version). Cache hits cost nothing and are reported in cache stats;
misses are priced with the model config and recorded against the spend ceiling.
"""

from __future__ import annotations

import base64
import copy
import io
import json
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from docrag.config import LLMModelConfig, get_settings
from docrag.generate.prompts import get_prompt
from docrag.schemas import Usage
from docrag.utils.cache import ContentCache, content_key, get_cache
from docrag.utils.cost import SpendTracker, get_tracker, price
from docrag.utils.logging import get_logger
from docrag.utils.parallel import ProviderGate, gate_for, reset_gates
from docrag.utils.usage import (
    BillingStop,
    RateLimiter,
    RateLimitStop,
    format_local,
    limiter_for,
)

log = get_logger(__name__)

# How long the served client keeps an idle connection (D84). The SDK's 5 s would close the one the
# warm-up opened long before the first question. It stays under the time after which Mistral's
# endpoint closes one, and under the 4 minutes after which some cloud gateways drop one silently.
KEEP_CONNECTION_S = 200.0
WARM_UP_TIMEOUT_S = 10.0  # the warm-up's one request; the server does not wait longer to be ready


def _sleep(seconds: float) -> None:
    """429 backoff sleep (a module-level seam so tests do not actually wait)."""
    time.sleep(seconds)


@dataclass
class ImagePart:
    png_bytes: bytes
    media_type: str = "image/png"


@dataclass
class TextPart:
    text: str


Part = ImagePart | TextPart


@dataclass
class Message:
    role: str  # "user" | "assistant"
    parts: list[Part] = field(default_factory=list)

    @classmethod
    def user(cls, *parts: Part | str) -> Message:
        return cls("user", [TextPart(p) if isinstance(p, str) else p for p in parts])

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls("assistant", [TextPart(text)])


@dataclass
class LLMResponse:
    text: str
    usage: Usage
    parsed: Any = None
    stop_reason: str | None = None
    cached: bool = False


@dataclass(frozen=True)
class WarmUp:
    """What :meth:`LLMClient.warm_up` took before the first question."""

    load_s: float  # importing the SDK and creating the client
    request_s: float  # the model list, the new connection included


class LiveReply:
    """Follows one reply while the model writes it (``LLMClient.complete(live=...)``, D80).

    ``text`` gets each piece of the raw reply as it arrives. ``restart`` is called when the pieces
    so far are void, because the request is sent again after a failure in the middle. Nothing here
    is final: the schema, the cache and the metering see only the complete reply, as without it.
    A reply from the cache, or from a provider that is not streamed, brings no pieces."""

    def __init__(
        self, text: Callable[[str], None], restart: Callable[[], None] = lambda: None
    ) -> None:
        self._text = text
        self._restart = restart
        self._any = False
        self._sent_at = 0.0
        self._connecting_at = 0.0
        self.attempts = 0  # requests sent, the retries included
        # Of the last request. The first includes the two below it, where they are known (D84).
        self.first_token_ms: float | None = None
        self.client_ms: float | None = None  # loading the provider's client; about 0 once loaded
        self.connect_ms: float | None = None  # opening a connection; 0 when one was open

    def sent(self) -> None:
        if self._any:
            self._tell(self._restart)
        self._any = False
        self.first_token_ms = self.client_ms = self.connect_ms = None
        self.attempts += 1
        self._sent_at = time.perf_counter()

    @property
    def wait_ms(self) -> float | None:
        """The provider's part of ``first_token_ms``: from the request, on an open connection, to
        the first text."""
        if self.first_token_ms is None or self.client_ms is None or self.connect_ms is None:
            return None
        return max(0.0, self.first_token_ms - self.client_ms - self.connect_ms)

    def connection_event(self, name: str, _info: Any) -> None:
        """The HTTP library's report on this request's connection: the TCP connection first, the
        name lookup included, then TLS."""
        if name == "connection.connect_tcp.started":
            self._connecting_at = time.perf_counter()
        elif name in ("connection.connect_tcp.complete", "connection.start_tls.complete"):
            self.connect_ms = (time.perf_counter() - self._connecting_at) * 1000.0

    def got(self, piece: str) -> None:
        if not piece:
            return
        if self.first_token_ms is None:
            self.first_token_ms = (time.perf_counter() - self._sent_at) * 1000.0
        self._any = True
        self._tell(self._text, piece)

    @staticmethod
    def _tell(listener: Callable[..., None], *args: str) -> None:
        try:
            listener(*args)
        except Exception:  # a listener that went away never costs us a reply that is paid for
            log.debug("a live reply's listener failed", exc_info=True)


# The live reply whose request is being sent in this thread, for the served client's connection hook
_sending: ContextVar[LiveReply | None] = ContextVar("docrag_live_reply", default=None)


def _watch_connection(request: Any) -> None:
    live = _sending.get()
    if live is not None:
        live.connect_ms = 0.0  # unless this request has to open one
        request.extensions["trace"] = live.connection_event


class LLMError(RuntimeError):
    pass


class UnusableReply(LLMError):
    """A served (and billed) reply with nothing usable in it: invalid JSON or a schema
    mismatch, typically a reply cut off by the token cap (``stop_reason`` 'length'). It is
    never cached. Carries the usage it was billed for, so a caller that records the question
    as unanswered still counts what it cost (the eval scores an unusable answer as a no-answer,
    PROGRESS.md D60)."""

    def __init__(
        self, message: str, *, namespace: str, stop_reason: str | None, usage: Usage
    ) -> None:
        super().__init__(message)
        self.namespace = namespace
        self.stop_reason = stop_reason
        self.usage = usage


class ProviderRateLimited(LLMError):
    """HTTP 429 from the provider, with whatever it said about when to come back."""

    def __init__(self, message: str, body: str = "", retry_after: float | None = None) -> None:
        super().__init__(message)
        self.body = body
        self.retry_after = retry_after


class ProviderHTTPError(LLMError):
    """A non-retryable HTTP error from the provider (4xx other than 429 and billing stops)."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class StreamRefused(LLMError):
    """The endpoint refused a streamed request outright (HTTP 400 or 422, before any text)."""


class ProviderUnavailable(LLMError):
    """Transient provider failure (5xx, timeout, connection error)."""


def _strip_fences(text: str) -> str:
    t = text.strip()
    m = re.match(r"^```(?:json)?\s*(.*?)\s*```$", t, re.S)
    return m.group(1) if m else t


def parse_json_response(text: str) -> Any:
    t = _strip_fences(text)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        # Salvage the first {...} or [...] block.
        m = re.search(r"(\{.*\}|\[.*\])", t, re.S)
        if not m:
            raise
        return json.loads(m.group(1))


def _messages_fingerprint(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        parts: list[Any] = []
        for p in m.parts:
            if isinstance(p, TextPart):
                parts.append({"t": p.text})
            else:
                parts.append({"i": content_key(p.png_bytes), "mt": p.media_type})
        out.append({"role": m.role, "parts": parts})
    return out


class LLMClient:
    """One client per model-config entry. Construct via :func:`get_llm`."""

    def __init__(
        self,
        cfg: LLMModelConfig,
        cache: ContentCache | None = None,
        tracker: SpendTracker | None = None,
        prompt_version: str = "v1",
        limiter: RateLimiter | None = None,
    ) -> None:
        self.cfg = cfg
        self.cache = cache if cache is not None else get_cache()
        self.tracker = tracker if tracker is not None else get_tracker()
        self.prompt_version = prompt_version
        self._limiter = limiter
        self._client: Any = None
        self._lock = threading.Lock()
        self._flights: dict[tuple[str, str], threading.Event] = {}
        self._flights_lock = threading.Lock()
        self._streams = True  # until the endpoint refuses a streamed request (D80)
        self.rate_limit_headers: dict[
            str, str
        ] = {}  # of the latest reply, if the provider sends any

    @property
    def gate(self) -> ProviderGate:
        """Concurrency gate of this model's provider account (shared by its models)."""
        return gate_for(self.cfg.concurrency_group, self.cfg.limits.max_concurrency)

    @property
    def limiter(self) -> RateLimiter:
        """Rate limiter + usage ledger of this model (created on the first real call)."""
        if self._limiter is None:
            self._limiter = limiter_for(self.cfg)
        return self._limiter

    # -- public ------------------------------------------------------------------------
    def complete(
        self,
        messages: Sequence[Message],
        system: str | None = None,
        *,
        schema: type[BaseModel] | dict[str, Any] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        namespace: str = "llm",
        use_cache: bool = True,
        live: LiveReply | None = None,
    ) -> LLMResponse:
        """One reply, from the cache or the provider. With ``live`` the request is streamed (the
        same request otherwise) and ``live`` hears each piece; the result is the same."""
        max_tokens = max_tokens or self.cfg.max_tokens
        json_schema = _schema_dict(schema)
        messages = self._prepare_images(messages)
        key = content_key(
            self.cfg.provider,
            self.cfg.model,
            system or "",
            _messages_fingerprint(messages),
            json_schema,
            max_tokens,
            temperature if self.cfg.temperature_supported else None,
            self.cfg.thinking,
            self.cfg.effort,
            self.cfg.structured_output if json_schema is not None else None,
            self.cfg.reasoning_effort,
            self.cfg.reasoning_reserve_tokens,
            self.prompt_version,
        )
        if not use_cache:
            return self._miss(
                messages,
                system,
                schema,
                json_schema,
                max_tokens,
                temperature,
                namespace,
                None,
                live,
            )
        # Single flight: identical requests in flight at the same time (parallel workers) are
        # sent once; the others wait and replay the reply from the cache, exactly like a
        # sequential run that meets the same request twice.
        # Each call counts once in the cache stats (a hit if it was replayed), like in a
        # sequential run, however many times it looked.
        flight = (namespace, key)
        waited = 0.0
        while True:
            hit = self.cache.get(namespace, key, count=False)
            if hit is not None:
                self.cache.count(namespace, hit=True)
                return self._replay(hit, schema, waited)
            with self._flights_lock:
                done = self._flights.get(flight)
                leader = done is None
                if leader:
                    done = self._flights[flight] = threading.Event()
            assert done is not None
            if not leader:
                t0 = time.perf_counter()
                done.wait()  # then: a cache hit, or (the leader failed) try ourselves
                waited += time.perf_counter() - t0
                continue
            try:
                # The previous leader may have cached the reply between our lookup and our
                # registration: look once more before paying for it.
                hit = self.cache.get(namespace, key, count=False)
                if hit is not None:
                    self.cache.count(namespace, hit=True)
                    return self._replay(hit, schema, waited)
                self.cache.count(namespace, hit=False)
                resp = self._miss(
                    messages,
                    system,
                    schema,
                    json_schema,
                    max_tokens,
                    temperature,
                    namespace,
                    key,
                    live,
                )
                resp.usage.wait_ms += waited * 1000.0
                return resp
            finally:
                with self._flights_lock:
                    self._flights.pop(flight, None)
                done.set()

    def _replay(
        self,
        hit: dict[str, Any],
        schema: type[BaseModel] | dict[str, Any] | None,
        waited_s: float = 0.0,
    ) -> LLMResponse:
        """A cached reply: no cost to us, its original cost and latency are reported."""
        latency = float(hit.get("latency_ms", 0.0))
        resp = LLMResponse(
            text=hit["text"],
            usage=Usage(
                model=self.cfg.model,
                cached=True,
                input_tokens=int(hit.get("input_tokens", 0)),
                output_tokens=int(hit.get("output_tokens", 0)),
                cost_usd=float(hit.get("cost_usd", 0.0)),
                latency_ms=latency,
                wait_ms=waited_s * 1000.0,
                replayed_latency_ms=latency,
            ),
            stop_reason=hit.get("stop_reason"),
            cached=True,
        )
        resp.parsed = _parse(schema, resp.text) if schema else None
        return resp

    def _miss(
        self,
        messages: Sequence[Message],
        system: str | None,
        schema: type[BaseModel] | dict[str, Any] | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
        namespace: str,
        key: str | None,
        live: LiveReply | None = None,
    ) -> LLMResponse:
        """One paid request: reserve its worst-case cost, send it, cache it, settle the cost.

        ``key`` is the content-cache key (``None``: do not cache)."""
        reservation = self.tracker.reserve(
            self._worst_case_usd(messages, system, json_schema, max_tokens),
            family=self.cfg.family,
            what=f"{self.cfg.model} '{namespace}' request",
        )
        try:
            resp = self._call_with_limits(
                messages, system, json_schema, max_tokens, temperature, live
            )
        except BaseException:
            self.tracker.release(reservation)  # not served: nothing billed, nothing recorded
            raise
        parse_error: ValueError | None = None
        try:
            resp.usage.cost_usd = price(
                self.cfg,
                resp.usage.input_tokens,
                resp.usage.output_tokens,
                resp.usage.cache_read_tokens,
            )
            resp.usage.model = self.cfg.model
            try:
                resp.parsed = _parse(schema, resp.text) if schema else None
            except ValueError as e:  # invalid JSON or schema mismatch: never cache it
                parse_error = e
            if key is not None and parse_error is None:
                # Cached BEFORE the cost is settled, so a reply that was paid for is never
                # lost, even if settling it stops the run.
                self.cache.set(
                    namespace,
                    key,
                    {
                        "text": resp.text,
                        "stop_reason": resp.stop_reason,
                        "input_tokens": resp.usage.input_tokens,
                        "output_tokens": resp.usage.output_tokens,
                        "cost_usd": resp.usage.cost_usd,
                        "latency_ms": resp.usage.latency_ms,
                    },
                )
        finally:
            self.tracker.settle(reservation, resp.usage)  # exactly once per served request
        if parse_error is not None:
            raise UnusableReply(
                f"{self.cfg.model} returned an unusable '{namespace}' reply "
                f"(stop_reason={resp.stop_reason}, {resp.usage.output_tokens} output tokens, "
                f"cap {max_tokens} + reasoning reserve {self.cfg.reasoning_reserve_tokens}): "
                f"{type(parse_error).__name__}. It was not cached. If it was cut off "
                "(stop_reason 'length'), raise this model's reasoning_reserve_tokens or the "
                "stage's token limit (generation.max_output_tokens for answers, "
                "models.<role>.max_tokens otherwise).",
                namespace=namespace,
                stop_reason=resp.stop_reason,
                usage=resp.usage,
            ) from parse_error
        return resp

    # -- rate limits, 429 handling, usage ledger -------------------------------------------
    def _estimate_tokens(
        self, messages: Sequence[Message], system: str | None, max_tokens: int
    ) -> int:
        """Worst-case token estimate used to pace tpm before the provider reports usage."""
        lim = self.cfg.limits
        chars = len(system or "")
        images = 0
        for m in messages:
            for p in m.parts:
                if isinstance(p, TextPart):
                    chars += len(p.text)
                else:
                    images += 1
        return (
            int(chars / lim.chars_per_token_estimate)
            + images * lim.image_tokens_estimate
            + max_tokens
            + self.cfg.reasoning_reserve_tokens
        )

    def _call_with_limits(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
        live: LiveReply | None = None,
    ) -> LLMResponse:
        """One provider call under the model's rate limits.

        * waits for rps / rpm / tpm room; raises ``QuotaExhausted`` when the daily or monthly
          quota is used up (local counter, or the provider's 429 body says so);
        * a per-minute 429 is retried after ``Retry-After`` (or exponential backoff), at most
          ``limits.max_retries`` times, then ``RateLimitStop``;
        * exactly the configured model is used: there is no fallback to another model.
        """
        request = (messages, system, json_schema, max_tokens, temperature)
        if self.cfg.provider == "stub":
            return self._call(*request) if live is None else self._call_live(*request, live)
        limiter, lim, gate = self.limiter, self.cfg.limits, self.gate
        refused: StreamRefused | None = None  # a streamed request was: this one goes without
        est = self._estimate_tokens(messages, system, max_tokens)
        waited = 0.0
        attempt = 0
        while True:
            # A slot of the provider account first (concurrency, and the pause after a 429),
            # then room in this model's rate limits. Both waits are excluded from latency.
            waited += gate.acquire()
            try:
                request_id, w = limiter.acquire(est)
            except BaseException:
                gate.release(ok=False)  # nothing was sent
                raise
            waited += w
            t0 = time.perf_counter()
            try:
                if live is None:
                    resp = self._call(*request)
                else:
                    resp = self._call_live(*request, live, stream=refused is None)
            except StreamRefused as e:
                gate.release(ok=False)  # refused before any text: nothing was served or billed
                refused = e
                continue
            except ProviderRateLimited as e:
                gate.release(ok=False)
                attempt += 1
                delay = self._delay_after_429(e, attempt)  # raises on a quota / repeated 429
                log.warning(
                    "%s: retry %d/%d in %.1f s", self.cfg.model, attempt, lim.max_retries, delay
                )
                gate.rate_limited(delay)  # the next acquire sleeps it off, for the whole group
                continue
            except ProviderUnavailable as e:
                gate.release(ok=False)  # not a rate-limit signal: the limit stays as it is
                attempt += 1
                if attempt > lim.max_retries:
                    raise LLMError(f"{e} (gave up after {lim.max_retries} retries)") from e
                delay = self._backoff(attempt)
                log.warning("%s: %s", self.cfg.model, e)
                log.warning(
                    "%s: retry %d/%d in %.1f s", self.cfg.model, attempt, lim.max_retries, delay
                )
                _sleep(delay)
                waited += delay
                continue
            except BillingStop as e:
                # Closed BEFORE the slot is freed, so no waiting request slips through.
                gate.stop(e)  # credit or budget gone: nothing else of this account is sent
                gate.release(ok=False)
                raise
            except BaseException:
                gate.release(ok=False)
                raise
            gate.release(ok=True)
            if refused is not None:  # it was the streaming, not the question, that was refused
                self._streams = False
                log.warning("%s; asking without streaming from now on", refused)
            resp.usage.latency_ms = (time.perf_counter() - t0) * 1000.0
            resp.usage.wait_ms = waited * 1000.0
            limiter.settle(request_id, resp.usage.input_tokens, resp.usage.output_tokens)
            return resp

    def _worst_case_usd(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
    ) -> float:
        """Upper bound of a request's cost, reserved against the spend ceilings before sending."""
        return price(self.cfg, *self._worst_case_tokens(messages, system, json_schema, max_tokens))

    def _worst_case_tokens(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
    ) -> tuple[int, int]:
        """The most input and output tokens a request can be billed for.

        Input: the UTF-8 bytes of every text (a token is at least one byte), the schema and
        the instruction that may carry it, a per-message allowance for the chat template, and
        ``limits.image_tokens_max`` per image. Output: the token cap the request is sent with.
        """
        lim = self.cfg.limits
        n_bytes = len((system or "").encode("utf-8"))
        images = 0
        for m in messages:
            for p in m.parts:
                if isinstance(p, TextPart):
                    n_bytes += len(p.text.encode("utf-8"))
                else:
                    images += 1
        if json_schema is not None:
            n_bytes += len(json.dumps(json_schema)) + 1024
        input_tokens = n_bytes + 64 * (len(messages) + 1) + images * lim.image_tokens_max
        output_tokens = max_tokens + self.cfg.reasoning_reserve_tokens
        if self.cfg.thinking == "budget" and self.cfg.thinking_budget:
            output_tokens = max(output_tokens, self.cfg.thinking_budget + 512)
        return input_tokens, output_tokens

    def _note_rate_limit_headers(self, headers: Any) -> None:
        """Keep the provider's rate-limit headers of the latest reply (``rate_limit_headers``)
        and log them once per client: providers that do not publish their limits (Mistral)
        report them here."""
        try:
            found = {
                str(k).lower(): str(v) for k, v in headers.items() if "ratelimit" in str(k).lower()
            }
        except AttributeError:
            return
        if not found:
            return
        first = not self.rate_limit_headers
        self.rate_limit_headers = found
        if first:
            log.info("%s rate-limit headers: %s", self.cfg.model, found)

    def _backoff(self, attempt: int) -> float:
        lim = self.cfg.limits
        return float(min(lim.backoff_max_s, lim.backoff_initial_s * 2 ** (attempt - 1)))

    def _delay_after_429(self, e: ProviderRateLimited, attempt: int) -> float:
        """Seconds to wait before retrying a per-minute 429; raises a clean stop otherwise."""
        limiter, lim = self.limiter, self.cfg.limits
        period = limiter.classify_429(e.body)
        if period != "minute":
            raise limiter.mark_exhausted(period) from e
        if attempt > lim.max_retries:
            raise RateLimitStop(
                f"{self.cfg.model} is still rate-limited after {lim.max_retries} retries; "
                "stopping (no fallback to another model). If this is the daily quota it "
                f"resets at {format_local(limiter.next_daily_reset())}; "
                "rerun the same command to continue"
            ) from e
        delay = e.retry_after
        if delay is None:
            delay = limiter.retry_after_from_body(e.body)
        if delay is None:
            delay = self._backoff(attempt)
        if delay > lim.max_wait_s:
            raise RateLimitStop(
                f"{self.cfg.model}: the provider asked to wait {delay:.0f} s, more than "
                f"limits.max_wait_s={lim.max_wait_s:.0f} s; stopping. "
                "Rerun the same command to continue"
            ) from e
        return delay

    # -- image limits (config-driven) ---------------------------------------------------
    def _prepare_images(self, messages: Sequence[Message]) -> list[Message]:
        """Apply the model's image limits: downscale to ``image_max_side``; refuse (never
        silently drop) images beyond ``max_images`` or larger than ``max_image_bytes``."""
        cfg = self.cfg
        n_images = sum(isinstance(p, ImagePart) for m in messages for p in m.parts)
        if n_images == 0:
            return list(messages)
        if not cfg.supports_images:
            raise LLMError(f"{cfg.model} is configured with supports_images=false but got images")
        if cfg.max_images is not None and n_images > cfg.max_images:
            raise LLMError(
                f"{cfg.model}: {n_images} images in one request exceeds max_images={cfg.max_images}"
            )
        out: list[Message] = []
        for m in messages:
            parts: list[Part] = []
            for p in m.parts:
                if isinstance(p, ImagePart):
                    if cfg.image_max_side is not None:
                        p = _downscale(p, cfg.image_max_side)
                    if cfg.max_image_bytes is not None and len(p.png_bytes) > cfg.max_image_bytes:
                        raise LLMError(
                            f"{cfg.model}: image of {len(p.png_bytes)} bytes exceeds "
                            f"max_image_bytes={cfg.max_image_bytes}; lower image_max_side"
                        )
                parts.append(p)
            out.append(Message(m.role, parts))
        return out

    def _get_openai_client(self, served: bool = False) -> Any:
        """The SDK's client, created on first use. With ``served`` (streamed answers and the
        warm-up, never the evaluation) it also keeps an idle connection for ``KEEP_CONNECTION_S``
        and reports how long opening one took (D84)."""
        import openai

        with self._lock:
            if self._client is None:
                settings = get_settings()
                env = self.cfg.api_key_env or "OPENAI_API_KEY"
                key = settings.api_key_for_env(env)
                if not key:
                    raise LLMError(f"missing API key {env}")
                base_url = self.cfg.base_url or settings.base_url_for_env(self.cfg.base_url_env)
                # max_retries=0: 429s and transient errors are handled in _call_with_limits,
                # which knows the model's limits and must never retry a daily-quota error.
                if served:
                    known = openai.DEFAULT_CONNECTION_LIMITS
                    limits = type(known)(
                        max_connections=known.max_connections,
                        max_keepalive_connections=known.max_keepalive_connections,
                        keepalive_expiry=KEEP_CONNECTION_S,
                    )
                    http = openai.DefaultHttpxClient(
                        limits=limits, event_hooks={"request": [_watch_connection]}
                    )
                    self._client = openai.OpenAI(
                        api_key=key, base_url=base_url, max_retries=0, http_client=http
                    )
                else:
                    self._client = openai.OpenAI(api_key=key, base_url=base_url, max_retries=0)
            return self._client

    def _load_served_client(self) -> Any:
        """The served client with the chat endpoint's classes, which the SDK would otherwise import
        with the first request."""
        client = self._get_openai_client(served=True)
        getattr(client.chat.completions, "with_raw_response", None)
        return client

    def warm_up(self) -> WarmUp | None:
        """Load the provider's client and open its connection before the first question (D84).

        The one request is the endpoint's model list: it generates nothing and is not billed.
        Raises what fails, a missing key included; the first answer then loads as without it.
        None for a provider that is not streamed: there is nothing to load for the stub."""
        if self.cfg.provider != "openai_compatible":
            return None
        t0 = time.perf_counter()
        client = self._load_served_client()
        t1 = time.perf_counter()
        client.models.list(timeout=WARM_UP_TIMEOUT_S)
        return WarmUp(load_s=t1 - t0, request_s=time.perf_counter() - t1)

    def list_models(self) -> list[Any]:
        """Raw entries of the endpoint's model list (``GET /models``); one API call."""
        if self.cfg.provider != "openai_compatible":
            raise LLMError(
                f"list_models is only supported for openai_compatible, not {self.cfg.provider}"
            )
        return list(self._get_openai_client().models.list())

    # -- providers ----------------------------------------------------------------------
    def _call(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
    ) -> LLMResponse:
        if self.cfg.provider == "stub":
            return _stub_call(messages, system, json_schema)
        if self.cfg.provider == "anthropic":
            return self._anthropic(messages, system, json_schema, max_tokens, temperature)
        if self.cfg.provider == "openai_compatible":
            return self._openai(messages, system, json_schema, max_tokens, temperature)
        raise LLMError(f"unknown provider {self.cfg.provider}")

    def _call_live(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
        live: LiveReply,
        stream: bool = True,
    ) -> LLMResponse:
        """:meth:`_call`, streamed where the provider is; ``live`` hears each piece."""
        live.sent()
        if self.cfg.provider == "openai_compatible" and self._streams and stream:
            return self._openai_stream(messages, system, json_schema, max_tokens, temperature, live)
        resp = self._call(messages, system, json_schema, max_tokens, temperature)
        if self.cfg.provider == "stub":  # in pieces, so the offline sample shows it too
            for i in range(0, len(resp.text), 12):
                live.got(resp.text[i : i + 12])
        return resp

    def _anthropic(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
    ) -> LLMResponse:
        import anthropic

        with self._lock:
            if self._client is None:
                settings = get_settings()
                key = settings.api_key_for_env(self.cfg.api_key_env or "ANTHROPIC_API_KEY")
                if not key:
                    raise LLMError(f"missing API key {self.cfg.api_key_env or 'ANTHROPIC_API_KEY'}")
                self._client = anthropic.Anthropic(api_key=key, max_retries=4)
        content_msgs = []
        for m in messages:
            blocks: list[dict[str, Any]] = []
            for p in m.parts:
                if isinstance(p, TextPart):
                    blocks.append({"type": "text", "text": p.text})
                else:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": p.media_type,
                                "data": base64.standard_b64encode(p.png_bytes).decode("ascii"),
                            },
                        }
                    )
            content_msgs.append({"role": m.role, "content": blocks})
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": max_tokens,
            "messages": content_msgs,
        }
        if system:
            kwargs["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]
        if json_schema is not None:
            kwargs["output_config"] = {"format": {"type": "json_schema", "schema": json_schema}}
        if self.cfg.thinking == "adaptive":
            kwargs["thinking"] = {"type": "adaptive"}
            if self.cfg.effort:
                kwargs.setdefault("output_config", {})["effort"] = self.cfg.effort
        elif self.cfg.thinking == "budget" and self.cfg.thinking_budget:
            kwargs["thinking"] = {"type": "enabled", "budget_tokens": self.cfg.thinking_budget}
            kwargs["max_tokens"] = max(max_tokens, self.cfg.thinking_budget + 512)
        elif (
            temperature is not None
            and self.cfg.thinking == "none"
            and self.cfg.temperature_supported
        ):
            kwargs["temperature"] = temperature
        try:
            resp = self._client.messages.create(**kwargs)
        except anthropic.APIStatusError as e:
            raise LLMError(f"anthropic {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError(f"anthropic connection error: {e}") from e
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        u = resp.usage
        usage = Usage(
            input_tokens=int(u.input_tokens or 0),
            output_tokens=int(u.output_tokens or 0),
            cache_read_tokens=int(getattr(u, "cache_read_input_tokens", 0) or 0),
            cache_write_tokens=int(getattr(u, "cache_creation_input_tokens", 0) or 0),
        )
        return LLMResponse(text=text, usage=usage, stop_reason=resp.stop_reason)

    def _openai(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
    ) -> LLMResponse:
        client = self._get_openai_client()
        kwargs = self._openai_request(messages, system, json_schema, max_tokens, temperature)
        with self._openai_errors():
            resp = self._openai_create(client, kwargs)
        choice = resp.choices[0]
        text = _content_text(choice.message.content)
        return LLMResponse(
            text=text, usage=_openai_usage(resp.usage), stop_reason=choice.finish_reason
        )

    def _openai_create(self, client: Any, kwargs: dict[str, Any]) -> Any:
        """Send the request; the raw response also carries the provider's headers."""
        raw_api = getattr(client.chat.completions, "with_raw_response", None)
        if raw_api is None:  # test fakes
            return client.chat.completions.create(**kwargs)
        raw = raw_api.create(**kwargs)
        self._note_rate_limit_headers(raw.headers)
        return raw.parse()

    def _openai_stream(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
        live: LiveReply,
    ) -> LLMResponse:
        """The request of :meth:`_openai` plus ``stream: true``, read to its end (D80).

        A reply that breaks off is a transient failure, retried like a lost connection, never a
        short answer. One that ends in an error but was billed is returned and counted, as it is
        without streaming. ``stream_options`` is not sent: Mistral puts the usage in the last chunk
        anyway. Without any usage a complete reply is counted at the most it can have cost."""
        t0 = time.perf_counter()
        import httpx
        import openai

        client = self._load_served_client()
        live.client_ms = (time.perf_counter() - t0) * 1000.0
        kwargs = self._openai_request(messages, system, json_schema, max_tokens, temperature)
        parts: list[str] = []
        used: Any = None
        finish: str | None = None
        sending = _sending.set(live)
        try:
            with (
                self._openai_errors(),
                self._openai_create(client, {**kwargs, "stream": True}) as stream,
            ):
                for chunk in stream:
                    used = getattr(chunk, "usage", None) or used
                    for choice in chunk.choices[:1]:
                        piece = _content_text(choice.delta.content)
                        parts.append(piece)
                        live.got(piece)
                        finish = choice.finish_reason or finish
        except ProviderHTTPError as e:
            if e.status_code in (400, 422) and not parts:
                raise StreamRefused(f"{e} (a streamed request)") from e
            raise
        except (httpx.HTTPError, openai.APIError, ValueError) as e:
            # after the reply had begun; a ValueError is an event that is not JSON or not UTF-8
            raise ProviderUnavailable(f"{self.cfg.model}: the reply broke off: {e}") from e
        finally:
            _sending.reset(sending)
        if finish is None or (finish == "error" and used is None):
            raise ProviderUnavailable(f"{self.cfg.model}: the reply ended early ({finish})")
        if used is None:
            log.warning(
                "%s sent no usage with a streamed reply: counted at its worst case", self.cfg.model
            )
            tokens_in, tokens_out = self._worst_case_tokens(
                messages, system, json_schema, max_tokens
            )
            usage = Usage(input_tokens=tokens_in, output_tokens=tokens_out)
        else:
            usage = _openai_usage(used)
        return LLMResponse(text="".join(parts), usage=usage, stop_reason=finish)

    @contextmanager
    def _openai_errors(self) -> Iterator[None]:
        """The SDK's errors as this client's: what is retried, what stops the run."""
        import openai

        try:
            yield
        except openai.RateLimitError as e:
            raise ProviderRateLimited(
                f"{self.cfg.model} HTTP 429: {e.message}", _error_body(e), _retry_after(e)
            ) from e
        except openai.APIStatusError as e:
            if e.status_code in self.cfg.limits.billing_stop_status_codes:
                raise BillingStop(self.cfg.model, e.status_code, str(e.message)) from e
            if e.status_code >= 500 or e.status_code == 408:
                raise ProviderUnavailable(
                    f"{self.cfg.model} HTTP {e.status_code}: {e.message}"
                ) from e
            raise ProviderHTTPError(
                f"{self.cfg.model} HTTP {e.status_code}: {e.message}", e.status_code
            ) from e
        except openai.APIConnectionError as e:
            raise ProviderUnavailable(f"{self.cfg.model} connection error: {e}") from e

    def _openai_request(
        self,
        messages: Sequence[Message],
        system: str | None,
        json_schema: dict[str, Any] | None,
        max_tokens: int,
        temperature: float | None,
    ) -> dict[str, Any]:
        """Chat-completions request body, shaped by the model's config fields."""
        mode = self.cfg.structured_output
        if json_schema is not None and mode != "json_schema":
            # The endpoint does not enforce the schema: state it in the system prompt instead.
            instruction = get_prompt(self.prompt_version, "json_schema_instruction").format(
                schema=json.dumps(json_schema, sort_keys=True)
            )
            system = f"{system}\n\n{instruction}" if system else instruction
        oa_msgs: list[dict[str, Any]] = []
        if system:
            oa_msgs.append({"role": "system", "content": system})
        for m in messages:
            oa_msgs.append({"role": m.role, "content": [_openai_part(p) for p in m.parts]})
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": oa_msgs,
            # A reasoning model's thinking counts against the same cap: the per-model reserve
            # keeps it from eating the answer budget the stage asked for.
            self.cfg.max_tokens_param: max_tokens + self.cfg.reasoning_reserve_tokens,
        }
        if temperature is not None and self.cfg.temperature_supported:
            kwargs["temperature"] = temperature
        if self.cfg.reasoning_effort:
            kwargs["reasoning_effort"] = self.cfg.reasoning_effort
        if json_schema is not None and mode == "json_schema":
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": json_schema, "strict": False},
            }
        elif json_schema is not None and mode == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------


def _openai_part(p: Part) -> dict[str, Any]:
    if isinstance(p, TextPart):
        return {"type": "text", "text": p.text}
    b64 = base64.standard_b64encode(p.png_bytes).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{p.media_type};base64,{b64}"}}


def _error_body(e: Any) -> str:
    """Raw body of a provider error response (used to tell daily-quota 429s from per-minute ones)."""
    response = getattr(e, "response", None)
    try:
        text = response.text if response is not None else ""
    except Exception:
        text = ""
    if text:
        return str(text)
    body = getattr(e, "body", None)
    return json.dumps(body, default=str) if body is not None else str(e)


def _retry_after(e: Any) -> float | None:
    """Seconds from a ``Retry-After`` (or ``retry-after-ms``) response header, if present."""
    headers = getattr(getattr(e, "response", None), "headers", None)
    if not headers:
        return None
    try:
        if headers.get("retry-after-ms"):
            return max(0.0, float(headers["retry-after-ms"]) / 1000.0)
        if headers.get("retry-after"):
            return max(0.0, float(headers["retry-after"]))
    except (TypeError, ValueError):
        return None  # an HTTP-date form: fall back to the body hint / exponential backoff
    return None


def _openai_usage(u: Any) -> Usage:
    cached = 0
    if u is not None and getattr(u, "prompt_tokens_details", None) is not None:
        cached = int(getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0)
    return Usage(
        input_tokens=int(u.prompt_tokens or 0) if u else 0,
        output_tokens=billed_output_tokens(u),
        cache_read_tokens=cached,
    )


def billed_output_tokens(u: Any) -> int:
    """Output tokens as billed: ``completion_tokens``, or ``total_tokens - prompt_tokens`` when
    that is larger. Gemini's OpenAI-compatible endpoint leaves thinking tokens out of
    ``completion_tokens`` but counts them in ``total_tokens`` and bills them as output (Session
    E's ledger had about half of the Gemini spend the console showed); for Mistral the total is
    exactly prompt + completion, so nothing changes."""
    if u is None:
        return 0
    completion = int(getattr(u, "completion_tokens", 0) or 0)
    total = getattr(u, "total_tokens", None)
    if total is None:
        return completion
    return max(completion, int(total) - int(getattr(u, "prompt_tokens", 0) or 0))


def _content_text(content: Any) -> str:
    """Message content as text. Some endpoints return a list of typed chunks (e.g. thinking
    chunks followed by text chunks) instead of a plain string; only the text is kept."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    out: list[str] = []
    for chunk in content:
        ctype = chunk.get("type") if isinstance(chunk, dict) else getattr(chunk, "type", None)
        text = chunk.get("text") if isinstance(chunk, dict) else getattr(chunk, "text", None)
        if ctype == "text" and isinstance(text, str):
            out.append(text)
    return "".join(out)


def _downscale(part: ImagePart, max_side: int) -> ImagePart:
    from PIL import Image

    with Image.open(io.BytesIO(part.png_bytes)) as im:
        w, h = im.size
        if max(w, h) <= max_side:
            return part
        scale = max_side / max(w, h)
        small = im.convert("RGB").resize(
            (max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS
        )
    buf = io.BytesIO()
    small.save(buf, format="PNG", optimize=True)
    return ImagePart(buf.getvalue(), "image/png")


def _schema_dict(schema: type[BaseModel] | dict[str, Any] | None) -> dict[str, Any] | None:
    if schema is None:
        return None
    if isinstance(schema, dict):
        return schema
    return _tighten(_portable(schema.model_json_schema()))


def _portable(schema: dict[str, Any]) -> dict[str, Any]:
    """The subset of JSON Schema that every structured-output endpoint accepts.

    ``$defs``/``$ref`` are inlined (Gemini's structured-output docs do not list them; Mistral
    accepts either form) and ``default`` is dropped (not listed by Gemini; defaults are applied
    locally by pydantic when the reply is validated). The schemas used here are not recursive.
    """
    defs = schema.get("$defs", {})

    def resolve(node: Any, depth: int = 0) -> Any:
        if depth > 20:
            raise ValueError("recursive JSON schema: cannot be inlined")
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                target = copy.deepcopy(defs[ref.split("/")[-1]])
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return resolve({**target, **extra}, depth + 1)
            return {k: resolve(v, depth) for k, v in node.items() if k not in ("$defs", "default")}
        if isinstance(node, list):
            return [resolve(v, depth) for v in node]
        return node

    out = resolve(schema)
    assert isinstance(out, dict)
    return out


def _tighten(schema: dict[str, Any]) -> dict[str, Any]:
    """Add ``additionalProperties: false`` recursively (required by strict structured outputs)."""

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node.setdefault("additionalProperties", False)
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return schema


def _parse(schema: type[BaseModel] | dict[str, Any] | None, text: str) -> Any:
    data = parse_json_response(text)
    if isinstance(schema, type) and issubclass(schema, BaseModel):
        return schema.model_validate(data)
    return data


def _stub_call(
    messages: Sequence[Message], system: str | None, json_schema: dict[str, Any] | None
) -> LLMResponse:
    """Deterministic offline stand-in. Echoes the last user text so pipelines can be exercised."""
    last_text = ""
    for m in reversed(messages):
        for p in m.parts:
            if isinstance(p, TextPart):
                last_text = p.text
                break
        if last_text:
            break
    if json_schema is not None:
        text = json.dumps(_stub_fill(json_schema, last_text))
    else:
        text = STUB_HOOK(last_text, system) if STUB_HOOK else f"STUB: {last_text[:200]}"
    usage = Usage(input_tokens=len(last_text) // 4, output_tokens=len(text) // 4)
    return LLMResponse(text=text, usage=usage, stop_reason="end_turn")


_STUB_ID_RE = re.compile(r"\[element_ids?=([^\]]+)\]")
_STUB_ELEMENT_RE = re.compile(r"[A-Z0-9]+_[0-9]{4}:p[0-9]+:[a-z_]+[0-9]+")


def _stub_fill(
    schema: dict[str, Any], seed_text: str, key: str = "", root: dict[str, Any] | None = None
) -> Any:
    """Fill a JSON schema with deterministic, context-derived values (offline stand-in)."""
    root = root if root is not None else schema
    if "$ref" in schema:
        name = schema["$ref"].split("/")[-1]
        schema = root.get("$defs", {}).get(name, {})
    t = schema.get("type")
    if key == "citations":
        ids: list[str] = []
        for m in _STUB_ID_RE.finditer(seed_text):
            ids.extend(x.strip() for x in m.group(1).split(";") if x.strip())
        return ids[:2]
    if key == "gold_element_ids":
        return list(dict.fromkeys(_STUB_ELEMENT_RE.findall(seed_text)))[:1]
    if key == "answer":
        mm = _STUB_ID_RE.search(seed_text)
        if mm:
            after = seed_text[mm.end() :].split(chr(10), 2)
            body = after[1] if len(after) > 1 else ""
            return (body.strip() or "stub answer")[:200]
        return "stub answer"
    if key == "question":
        ids = _STUB_ELEMENT_RE.findall(seed_text)
        return (
            f"What does {ids[0]} state?"
            if ids
            else f"Stub question {abs(hash(seed_text)) % 10_000}?"
        )
    if key == "queries":
        return ["stub query"]
    if key == "rationale":
        return "stub rationale"
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object":
        return {
            k: _stub_fill(v, seed_text, k, root) for k, v in schema.get("properties", {}).items()
        }
    if t == "array":
        items = schema.get("items", {})
        resolved = items
        if "$ref" in items:
            resolved = root.get("$defs", {}).get(items["$ref"].split("/")[-1], {})
        if resolved.get("type") == "object":
            return [_stub_fill(items, seed_text, "", root)]
        return []
    if t == "string":
        return "stub"
    if t == "number":
        return 0.0
    if t == "integer":
        return 0
    if t == "boolean":
        return False
    if "anyOf" in schema:
        return _stub_fill(schema["anyOf"][0], seed_text, key, root)
    return None


# Tests can install a hook to shape stub text answers: (last_user_text, system) -> text
STUB_HOOK: Any = None

_clients: dict[str, LLMClient] = {}
_clients_lock = threading.Lock()


def get_llm(cfg: LLMModelConfig, prompt_version: str = "v1", stub: bool = False) -> LLMClient:
    """Cached client per (full model config, prompt_version). ``stub=True`` forces the stub.

    The key is the whole config entry: two roles that share a model id but differ in e.g.
    ``max_tokens`` or thinking settings must not share a client.
    """
    if stub:
        cfg = cfg.model_copy(
            update={"provider": "stub", "input_price_per_m": 0.0, "output_price_per_m": 0.0}
        )
    key = f"{content_key(cfg.model_dump(mode='json'))}:{prompt_version}"
    # The stub provider is never rate limited and never touches the usage ledger.
    with _clients_lock:
        if key not in _clients:
            _clients[key] = LLMClient(cfg, prompt_version=prompt_version)
        return _clients[key]


def reset_llm_clients() -> None:
    """Drop the cached clients and the provider gates (their limits and any billing stop)."""
    with _clients_lock:
        _clients.clear()
    reset_gates()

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
import io
import json
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from docrag.config import LLMModelConfig, get_settings
from docrag.generate.prompts import get_prompt
from docrag.schemas import Usage
from docrag.utils.cache import ContentCache, content_key, get_cache
from docrag.utils.cost import SpendTracker, get_tracker, price
from docrag.utils.logging import get_logger

log = get_logger(__name__)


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


class LLMError(RuntimeError):
    pass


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
    ) -> None:
        self.cfg = cfg
        self.cache = cache if cache is not None else get_cache()
        self.tracker = tracker if tracker is not None else get_tracker()
        self.prompt_version = prompt_version
        self._client: Any = None
        self._lock = threading.Lock()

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
    ) -> LLMResponse:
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
            self.prompt_version,
        )
        if use_cache:
            hit = self.cache.get(namespace, key)
            if hit is not None:
                resp = LLMResponse(
                    text=hit["text"],
                    usage=Usage(model=self.cfg.model, cached=True),
                    stop_reason=hit.get("stop_reason"),
                    cached=True,
                )
                resp.parsed = _parse(schema, resp.text) if schema else None
                return resp
        resp = self._call(messages, system, json_schema, max_tokens, temperature)
        resp.usage.cost_usd = price(
            self.cfg,
            resp.usage.input_tokens,
            resp.usage.output_tokens,
            resp.usage.cache_read_tokens,
        )
        resp.usage.model = self.cfg.model
        self.tracker.record(resp.usage)
        if use_cache:
            self.cache.set(namespace, key, {"text": resp.text, "stop_reason": resp.stop_reason})
        resp.parsed = _parse(schema, resp.text) if schema else None
        return resp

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

    def _get_openai_client(self) -> Any:
        import openai

        with self._lock:
            if self._client is None:
                settings = get_settings()
                env = self.cfg.api_key_env or "OPENAI_API_KEY"
                key = settings.api_key_for_env(env)
                if not key:
                    raise LLMError(f"missing API key {env}")
                base_url = self.cfg.base_url or settings.base_url_for_env(self.cfg.base_url_env)
                self._client = openai.OpenAI(api_key=key, base_url=base_url, max_retries=4)
            return self._client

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
        import openai

        client = self._get_openai_client()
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
            parts: list[dict[str, Any]] = []
            for p in m.parts:
                if isinstance(p, TextPart):
                    parts.append({"type": "text", "text": p.text})
                else:
                    b64 = base64.standard_b64encode(p.png_bytes).decode("ascii")
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{p.media_type};base64,{b64}"},
                        }
                    )
            oa_msgs.append({"role": m.role, "content": parts})
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": oa_msgs,
            self.cfg.max_tokens_param: max_tokens,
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
        try:
            resp = client.chat.completions.create(**kwargs)
        except openai.APIStatusError as e:
            raise LLMError(f"openai {e.status_code}: {e.message}") from e
        except openai.APIConnectionError as e:
            raise LLMError(f"openai connection error: {e}") from e
        choice = resp.choices[0]
        text = _content_text(choice.message.content)
        u = resp.usage
        cached = 0
        if u is not None and getattr(u, "prompt_tokens_details", None) is not None:
            cached = int(getattr(u.prompt_tokens_details, "cached_tokens", 0) or 0)
        usage = Usage(
            input_tokens=int(u.prompt_tokens or 0) if u else 0,
            output_tokens=int(u.completion_tokens or 0) if u else 0,
            cache_read_tokens=cached,
        )
        return LLMResponse(text=text, usage=usage, stop_reason=choice.finish_reason)


# ---------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------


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
    return _tighten(schema.model_json_schema())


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
    with _clients_lock:
        if key not in _clients:
            _clients[key] = LLMClient(cfg, prompt_version=prompt_version)
        return _clients[key]


def reset_llm_clients() -> None:
    with _clients_lock:
        _clients.clear()

"""Verify the configured model ids against each provider's model-list endpoint and probe them.

``docrag check-models`` is the one command to run after putting API keys in ``.env``:

1. one ``GET /models`` call per distinct ``openai_compatible`` endpoint: is every configured
   model id listed, and (where the endpoint reports capabilities, as Mistral does) does it
   accept images?
2. per distinct configured model, one text call and one image call through the normal
   :class:`~docrag.generate.llm.LLMClient` path with a JSON schema, i.e. exactly what the
   pipeline relies on (structured output, image input, token-limit parameter naming).

The total number of real API calls is capped by ``max_calls``. Endpoints whose key is not set
are reported and skipped; key values are never printed.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from docrag.config import LLMModelConfig, PipelineConfig, get_settings
from docrag.generate.llm import ImagePart, LLMClient, Message
from docrag.generate.prompts import get_prompt
from docrag.utils.logging import get_logger

log = get_logger(__name__)


class TextProbe(BaseModel):
    ok: bool
    word: str


TEXT_PROBE_PROMPT = 'Return JSON {"ok": true, "word": "docrag"}.'
PROBE_BARS = (("A", 10), ("B", 20), ("C", 30))


@dataclass
class ModelReport:
    roles: list[str]
    cfg: LLMModelConfig
    key_set: bool = False
    listed: bool | None = None  # None = not checked
    vision: bool | None = None  # None = endpoint does not report it
    text_ok: bool | None = None
    image_ok: bool | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        return self.listed is False or self.text_ok is False or self.image_ok is False


@dataclass
class CheckResult:
    models: list[ModelReport]
    available: dict[str, list[dict[str, Any]]]  # endpoint label -> [{"id", "vision"}]
    calls_made: int = 0

    @property
    def ok(self) -> bool:
        return not any(m.failed for m in self.models)


def _endpoint(cfg: LLMModelConfig) -> tuple[str, str]:
    settings = get_settings()
    base_url = cfg.base_url or settings.base_url_for_env(cfg.base_url_env) or ""
    return (cfg.api_key_env or "OPENAI_API_KEY", base_url)


def distinct_models(cfg: PipelineConfig) -> list[ModelReport]:
    """One report per distinct (endpoint, model id); roles sharing a model are grouped."""
    out: dict[tuple[str, str, str, str], ModelReport] = {}
    for role in cfg.models.llm_keys():
        m = cfg.models.llm(role)
        key = (m.provider, *_endpoint(m), m.model)
        if key in out:
            out[key].roles.append(role)
        else:
            out[key] = ModelReport(roles=[role], cfg=m)
    return list(out.values())


def _norm_id(model_id: str) -> str:
    return model_id.removeprefix("models/")


def _model_entry(obj: Any) -> dict[str, Any]:
    data = obj if isinstance(obj, dict) else obj.model_dump()
    caps = data.get("capabilities") or {}
    vision = caps.get("vision") if isinstance(caps, dict) else None
    return {"id": _norm_id(str(data.get("id", ""))), "vision": vision}


def _redact(text: str) -> str:
    settings = get_settings()
    for name in ("mistral_api_key", "gemini_api_key", "openai_api_key", "anthropic_api_key"):
        secret = getattr(settings, name, None)
        if secret:
            text = text.replace(secret, "***")
    return text


def probe_image_png() -> bytes:
    """A tiny synthetic bar chart (A=10, B=20, C=30) for the image probe."""
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (360, 240), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((10, 8), "Units sold by product", fill=(0, 0, 0))
    for i, (label, value) in enumerate(PROBE_BARS):
        x0 = 50 + i * 100
        d.rectangle((x0, 200 - value * 5, x0 + 60, 200), fill=(42, 120, 214))
        d.text((x0 + 22, 205), label, fill=(0, 0, 0))
        d.text((x0 + 20, 185 - value * 5), str(value), fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


PROBE_CONTEXT = (
    "[element_id=PROBE_2025:p3:table0] (doc PROBE_2025, page 3, table)\n"
    "| Segment | 2025 | 2024 |\n|---|---|---|\n| Cloud | 1,200 | 1,000 |\n"
    "| Devices | 800 | 900 |\n"
)


def text_probe(
    cfg: PipelineConfig, roles: list[str]
) -> tuple[str, list[Message], str | None, type[BaseModel], int | None]:
    """The text call a model's most demanding role really makes, at that role's token budget:
    the question generator's nested schema, or a real answer prompt under
    ``generation.max_output_tokens`` (so a reasoning model that thinks past the cap shows up as
    "cut off"); otherwise a minimal JSON probe."""
    from docrag.eval.generate_candidates import Proposals
    from docrag.generate.answerer import AnswerSchema

    version = cfg.generation.prompt_version
    if cfg.eval.question_generator in roles:
        prompt = (
            "Propose 1 question/answer pair of category 'table_lookup' about this table. "
            'Return JSON: {"items": [ ... ]}.\n\n' + PROBE_CONTEXT
        )
        return (
            "question-generator schema",
            [Message.user(prompt)],
            get_prompt(version, "qgen_system"),
            Proposals,
            None,
        )
    # The answerer, plus every role no stage uses: those exist only to be swapped in as the
    # answerer by an ablation arm (the generator arm).
    stage_roles = {
        cfg.ingest.chart_vlm,
        cfg.ingest.table_summarizer,
        cfg.retrieval.transform_model,
        cfg.eval.judge,
        cfg.eval.question_generator,
    }
    answering = {cfg.generation.model} | (set(cfg.models.llm_keys()) - stage_roles)
    if answering & set(roles):
        question = "By how much did Cloud revenue grow from 2024 to 2025, in percent?"
        return (
            "answer prompt",
            [
                Message.user(
                    get_prompt(version, "answer_user").format(
                        question=question, context=PROBE_CONTEXT
                    )
                )
            ],
            get_prompt(version, "answer_system"),
            AnswerSchema,
            cfg.generation.max_output_tokens,
        )
    return ("minimal JSON", [Message.user(TEXT_PROBE_PROMPT)], None, TextProbe, None)


def check_models(
    cfg: PipelineConfig, probe: bool = True, max_calls: int = 10, client_factory: Any = None
) -> CheckResult:
    """Run the checks. ``client_factory(model_cfg) -> LLMClient`` is a testing seam."""
    from docrag.ingest.figures import FigureExtraction

    settings = get_settings()
    make = client_factory or (lambda m: LLMClient(m, prompt_version=cfg.ingest.prompt_version))
    reports = distinct_models(cfg)
    result = CheckResult(models=reports, available={})
    listed_by_endpoint: dict[tuple[str, str], dict[str, dict[str, Any]] | None] = {}

    def budget_left() -> bool:
        return result.calls_made < max_calls

    for rep in reports:
        m = rep.cfg
        if m.provider != "openai_compatible":
            rep.notes.append(f"provider {m.provider}: not checked (openai_compatible only)")
            continue
        env, base_url = _endpoint(m)
        rep.key_set = bool(settings.api_key_for_env(env))
        if not rep.key_set:
            rep.notes.append(f"{env} is not set: skipped")
            continue
        ep = (env, base_url)
        if ep not in listed_by_endpoint:
            if not budget_left():
                rep.notes.append("call budget exhausted before the model list")
                listed_by_endpoint[ep] = None
            else:
                result.calls_made += 1
                try:
                    entries = [_model_entry(o) for o in make(m).list_models()]
                    listed_by_endpoint[ep] = {e["id"]: e for e in entries}
                    result.available[f"{env} @ {base_url}"] = sorted(entries, key=lambda e: e["id"])
                except Exception as e:
                    listed_by_endpoint[ep] = None
                    rep.notes.append(_redact(f"model list failed: {type(e).__name__}: {e}"))
        listed = listed_by_endpoint[ep]
        if listed is not None:
            entry = listed.get(_norm_id(m.model))
            rep.listed = entry is not None
            rep.vision = entry["vision"] if entry else None
            if entry is None:
                rep.notes.append("model id not in the provider's list: replace it in the config")
            elif entry["vision"] is False and m.supports_images:
                rep.notes.append("provider reports NO vision support but the role needs images")

    if probe:
        png = probe_image_png()
        for rep in reports:
            if not rep.key_set or rep.listed is False:
                continue
            client = make(rep.cfg)
            if budget_left():
                result.calls_made += 1
                try:
                    what, messages, system, schema, max_tokens = text_probe(cfg, rep.roles)
                    r = client.complete(
                        messages,
                        system=system,
                        schema=schema,
                        max_tokens=max_tokens,
                        namespace="check",
                        use_cache=False,
                    )
                    cut_off = r.stop_reason == "length"
                    rep.text_ok = r.parsed is not None and not cut_off
                    rep.notes.append(
                        f"text ({what}): {r.usage.input_tokens} in / {r.usage.output_tokens} out "
                        f"tokens, stop {r.stop_reason}" + (" = CUT OFF" if cut_off else "")
                    )
                except Exception as e:
                    rep.text_ok = False
                    rep.notes.append(_redact(f"text probe failed: {type(e).__name__}: {e}"))
            if rep.cfg.supports_images and budget_left():
                result.calls_made += 1
                try:
                    r = client.complete(
                        [
                            Message.user(
                                ImagePart(png),
                                get_prompt(cfg.ingest.prompt_version, "chart_user").format(
                                    caption_hint=""
                                ),
                            )
                        ],
                        system=get_prompt(cfg.ingest.prompt_version, "chart_system"),
                        schema=FigureExtraction,
                        namespace="check",
                        use_cache=False,
                    )
                    flat = " ".join(c for row in r.parsed.data_table for c in row)
                    read = [str(v) for _, v in PROBE_BARS if str(v) in flat]
                    rep.image_ok = len(read) == len(PROBE_BARS)
                    rep.notes.append(
                        f"image: read {len(read)}/{len(PROBE_BARS)} bar values, "
                        f"{r.usage.input_tokens} in / {r.usage.output_tokens} out tokens"
                    )
                except Exception as e:
                    rep.image_ok = False
                    rep.notes.append(_redact(f"image probe failed: {type(e).__name__}: {e}"))
    return result

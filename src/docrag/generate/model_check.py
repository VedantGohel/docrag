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
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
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
    served: bool = False  # at least one probe got a reply from the provider
    refusals: list[int] = field(default_factory=list)  # HTTP statuses of refused probes
    verdict: str | None = None  # billable providers only, see assign_verdicts()
    action: str | None = None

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


VERDICT_USABLE = "usable on free mode"
VERDICT_PAID = "usable (paid plan)"  # limits.paid: billed at the configured prices
VERDICT_BILLING = "billing required (402/403)"
VERDICT_NOT_FOUND = "model id not found"
VERDICT_UNDETERMINED = "undetermined"
REFUSED_FOR_BILLING = {402, 403}


def _status_of(e: Exception) -> int | None:
    """HTTP status behind a failed probe (429 for a quota stop the limiter recognised)."""
    from docrag.utils.usage import BillingStop, QuotaExhausted, RateLimitStop

    if isinstance(e, BillingStop):
        return e.status_code
    if isinstance(e, QuotaExhausted | RateLimitStop):
        return 429
    code = getattr(e, "status_code", None)
    return code if isinstance(code, int) else None


def _similar_ids(model_id: str, available: list[str], limit: int = 6) -> list[str]:
    stem = re.match(r"[a-z]+(?:-[a-z]+)?", model_id.lower())
    prefix = stem.group(0) if stem else model_id
    hits = [m for m in available if m.lower().startswith(prefix)]
    return sorted(hits)[:limit]


def assign_verdicts(result: CheckResult) -> None:
    """For models on a billable provider (``limits.billing_stop_status_codes`` set), say whether
    the key can use them without billing, and exactly what to change in configs/base.yaml."""
    for rep in result.models:
        lim = rep.cfg.limits
        if not lim.billing_stop_status_codes or not rep.key_set:
            continue
        roles = ", ".join(sorted(rep.roles))
        codes = sorted({c for c in rep.refusals if c is not None})
        billing = [
            c
            for c in codes
            if c in REFUSED_FOR_BILLING | set(lim.billing_stop_status_codes) | {429}
        ]
        if rep.listed is False:
            ids = [e["id"] for entries in result.available.values() for e in entries]
            similar = _similar_ids(rep.cfg.model, ids)
            rep.verdict = VERDICT_NOT_FOUND
            rep.action = (
                f"In configs/base.yaml, change `model: {rep.cfg.model}` for {roles} to an id "
                "the provider lists"
                + (f" (similar: {', '.join(similar)})" if similar else "")
                + ", then run `uv run docrag check-models` again."
            )
        elif billing and lim.paid:
            rep.verdict = VERDICT_BILLING
            rep.action = (
                f"The provider refused {rep.cfg.model} on this key (HTTP "
                f"{'/'.join(map(str, billing))}): the paid plan is not active or its credit is "
                "used up. Check billing in the provider console (prepaid balance), then run "
                "`uv run docrag clear-stops` and `uv run docrag check-models` again."
            )
        elif billing:
            rep.verdict = VERDICT_BILLING
            rep.action = (
                f"The provider refused {rep.cfg.model} on this key (HTTP "
                f"{'/'.join(map(str, billing))}): the plan does not include it. Either enable "
                "billing in the provider console and keep the list prices in configs/base.yaml "
                f"for {roles} (set DOCRAG_SPEND_CEILING_USD to the most you will spend; "
                "results/tables/quota_plan.md has the upper bound), or replace these roles with "
                "a provider whose free tier includes API access (the answerer's family must stay "
                "different from the question generator's and the judge's). If you enable billing, "
                "run `uv run docrag clear-stops` first in case this check recorded a quota stop."
            )
        elif rep.served and lim.paid:
            rep.verdict = VERDICT_PAID
            rep.action = (
                f"Nothing to change: {roles} are billed at the configured prices "
                f"({rep.cfg.input_price_per_m} / {rep.cfg.output_price_per_m} USD per 1M tokens "
                "in / out, plus any dated price_changes), metered against "
                "DOCRAG_SPEND_CEILING_USD and the family ceiling."
            )
            if rep.text_ok is False:
                rep.action += " The probe reply itself was unusable: see the notes."
        elif rep.served:
            rep.verdict = VERDICT_USABLE
            prices = (rep.cfg.input_price_per_m, rep.cfg.output_price_per_m)
            rep.action = (
                f"In configs/base.yaml set `input_price_per_m: 0.0` and `output_price_per_m: 0.0` "
                f"for {roles} (now {prices[0]} / {prices[1]}, the list prices), then run "
                "`uv run docrag quota-plan`."
                if any(prices)
                else "Nothing to change: the prices are already 0."
            )
            if rep.text_ok is False:
                rep.action += " The probe reply itself was unusable: see the notes."
        else:
            rep.verdict = VERDICT_UNDETERMINED
            rep.action = "No probe got through; see the notes, fix the cause and run it again."


def save_check_result(result: CheckResult, path: Path) -> Path:
    """What ``docrag next`` reads: per model, the outcome of the last check (no key values)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "model": m.cfg.model,
            "roles": sorted(m.roles),
            "key_set": m.key_set,
            "listed": m.listed,
            "text_ok": m.text_ok,
            "image_ok": m.image_ok,
            "verdict": m.verdict,
            "action": m.action,
        }
        for m in result.models
    ]
    path.write_text(
        json.dumps({"checked_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": rows}, indent=2),
        encoding="utf-8",
    )
    return path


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
    factory = client_factory or (lambda m: LLMClient(m, prompt_version=cfg.ingest.prompt_version))

    def make(m: LLMModelConfig) -> LLMClient:
        # A check reports, it does not wait: no 429 retries, so the call cap is the number of
        # real requests. Each model is probed on its own: a refusal of one model must not stop
        # the probes of the others (as the shared provider gate of a run would).
        limits = m.limits.model_copy(
            update={"max_retries": 0, "concurrency_group": f"check/{m.usage_key}"}
        )
        return factory(m.model_copy(update={"limits": limits}))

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
                    status = _status_of(e)
                    if status is not None:
                        rep.refusals.append(status)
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
                    rep.served = True
                    cut_off = r.stop_reason == "length"
                    rep.text_ok = r.parsed is not None and not cut_off
                    rep.notes.append(
                        f"text ({what}): {r.usage.input_tokens} in / {r.usage.output_tokens} out "
                        f"tokens, stop {r.stop_reason}" + (" = CUT OFF" if cut_off else "")
                    )
                    headers = getattr(client, "rate_limit_headers", None) or {}
                    if headers:
                        rep.notes.append(
                            "rate-limit headers: "
                            + ", ".join(f"{k}={v}" for k, v in headers.items())
                        )
                except Exception as e:
                    rep.text_ok = False
                    status = _status_of(e)
                    if status is not None:
                        rep.refusals.append(status)
                    rep.notes.append(_redact(f"text probe failed: {type(e).__name__}: {e}"))
            refused = any(c in REFUSED_FOR_BILLING or c == 429 for c in rep.refusals)
            if rep.cfg.supports_images and budget_left() and not refused:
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
                    rep.served = True
                    flat = " ".join(c for row in r.parsed.data_table for c in row)
                    read = [str(v) for _, v in PROBE_BARS if str(v) in flat]
                    rep.image_ok = len(read) == len(PROBE_BARS)
                    rep.notes.append(
                        f"image: read {len(read)}/{len(PROBE_BARS)} bar values, "
                        f"{r.usage.input_tokens} in / {r.usage.output_tokens} out tokens"
                    )
                except Exception as e:
                    rep.image_ok = False
                    status = _status_of(e)
                    if status is not None:
                        rep.refusals.append(status)
                    rep.notes.append(_redact(f"image probe failed: {type(e).__name__}: {e}"))
    assign_verdicts(result)
    return result

"""Free model stack: role wiring, family rules, config-driven request shaping, check-models."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import BaseModel
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import (
    DEFAULT_BASE_CONFIG,
    PAID_BASE_CONFIG,
    LLMModelConfig,
    ablation_factor,
    arm_factor,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.eval.generate_candidates import generate_candidates
from docrag.eval.runner import run_ablations, run_eval
from docrag.generate.llm import ImagePart, LLMClient, LLMError, Message, get_llm
from docrag.generate.model_check import check_models, distinct_models, probe_image_png
from docrag.schemas import ParsedDocument
from tests.fakes import FakeOpenAI, default_reply

MISTRAL_ROLES = ("answerer", "table_llm", "transform_llm", "generator_alt")
GOOGLE_ROLES = ("chart_vlm", "question_generator", "judge")


class Out(BaseModel):
    answer: str
    citations: list[str]
    refused: bool


def _png(w: int = 64, h: int = 48) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


def _client(
    cfg: LLMModelConfig, fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> LLMClient:
    from docrag.utils.cache import ContentCache

    client = LLMClient(cfg, cache=ContentCache(directory=tmp_path / "llm-cache"))
    monkeypatch.setattr(client, "_get_openai_client", lambda: fake)
    return client


# ---------------------------------------------------------------------------------------
# Role wiring and base configs
# ---------------------------------------------------------------------------------------


def test_free_stack_routes_every_role_through_openai_compatible() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    assert set(cfg.models.llm_keys()) == set(MISTRAL_ROLES) | set(GOOGLE_ROLES)
    for role in MISTRAL_ROLES:
        m = cfg.models.llm(role)
        assert (m.provider, m.family, m.api_key_env) == (
            "openai_compatible",
            "mistral",
            "MISTRAL_API_KEY",
        )
        assert m.base_url == "https://api.mistral.ai/v1"
        assert m.max_tokens_param == "max_tokens" and m.supports_images
    for role in GOOGLE_ROLES:
        m = cfg.models.llm(role)
        assert (m.provider, m.family, m.api_key_env) == (
            "openai_compatible",
            "google",
            "GEMINI_API_KEY",
        )
        assert m.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
        assert m.supports_images
    # one model per provider tier; the generator arm is a different (larger) Mistral model
    assert len({cfg.models.llm(r).model for r in ("answerer", "table_llm", "transform_llm")}) == 1
    assert cfg.models.llm("generator_alt").model != cfg.models.llm("answerer").model
    # chart reading uses the strongest Flash; question generation and judging use Flash-Lite
    assert len({cfg.models.llm(r).model for r in GOOGLE_ROLES}) == 2
    assert cfg.models.llm("judge").model == cfg.models.llm("question_generator").model
    # Gemini runs on the paid tier (prepaid) and Mistral bills at list prices: both metered
    assert all(cfg.models.llm(r).input_price_per_m > 0.0 for r in GOOGLE_ROLES)
    assert all(cfg.models.llm(r).input_price_per_m > 0.0 for r in MISTRAL_ROLES)


def test_paid_base_keeps_the_original_stack() -> None:
    cfg = load_config(PAID_BASE_CONFIG)
    assert cfg.models.llm("answerer").provider == "anthropic"
    assert cfg.models.llm("answerer").model == "claude-haiku-4-5"
    assert cfg.models.llm("question_generator").model == "gpt-5-mini"
    assert cfg.models.llm("question_generator").max_tokens_param == "max_completion_tokens"
    assert cfg.models.llm("answerer").input_price_per_m == 1.0


@pytest.mark.parametrize("base", [DEFAULT_BASE_CONFIG, PAID_BASE_CONFIG], ids=["free", "paid"])
def test_every_arm_resolves_against_both_bases(base: Path) -> None:
    base_cfg = load_config(base)
    seen: set[str] = set()
    for f in list_ablation_files():
        arm = load_config(base, [f])
        if arm.run.arm_kind == "baseline":
            continue
        assert arm_factor(base, base_cfg, arm)  # against run.reference if set
        assert arm.run_hash() not in seen
        seen.add(arm.run_hash())
    alt = load_config(base, [f for f in list_ablation_files() if f.stem == "generator_alt"])
    assert ablation_factor(base_cfg, alt) == "generator"
    assert alt.answerer_model.model == base_cfg.models.llm("generator_alt").model


def test_both_bases_share_the_layout_signature() -> None:
    free, paid = load_config(DEFAULT_BASE_CONFIG), load_config(PAID_BASE_CONFIG)
    assert free.layout_signature() == paid.layout_signature()  # the 10 h parse is shared
    assert free.parse_signature() != paid.parse_signature()  # enrichment is per model


# ---------------------------------------------------------------------------------------
# Family rules
# ---------------------------------------------------------------------------------------


def test_judge_family_must_differ_from_answerer() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    cfg.assert_judge_differs_from_answerer()
    cfg.assert_eval_families()
    for arm in list_ablation_files():  # incl. the generator arm (answerer -> generator_alt)
        load_config(DEFAULT_BASE_CONFIG, [arm]).assert_eval_families()
    bad = load_config(DEFAULT_BASE_CONFIG, inline={"eval.judge": "answerer"})
    with pytest.raises(ValueError, match="Self-judging"):
        bad.assert_judge_differs_from_answerer()
    same_family = load_config(DEFAULT_BASE_CONFIG, inline={"eval.judge": "generator_alt"})
    with pytest.raises(ValueError, match="Self-judging"):
        same_family.assert_eval_families()
    with pytest.raises(ValueError, match="Circular eval"):
        load_config(
            DEFAULT_BASE_CONFIG, inline={"eval.question_generator": "transform_llm"}
        ).assert_eval_families()


def test_paid_base_fails_the_judge_rule_until_its_judge_is_changed() -> None:
    paid = load_config(PAID_BASE_CONFIG)
    paid.assert_generator_differs_from_answerer()
    with pytest.raises(ValueError, match="Self-judging"):
        paid.assert_judge_differs_from_answerer()
    # one-line remedy: judge with the non-Anthropic model that base_paid already defines
    load_config(
        PAID_BASE_CONFIG, inline={"eval.judge": "question_generator"}
    ).assert_eval_families()


def test_family_rules_are_enforced_at_the_start_of_each_eval_stage(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    bad = load_config(DEFAULT_BASE_CONFIG, inline={"eval.judge": "answerer"})
    # run: raises before the (missing) indexes or goldset are touched
    with pytest.raises(ValueError, match="Self-judging"):
        run_eval(bad, stub=True, goldset=[])
    # eval-candidates
    with pytest.raises(ValueError, match="Self-judging"):
        generate_candidates(
            bad, n_candidates=2, out_path=tmp_path / "c.jsonl", stub=True, parsed_docs=[parsed_doc]
        )
    # ablate: every arm is checked before the goldset is even loaded (none exists here)
    with pytest.raises(ValueError, match="Self-judging"):
        run_ablations(PAID_BASE_CONFIG, stub=True, dry_run=True)
    # judge-validate
    result = CliRunner().invoke(app, ["judge-validate", "--base", str(PAID_BASE_CONFIG)])
    assert result.exit_code != 0
    assert isinstance(result.exception, ValueError) and "Self-judging" in str(result.exception)


# ---------------------------------------------------------------------------------------
# Request shaping from config fields (no branches on provider names)
# ---------------------------------------------------------------------------------------


def test_mistral_role_request_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("answerer")
    fake = FakeOpenAI()
    client = _client(cfg, fake, monkeypatch, tmp_path)
    ctx = "[element_id=AAPL_2024:p3:table1] (doc AAPL_2024, page 3, table)\nNet sales were $391,035 million.\n"
    resp = client.complete(
        [Message.user(ImagePart(_png()), ctx)], system="sys", schema=Out, temperature=0.0
    )
    assert isinstance(resp.parsed, Out) and resp.parsed.citations == ["AAPL_2024:p3:table1"]
    assert resp.usage.input_tokens == 100 and resp.usage.output_tokens == 20
    assert resp.usage.cost_usd == pytest.approx(100 * 0.15e-6 + 20 * 0.60e-6)  # list prices
    (req,) = fake.requests
    assert req["model"] == cfg.model
    assert req["max_tokens"] == cfg.max_tokens and "max_completion_tokens" not in req
    assert req["temperature"] == 0.0
    assert req["reasoning_effort"] == "none"  # Small 4: "none" or "high" only
    assert req["response_format"]["type"] == "json_schema"
    assert req["response_format"]["json_schema"]["schema"]["properties"].keys() >= {"answer"}
    assert req["messages"][0] == {"role": "system", "content": "sys"}
    image, text = req["messages"][1]["content"]
    assert image["type"] == "image_url"
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
    assert text == {"type": "text", "text": ctx}


def test_gemini_role_request_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("judge")
    fake = FakeOpenAI()
    client = _client(cfg, fake, monkeypatch, tmp_path)
    client.complete([Message.user("grade this")], schema=Out, temperature=0.0)
    (req,) = fake.requests
    assert "temperature" not in req  # temperature_supported: false
    assert "reasoning_effort" not in req  # keep the model's default thinking level (minimal)
    assert req["max_tokens"] == cfg.max_tokens + cfg.reasoning_reserve_tokens
    assert req["response_format"]["type"] == "json_schema"


def test_default_token_param_is_unchanged_for_the_paid_question_generator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(PAID_BASE_CONFIG).models.llm("question_generator")
    fake = FakeOpenAI()
    _client(cfg, fake, monkeypatch, tmp_path).complete([Message.user("hi")], temperature=0.3)
    (req,) = fake.requests
    assert req["max_completion_tokens"] == 4096 and "max_tokens" not in req
    assert "temperature" not in req and "response_format" not in req


@pytest.mark.parametrize("mode", ["json_object", "prompt"])
def test_structured_output_fallback_modes(
    mode: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = (
        load_config(DEFAULT_BASE_CONFIG)
        .models.llm("judge")
        .model_copy(update={"structured_output": mode})
    )
    reply = '```json\n{"answer": "42", "citations": [], "refused": false}\n```'
    fake = FakeOpenAI(reply=lambda kw: reply)
    resp = _client(cfg, fake, monkeypatch, tmp_path).complete(
        [Message.user("q")], system="Be strict.", schema=Out
    )
    assert resp.parsed == Out(answer="42", citations=[], refused=False)  # validated locally
    (req,) = fake.requests
    if mode == "json_object":
        assert req["response_format"] == {"type": "json_object"}
    else:
        assert "response_format" not in req
    system = req["messages"][0]["content"]
    assert system.startswith("Be strict.") and "JSON Schema" in system and '"citations"' in system


def test_structured_output_mode_is_part_of_the_cache_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = load_config(DEFAULT_BASE_CONFIG).models.llm("judge")
    fake = FakeOpenAI()
    a = _client(base, fake, monkeypatch, tmp_path)
    a.complete([Message.user("q")], schema=Out)
    a.complete([Message.user("q")], schema=Out)
    assert len(fake.requests) == 1  # second call served from the content cache
    b = _client(
        base.model_copy(update={"structured_output": "json_object"}), fake, monkeypatch, tmp_path
    )
    monkeypatch.setattr(
        fake, "_reply", lambda kw: '{"answer": "", "citations": [], "refused": true}'
    )
    b.complete([Message.user("q")], schema=Out)
    assert len(fake.requests) == 2


def test_chunked_message_content_keeps_only_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("transform_llm")
    chunks = [
        {"type": "thinking", "thinking": [{"type": "text", "text": "let me think"}]},
        {"type": "text", "text": "net sales "},
        {"type": "text", "text": "fiscal 2024"},
    ]
    fake = FakeOpenAI(reply=lambda kw: chunks)
    resp = _client(cfg, fake, monkeypatch, tmp_path).complete([Message.user("rewrite")])
    assert resp.text == "net sales fiscal 2024"


def test_image_limits_come_from_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base = load_config(DEFAULT_BASE_CONFIG).models.llm("answerer")
    fake = FakeOpenAI()
    # downscale to image_max_side
    client = _client(base.model_copy(update={"image_max_side": 100}), fake, monkeypatch, tmp_path)
    client.complete([Message.user(ImagePart(_png(400, 200)), "what is this")])
    url = fake.requests[0]["messages"][0]["content"][0]["image_url"]["url"]
    sent = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert sent.size == (100, 50)
    # too many images: an error, never a silent drop
    client = _client(base.model_copy(update={"max_images": 2}), fake, monkeypatch, tmp_path)
    with pytest.raises(LLMError, match="max_images=2"):
        client.complete([Message.user(*[ImagePart(_png()) for _ in range(3)], "compare")])
    # oversized image
    client = _client(base.model_copy(update={"max_image_bytes": 1024}), fake, monkeypatch, tmp_path)
    noisy = io.BytesIO()
    Image.effect_noise((256, 256), 80).convert("RGB").save(noisy, format="PNG")
    with pytest.raises(LLMError, match="max_image_bytes=1024"):
        client.complete([Message.user(ImagePart(noisy.getvalue()), "x")])
    # a text-only role refuses images
    client = _client(
        base.model_copy(update={"supports_images": False}), fake, monkeypatch, tmp_path
    )
    with pytest.raises(LLMError, match="supports_images=false"):
        client.complete([Message.user(ImagePart(_png()), "x")])
    assert len(fake.requests) == 1  # none of the refused requests reached the provider


def test_missing_key_is_an_error_not_a_fallback() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("answerer")
    with pytest.raises(LLMError, match="missing API key MISTRAL_API_KEY"):
        LLMClient(cfg).complete([Message.user("hi")], use_cache=False)


def test_roles_sharing_a_model_get_their_own_client() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    answerer = get_llm(cfg.models.llm("answerer"))
    tables = get_llm(cfg.models.llm("table_llm"))
    assert answerer.cfg.model == tables.cfg.model
    assert answerer is not tables
    assert (answerer.cfg.max_tokens, tables.cfg.max_tokens) == (1024, 300)
    assert get_llm(cfg.models.llm("answerer")) is answerer


# ---------------------------------------------------------------------------------------
# check-models
# ---------------------------------------------------------------------------------------


def test_check_models_without_keys_makes_no_calls() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    result = check_models(cfg, probe=True, max_calls=10)
    assert result.calls_made == 0
    assert len(result.models) == 4  # mistral small + large, gemini flash + flash-lite
    assert all(not m.key_set and m.listed is None and m.text_ok is None for m in result.models)
    assert all("is not set" in m.notes[0] for m in result.models)
    assert result.ok


def test_check_models_lists_then_probes_within_the_call_cap(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    get_settings.cache_clear()
    cfg = load_config(DEFAULT_BASE_CONFIG)
    small = cfg.models.llm("answerer").model
    gemini = cfg.models.llm("judge").model

    def reply(kw: dict[str, Any]) -> str:
        data = json.loads(default_reply(kw))
        if "data_table" in data:  # image probe: read the three bars
            data["data_table"] = [["product", "units"], ["A", "10"], ["B", "20"], ["C", "30"]]
        if "ok" in data:
            data["ok"] = True
        return json.dumps(data)

    fakes = {
        "MISTRAL_API_KEY": FakeOpenAI(
            reply, models=[{"id": small, "capabilities": {"vision": True}}, {"id": "other"}]
        ),
        "GEMINI_API_KEY": FakeOpenAI(reply, models=[{"id": f"models/{gemini}"}]),
    }

    def factory(model_cfg: LLMModelConfig) -> LLMClient:
        return _client(model_cfg, fakes[model_cfg.api_key_env or ""], monkeypatch, tmp_path)

    result = check_models(cfg, probe=True, max_calls=10, client_factory=factory)
    by_model = {m.cfg.model: m for m in result.models}
    assert by_model[small].listed and by_model[small].vision is True
    assert by_model[small].text_ok and by_model[small].image_ok
    assert sorted(by_model[small].roles) == ["answerer", "table_llm", "transform_llm"]
    assert by_model[gemini].listed and by_model[gemini].vision is None  # "models/" prefix handled
    assert by_model[gemini].text_ok and by_model[gemini].image_ok
    large = by_model[cfg.models.llm("generator_alt").model]
    assert large.listed is False and large.text_ok is None  # unlisted id: flagged, not probed
    assert not result.ok
    assert sum(f.list_calls for f in fakes.values()) == 2  # one list call per endpoint
    assert result.calls_made == 2 + 2 + 2 <= 10
    assert "test-mistral-key" not in json.dumps([m.notes for m in result.models])
    # the cap is hard: with 3 calls only the two lists and one probe happen
    for f in fakes.values():
        f.requests.clear()
    capped = check_models(cfg, probe=True, max_calls=3, client_factory=factory)
    assert capped.calls_made == 3
    assert sum(len(f.requests) for f in fakes.values()) == 1


def test_distinct_models_and_probe_image() -> None:
    reports = distinct_models(load_config(PAID_BASE_CONFIG))
    assert {r.cfg.model for r in reports} == {"claude-haiku-4-5", "claude-sonnet-5", "gpt-5-mini"}
    img = Image.open(io.BytesIO(probe_image_png()))
    assert img.size == (360, 240)

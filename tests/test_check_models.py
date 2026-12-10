"""`docrag check-models` verdicts for billable providers: usable on the paid plan (Mistral
pay-as-you-go, Gemini prepaid), usable on free mode, billing required, or model id not found,
each with the exact change to make."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import (
    DEFAULT_BASE_CONFIG,
    LLMModelConfig,
    PipelineConfig,
    get_settings,
    load_config,
)
from docrag.generate.llm import LLMClient
from docrag.generate.model_check import (
    VERDICT_BILLING,
    VERDICT_NOT_FOUND,
    VERDICT_PAID,
    VERDICT_USABLE,
    check_models,
    save_check_result,
)
from docrag.utils.cache import ContentCache
from docrag.utils.usage import UsageStore, default_store_path, get_usage_store
from tests.fakes import FakeOpenAI, default_reply, rate_limit_error


def _status_error(status: int, message: str) -> Exception:
    body = {"object": "error", "message": message, "type": "error", "code": str(status)}
    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    response = httpx.Response(status, json=body, request=request)
    return openai.APIStatusError(message, response=response, body=body)


def _reply(kw: dict[str, Any]) -> str:
    data = json.loads(default_reply(kw))
    if "data_table" in data:
        data["data_table"] = [["product", "units"], ["A", "10"], ["B", "20"], ["C", "30"]]
    if "ok" in data:
        data["ok"] = True
    return json.dumps(data)


@pytest.fixture
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    get_settings.cache_clear()


MISTRAL_ROLES = ("answerer", "table_llm", "transform_llm", "generator_alt")


def _free_mistral() -> PipelineConfig:
    """The base config with the Mistral roles on a key without billing (limits.paid false)."""
    return load_config(
        DEFAULT_BASE_CONFIG, inline={f"models.{r}.limits.paid": False for r in MISTRAL_ROLES}
    )


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mistral_before: Any = None,
    listed: list[str] | None = None,
    cfg: PipelineConfig | None = None,
) -> tuple[Any, dict[str, FakeOpenAI]]:
    cfg = cfg or load_config(DEFAULT_BASE_CONFIG)
    small, large = cfg.models.llm("answerer").model, cfg.models.llm("generator_alt").model
    gemini = [cfg.models.llm("judge").model, cfg.models.llm("chart_vlm").model]
    fakes = {
        "MISTRAL_API_KEY": FakeOpenAI(
            _reply,
            models=[{"id": m} for m in (listed if listed is not None else [small, large])]
            + [{"id": "mistral-small-2506"}, {"id": "mistral-large-2512"}, {"id": "codestral-x"}],
            before=mistral_before,
        ),
        "GEMINI_API_KEY": FakeOpenAI(_reply, models=[{"id": f"models/{g}"} for g in gemini]),
    }
    seen_limits: list[int] = []

    def factory(m: LLMModelConfig) -> LLMClient:
        seen_limits.append(m.limits.max_retries)
        client = LLMClient(m, cache=ContentCache(directory=tmp_path / "c"))
        monkeypatch.setattr(client, "_get_openai_client", lambda: fakes[m.api_key_env or ""])
        return client

    result = check_models(cfg, probe=True, max_calls=10, client_factory=factory)
    assert seen_limits and set(seen_limits) == {0}  # checks never retry
    return result, fakes


def _by_model(result: Any) -> dict[str, Any]:
    return {m.cfg.model: m for m in result.models}


def test_paid_plan_served_means_nothing_to_change(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    assert all(cfg.models.llm(r).limits.paid for r in MISTRAL_ROLES)  # billing on (D40)
    result, _ = _run(monkeypatch, tmp_path)
    for rep_ in result.models:
        assert rep_.verdict == VERDICT_PAID and "Nothing to change" in rep_.action
    assert "0.15 / 0.6 USD" in _by_model(result)[cfg.models.llm("answerer").model].action
    assert result.calls_made <= 10


def test_free_mode_usable_says_to_set_prices_to_zero(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfg = _free_mistral()
    result, _ = _run(monkeypatch, tmp_path, cfg=cfg)
    reps = _by_model(result)
    small = reps[cfg.models.llm("answerer").model]
    assert small.verdict == VERDICT_USABLE
    assert "input_price_per_m: 0.0" in small.action and "output_price_per_m: 0.0" in small.action
    assert "answerer, table_llm, transform_llm" in small.action
    assert reps[cfg.models.llm("generator_alt").model].verdict == VERDICT_USABLE
    # Gemini is on the paid plan (limits.paid): billed at the configured prices, nothing to change
    for role in ("judge", "chart_vlm"):
        gem = reps[cfg.models.llm(role).model]
        assert gem.verdict == VERDICT_PAID and "Nothing to change" in gem.action
    assert result.calls_made <= 10


@pytest.mark.parametrize("status", [402, 403])
def test_refusal_means_billing_required(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, status: int
) -> None:
    def refuse(kwargs: dict[str, Any]) -> None:
        raise _status_error(status, "refused")

    result, fakes = _run(monkeypatch, tmp_path, mistral_before=refuse, cfg=_free_mistral())
    reps = _by_model(result)
    small = reps[load_config(DEFAULT_BASE_CONFIG).models.llm("answerer").model]
    assert small.verdict == VERDICT_BILLING and f"HTTP {status}" in small.action
    assert "enable billing" in small.action and "clear-stops" in small.action
    # after a refusal the image probe is skipped: one chat request per Mistral model
    assert len(fakes["MISTRAL_API_KEY"].requests) == 2


def test_refusal_on_the_paid_plan_means_credit_or_billing_lapsed(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def refuse(kwargs: dict[str, Any]) -> None:
        raise _status_error(402, "Out of credits. Top up your balance to restore access.")

    result, _ = _run(monkeypatch, tmp_path, mistral_before=refuse)
    small = _by_model(result)[load_config(DEFAULT_BASE_CONFIG).models.llm("answerer").model]
    assert small.verdict == VERDICT_BILLING and "HTTP 402" in small.action
    assert "credit is used up" in small.action and "clear-stops" in small.action


def test_free_mode_limit_zero_429_is_billing_required_and_never_retried(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: Any
) -> None:
    def limited(kwargs: dict[str, Any]) -> None:
        raise rate_limit_error(
            {
                "message": "Your Organization is on Free mode, where the main chat models have a limit of 0."
            }
        )

    result, fakes = _run(monkeypatch, tmp_path, mistral_before=limited)
    small = _by_model(result)[load_config(DEFAULT_BASE_CONFIG).models.llm("answerer").model]
    assert small.verdict == VERDICT_BILLING and "HTTP 429" in small.action
    assert fake_time.sleeps == [] and len(fakes["MISTRAL_API_KEY"].requests) == 2
    # the recorded stop can be cleared once billing is enabled
    assert get_usage_store().stops()
    result_cli = CliRunner().invoke(app, ["clear-stops"])
    assert result_cli.exit_code == 0, result_cli.output
    assert "removed" in result_cli.output
    assert UsageStore(default_store_path()).stops() == []


def test_unknown_model_id_suggests_listed_ids(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, _ = _run(monkeypatch, tmp_path, listed=[])
    cfg = load_config(DEFAULT_BASE_CONFIG)
    small = _by_model(result)[cfg.models.llm("answerer").model]
    assert small.verdict == VERDICT_NOT_FOUND
    assert f"`model: {cfg.models.llm('answerer').model}`" in small.action
    assert "mistral-small-2506" in small.action and "codestral" not in small.action
    large = _by_model(result)[cfg.models.llm("generator_alt").model]
    assert large.verdict == VERDICT_NOT_FOUND and "mistral-large-2512" in large.action


def test_result_file_holds_verdicts_and_no_keys(
    keys: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result, _ = _run(monkeypatch, tmp_path)
    path = save_check_result(result, tmp_path / "check_models.json")
    text = path.read_text(encoding="utf-8")
    assert "test-mistral-key" not in text and "test-gemini-key" not in text
    rows = {r["model"]: r for r in json.loads(text)["models"]}
    assert (
        rows[load_config(DEFAULT_BASE_CONFIG).models.llm("answerer").model]["verdict"]
        == VERDICT_PAID
    )


def test_env_example_caps_spend_globally_and_per_provider() -> None:
    from docrag.config import REPO_ROOT

    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "DOCRAG_SPEND_CEILING_USD=19\n" in text
    assert 'DOCRAG_SPEND_CEILING_BY_FAMILY_USD={"google": 11, "mistral": 8}\n' in text

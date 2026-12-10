"""Spend ledger with per-family ceilings, mergeable across machines; dated prices; a Gemini
prepaid balance at $0 (HTTP 402) is a clean stop."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import httpx
import openai
import pytest

from docrag.config import DEFAULT_BASE_CONFIG, LLMModelConfig, get_settings, load_config
from docrag.generate.llm import LLMClient, Message
from docrag.schemas import Usage
from docrag.status import render_status, spend_status
from docrag.utils.cache import ContentCache
from docrag.utils.cost import SpendCeilingExceeded, SpendTracker, price, prices_on
from docrag.utils.logging import get_console
from docrag.utils.usage import BillingStop
from tests.fakes import FakeOpenAI


def test_family_ceiling_stops_inside_the_total(tmp_path: Path) -> None:
    tr = SpendTracker(
        tmp_path, ceiling_usd=15, family_ceilings_usd={"google": 1.0}, origin="laptop"
    )
    tr.record(Usage(cost_usd=0.6), family="google")
    tr.record(Usage(cost_usd=2.0), family="mistral")
    assert tr.by_family() == pytest.approx({"google": 0.6, "mistral": 2.0})
    assert tr.total_usd == pytest.approx(2.6) and tr.total_calls == 2
    with pytest.raises(SpendCeilingExceeded, match="google ceiling"):
        tr.record(Usage(cost_usd=0.5), family="google")
    tr.check_projection(1.0, by_family={"mistral": 1.0})
    with pytest.raises(SpendCeilingExceeded, match="google ceiling"):
        tr.check_projection(0.1, by_family={"google": 0.1})
    tr.close()


def test_ledgers_from_two_machines_merge_into_one_budget(tmp_path: Path) -> None:
    laptop = SpendTracker(
        tmp_path / "laptop", ceiling_usd=15, family_ceilings_usd={}, origin="local"
    )
    kaggle = SpendTracker(
        tmp_path / "kaggle", ceiling_usd=15, family_ceilings_usd={}, origin="kaggle-E-1"
    )
    laptop.record(Usage(cost_usd=0.02), family="google")
    kaggle.record(Usage(cost_usd=1.5), family="google")
    kaggle.record(Usage(cost_usd=0.5), family="mistral")
    kaggle.close()
    laptop.merge_from(tmp_path / "kaggle")
    assert laptop.total_usd == pytest.approx(2.02)
    assert laptop.by_origin() == pytest.approx({"local": 0.02, "kaggle-E-1": 2.0})
    assert laptop.merge_from(tmp_path / "kaggle") == {}  # merging again changes nothing
    # the session's ledger grows; the next merge keeps the larger counter, never double counts
    kaggle = SpendTracker(
        tmp_path / "kaggle", ceiling_usd=15, family_ceilings_usd={}, origin="kaggle-E-1"
    )
    kaggle.record(Usage(cost_usd=0.25), family="google")
    kaggle.close()
    laptop.merge_from(tmp_path / "kaggle")
    assert laptop.family_usd("google") == pytest.approx(1.77)
    laptop.close()


def test_a_total_from_the_old_ledger_format_is_kept(tmp_path: Path) -> None:
    import diskcache

    old = diskcache.Cache(str(tmp_path))
    old.set("spend_microusd_total", 1_250_000)
    old.set("api_calls_total", 3)
    old.close()
    tr = SpendTracker(tmp_path, ceiling_usd=15, family_ceilings_usd={})
    assert tr.total_usd == pytest.approx(1.25) and tr.total_calls == 3
    assert tr.by_origin() == pytest.approx({"legacy": 1.25})
    tr.close()


def test_dated_price_change() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("chart_vlm")
    assert prices_on(cfg, dt.date(2026, 12, 31)) == (0.75, 3.75)
    assert prices_on(cfg, dt.date(2027, 1, 1)) == (1.50, 7.50)
    assert price(cfg, 1_000_000, 1_000_000, day=dt.date(2027, 2, 1)) == pytest.approx(9.0)


def test_gemini_roles_are_metered_and_stop_on_402() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    for role in ("chart_vlm", "question_generator", "judge"):
        m = cfg.models.llm(role)
        assert m.family == "google" and m.limits.paid and 402 in m.limits.billing_stop_status_codes
        assert m.input_price_per_m > 0 and m.output_price_per_m > 0
    assert cfg.models.llm("chart_vlm").model != cfg.models.llm("judge").model  # Flash vs Flash-Lite


def test_prepaid_balance_exhausted_is_a_clean_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    get_settings.cache_clear()
    m: LLMModelConfig = load_config(DEFAULT_BASE_CONFIG).models.llm("judge")
    calls = {"n": 0}

    def refuse(kw: dict) -> None:
        calls["n"] += 1
        body = {"error": {"code": 402, "message": "Payment Required", "status": "PAYMENT_REQUIRED"}}
        request = httpx.Request("POST", "https://generativelanguage.googleapis.com/x")
        raise openai.APIStatusError(
            "Payment Required", response=httpx.Response(402, json=body, request=request), body=body
        )

    fake = FakeOpenAI(lambda kw: "{}", before=refuse)
    client = LLMClient(m, cache=ContentCache(directory=tmp_path / "c"))
    monkeypatch.setattr(client, "_get_openai_client", lambda: fake)
    with pytest.raises(BillingStop, match="HTTP 402"):
        client.complete([Message.user("hi")])
    assert calls["n"] == 1  # never retried


def test_status_shows_spend_per_family(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_SPEND_CEILING_BY_FAMILY_USD", '{"google": 11}')
    get_settings.cache_clear()
    tr = SpendTracker(origin="local")
    tr.record(Usage(cost_usd=0.40), family="google")
    tr.record(Usage(cost_usd=0.10), family="mistral")
    tr.close()
    s = spend_status()
    assert s["spent_usd"] == pytest.approx(0.5)
    assert s["by_family"]["google"] == {"spent_usd": pytest.approx(0.4), "ceiling_usd": 11.0}
    assert s["by_family"]["mistral"]["ceiling_usd"] is None
    console = get_console()
    with console.capture() as cap:
        render_status({**_empty_status(), "spend": s}, console)
    assert "google" in cap.get() and "ceiling $11.00" in cap.get()


def _empty_status() -> dict:
    from docrag.status import collect_status

    return collect_status(load_config(DEFAULT_BASE_CONFIG))

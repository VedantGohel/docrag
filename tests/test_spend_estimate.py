"""Spend the meter missed (Session E's Gemini thinking tokens before the billing fix, D46) is
added by hand as a labelled estimate: every ceiling counts it, every spend report marks it."""

from __future__ import annotations

from pathlib import Path

import pytest
from rich.console import Console
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.ledgers import export_ledgers, import_ledgers
from docrag.remote.runner import render_summary_md
from docrag.schemas import Usage
from docrag.status import collect_status, render_status, spend_status
from docrag.utils.cost import (
    SpendCeilingExceeded,
    SpendTracker,
    estimate_entries,
    estimate_text,
    get_tracker,
)

LABEL = "uncounted Gemini thinking tokens, Session E"
TEXT = "estimated uncounted Gemini thinking tokens, Session E: $0.34 (not console-verified)"


def test_an_estimate_is_counted_once_and_never_lowered(tmp_path: Path) -> None:
    tr = SpendTracker(tmp_path, ceiling_usd=19, family_ceilings_usd={}, origin="local")
    tr.record(Usage(cost_usd=0.3635), family="google")
    assert tr.record_estimate("google", 0.34, LABEL)
    assert tr.family_usd("google") == pytest.approx(0.7035)
    assert tr.total_calls == 1  # an amount, not a call
    assert tr.record_estimate("google", 0.34, LABEL) == {}  # recording it again changes nothing
    assert tr.record_estimate("google", 0.20, LABEL) == {}  # never lowered
    assert tr.family_usd("google") == pytest.approx(0.7035)
    (entry,) = estimate_entries(tr.counters())
    assert entry == {"label": LABEL, "family": "google", "usd": pytest.approx(0.34)}
    assert estimate_text(entry) == TEXT
    for bad in (("google", 0.34, "a|b"), ("google", 0.0, LABEL), ("", 0.34, LABEL)):
        with pytest.raises(ValueError):
            tr.record_estimate(*bad)
    tr.close()


def test_the_ceilings_count_an_estimate(tmp_path: Path) -> None:
    tr = SpendTracker(tmp_path, ceiling_usd=19, family_ceilings_usd={"google": 0.5})
    tr.record_estimate("google", 0.34, LABEL)
    with pytest.raises(SpendCeilingExceeded, match="google ceiling"):
        tr.record(Usage(cost_usd=0.2), family="google")
    tr.close()


def test_an_estimate_travels_with_the_ledgers(tmp_path: Path) -> None:
    kaggle = SpendTracker(tmp_path / "k", ceiling_usd=19, family_ceilings_usd={}, origin="k-1")
    kaggle.record(Usage(cost_usd=0.1), family="google")
    kaggle.close()
    tr = get_tracker()
    tr.record_estimate("google", 0.34, LABEL)
    state = export_ledgers(tmp_path / "ledgers.json")
    assert [e["label"] for e in state["spend_estimates"]] == [LABEL]
    # a session that received it hands it back unchanged: merging is idempotent
    assert import_ledgers(state)["spend_estimates"][0]["usd"] == pytest.approx(0.34)
    tr.merge_from(tmp_path / "k")
    assert tr.total_usd == pytest.approx(0.44)
    assert len(estimate_entries(tr.counters())) == 1


def test_status_marks_the_estimate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCRAG_SPEND_CEILING_BY_FAMILY_USD", '{"google": 11, "mistral": 8}')
    get_settings.cache_clear()
    tr = SpendTracker(origin="local")
    tr.record(Usage(cost_usd=0.3635), family="google")
    tr.record(Usage(cost_usd=0.7305), family="mistral")
    tr.record_estimate("google", 0.34, LABEL)
    tr.close()
    s = spend_status()
    assert s["spent_usd"] == pytest.approx(1.434)
    assert s["estimated_usd"] == pytest.approx(0.34)
    assert s["by_family"]["google"]["estimated_usd"] == pytest.approx(0.34)
    assert "estimated_usd" not in s["by_family"]["mistral"]
    assert s["estimates"] == [{"label": LABEL, "family": "google", "usd": pytest.approx(0.34)}]
    console = Console(width=400)  # no wrapping inside a cell
    with console.capture() as cap:
        render_status({**collect_status(load_config(DEFAULT_BASE_CONFIG)), "spend": s}, console)
    out = " ".join(cap.get().split())
    assert "$1.4340 (incl. $0.34 estimated) of ceiling $5.00" in out
    assert "$0.7035 (incl. $0.34 estimated)" in out
    assert "(not console-verified)" in out


SPEND = {
    "ceiling_usd": 19.0,
    "spent_usd": 1.434,
    "estimated_usd": 0.34,
    "by_family": {
        "google": {"spent_usd": 0.7035, "ceiling_usd": 11.0, "estimated_usd": 0.34},
        "mistral": {"spent_usd": 0.7305, "ceiling_usd": 8.0},
    },
    "estimates": [{"label": LABEL, "family": "google", "usd": 0.34}],
}


def test_quota_plan_and_gate_mark_the_estimate() -> None:
    from docrag.eval.quota_plan import _provider_costs
    from docrag.gate import _budget

    md = "\n".join(_provider_costs([], SPEND))
    assert "| $0.70 (incl. $0.34 est.) | $11.00 |" in md
    assert "| $1.43 (incl. $0.34 est.) | $19.00 |" in md
    assert "| $0.73 | $8.00 |" in md
    assert f"set by hand (not metered): {TEXT}.\n" in md
    assert "set by hand" not in "\n".join(_provider_costs([], {**SPEND, "estimates": []}))
    _, rows = _budget({"google": 1.0}, SPEND, load_config(DEFAULT_BASE_CONFIG))
    by = {r["family"]: r for r in rows}
    assert by["google"]["estimated_usd"] == 0.34 and by["total"]["estimated_usd"] == 0.34
    assert by["google"]["spent_usd"] == 0.7035  # the estimate is part of what is spent


def test_session_summary_marks_the_estimate() -> None:
    summary = {
        "session": "E",
        "complete": True,
        "what": "Enrichment",
        "commit": "0" * 40,
        "device": "cpu",
        "seconds": 3600,
        "steps": [],
        "counts": {"layout_files": 60, "page_images": 0, "parsed_real": 60, "parsed_stub": 0},
        "layout_signature": "x",
        "spend": {
            "total_usd": 1.434,
            "by_family_usd": {"google": 0.7035, "mistral": 0.7305},
            "estimates": [{"label": LABEL, "family": "google", "usd": 0.34}],
            "this_session_usd": 0.0,
            "ceiling_usd": 19.0,
            "family_ceilings_usd": {},
        },
    }
    md = render_summary_md(summary)
    assert f"The total includes amounts set by hand, not metered: {TEXT}." in md
    del summary["spend"]["estimates"]  # type: ignore[attr-defined]
    assert "set by hand" not in render_summary_md(summary)


def test_cli_records_and_shows_the_estimate() -> None:
    args = ["spend-estimate", "--family", "google", "--usd", "0.34", "--label", LABEL]
    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output
    assert f"google: {TEXT} - recorded" in " ".join(first.output.split())
    again = CliRunner().invoke(app, args)
    assert "unchanged" in again.output
    shown = CliRunner().invoke(app, ["spend"])
    assert "(incl. $0.34 estimated)" in shown.output and TEXT in " ".join(shown.output.split())
    bad = CliRunner().invoke(
        app, ["spend-estimate", "--family", "google", "--usd", "0", "--label", LABEL]
    )
    assert bad.exit_code != 0

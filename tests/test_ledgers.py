"""Spend and usage ledgers move between the laptop and Kaggle sessions without double counting."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from docrag.config import get_settings
from docrag.ledgers import export_ledgers, import_ledgers
from docrag.schemas import Usage
from docrag.utils.cost import get_tracker, reset_tracker_singleton
from docrag.utils.usage import UsageStore, default_store_path, reset_usage_store


def _as(origin: str, cache_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Switch to another 'machine': its own cache dir and ledger origin."""
    monkeypatch.setenv("DOCRAG_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("DOCRAG_LEDGER_ORIGIN", origin)
    get_settings.cache_clear()
    reset_tracker_singleton()
    reset_usage_store()


def _use(model: str, day: str, requests: int, cost: float, family: str) -> None:
    get_tracker().record(Usage(cost_usd=cost), family=family)
    store = UsageStore(default_store_path())
    for _ in range(requests):
        cur = store._con.execute(
            "INSERT INTO recent_requests (model, ts, tokens) VALUES (?, ?, 0)", (model, time.time())
        )
        store._con.execute(
            "INSERT INTO usage_daily (model, day, requests) VALUES (?, ?, 1) ON CONFLICT "
            "(model, day) DO UPDATE SET requests = requests + 1",
            (model, day),
        )
        store.settle_request(int(cur.lastrowid or 0), model, day, 100, 10)
    store.close()


def test_laptop_and_sessions_share_one_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _as("local", tmp_path / "laptop", monkeypatch)
    _use("google/gemini-x", "2026-12-10", 2, 0.01, "google")  # check-models on the laptop
    laptop_state = export_ledgers(tmp_path / "laptop.json")
    assert laptop_state["origin"] == "local" and laptop_state["spend_usd"] == pytest.approx(0.01)

    _as("kaggle-E-1", tmp_path / "sessionE", monkeypatch)  # session E starts from the laptop
    import_ledgers(tmp_path / "laptop.json")
    _use("google/gemini-x", "2026-12-10", 5, 1.5, "google")
    _use("mistral/small", "2026-12-10", 3, 0.5, "mistral")
    e_state = export_ledgers(tmp_path / "e.json")
    assert e_state["spend_usd"] == pytest.approx(2.01)

    _as("kaggle-B-1", tmp_path / "sessionB", monkeypatch)  # B starts from E (which has the laptop)
    import_ledgers(tmp_path / "e.json")
    import_ledgers(tmp_path / "laptop.json")  # merging the laptop again changes nothing
    store = UsageStore(default_store_path())
    assert store.day_usage("google/gemini-x", "2026-12-10").requests == 7
    store.close()
    assert get_tracker().by_family() == pytest.approx({"google": 1.51, "mistral": 0.5})
    _use("google/gemini-x", "2026-12-10", 1, 0.25, "google")
    b_state = export_ledgers(tmp_path / "b.json")

    _as("local", tmp_path / "laptop", monkeypatch)  # fetch: the laptop merges B's state back
    summary = import_ledgers(tmp_path / "b.json")
    assert summary["spend_usd"] == pytest.approx(2.26)
    assert summary["spend_by_family_usd"] == pytest.approx({"google": 1.76, "mistral": 0.5})
    store = UsageStore(default_store_path())
    assert store.day_usage("google/gemini-x", "2026-12-10").requests == 8
    store.close()
    import_ledgers(tmp_path / "b.json")  # idempotent
    assert get_tracker().total_usd == pytest.approx(2.26)
    assert b_state["spend_by_family_usd"]["google"] == pytest.approx(1.76)


def test_a_quota_stop_recorded_in_a_session_reaches_the_laptop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _as("kaggle-E-1", tmp_path / "e", monkeypatch)
    store = UsageStore(default_store_path())
    store.set_stop("google/gemini-x", "daily", time.time() + 3600)
    store.close()
    export_ledgers(tmp_path / "e.json")
    _as("local", tmp_path / "laptop", monkeypatch)
    import_ledgers(tmp_path / "e.json")
    store = UsageStore(default_store_path())
    assert store.stop_until("google/gemini-x", "daily") is not None
    store.close()


def test_import_refuses_other_files(tmp_path: Path) -> None:
    (tmp_path / "x.json").write_text('{"format": "something-else"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not a ledger state"):
        import_ledgers(tmp_path / "x.json")

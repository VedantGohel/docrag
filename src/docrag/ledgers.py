"""Carry the spend and usage ledgers between this laptop and the Kaggle sessions.

Both ledgers keep counters per *origin* (``DOCRAG_LEDGER_ORIGIN``: "local" here, one origin per
Kaggle session run) and every origin only increases its own counters. A ledger state exported
from one machine and imported on another is merged by keeping, per counter, the larger value,
so merging is idempotent and nothing is counted twice. Spend ceilings checked against a merged
ledger are therefore global (PROGRESS.md D38, D39).

The state is a small JSON file (no keys, no prompts): spend counters, usage per model and day,
and quota stops.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from docrag.config import get_settings
from docrag.utils.cost import SpendTracker, get_tracker
from docrag.utils.usage import UsageStore, default_store_path

FORMAT = "docrag-ledgers/1"


def export_ledgers(path: Path | None = None) -> dict[str, Any]:
    """This machine's view of both ledgers (its own counters and everything merged in)."""
    origin = get_settings().docrag_ledger_origin
    tracker = get_tracker()
    state: dict[str, Any] = {
        "format": FORMAT,
        "origin": origin,
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "spend": tracker.counters(),
        "spend_usd": round(tracker.total_usd, 6),
        "spend_by_family_usd": {k: round(v, 6) for k, v in tracker.by_family().items()},
        "usage": [],
        "stops": [],
    }
    store_path = default_store_path()
    if store_path.exists():
        store = UsageStore(store_path)
        try:
            state["usage"] = store.export_rows(origin)
            state["stops"] = [list(s) for s in store.stops()]
        finally:
            store.close()
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=1), encoding="utf-8")
    return state


def import_ledgers(source: Path | dict[str, Any]) -> dict[str, Any]:
    """Merge an exported state into this machine's ledgers. Returns what changed."""
    state = (
        json.loads(Path(source).read_text(encoding="utf-8"))
        if not isinstance(source, dict)
        else source
    )
    if state.get("format") != FORMAT:
        raise ValueError(f"not a ledger state ({state.get('format')!r})")
    origin = get_settings().docrag_ledger_origin
    tracker: SpendTracker = get_tracker()
    changed = tracker.merge_counters({str(k): int(v) for k, v in state.get("spend", {}).items()})
    store = UsageStore(default_store_path())
    try:
        rows = store.merge_rows(state.get("usage", []), own_origin=origin)
        store.merge_stops([(str(m), str(p), float(t)) for m, p, t in state.get("stops", [])])
    finally:
        store.close()
    return {
        "from": state.get("origin"),
        "spend_counters_changed": len(changed),
        "usage_rows_merged": rows,
        "spend_usd": round(tracker.total_usd, 6),
        "spend_by_family_usd": {k: round(v, 6) for k, v in tracker.by_family().items()},
    }

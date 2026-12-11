"""``docrag status``: where the project stands, read from disk without changing anything.

Everything here is strictly read-only: no directory is created, the results database and the
usage ledger are opened read-only, the vector store is not opened at all (index state comes
from the ``meta.json`` files written at build time), and no log file is written.
"""

from __future__ import annotations

import json
import sqlite3
import statistics
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from docrag.config import REPO_ROOT, PipelineConfig, get_settings
from docrag.eval import results_db
from docrag.index.store import index_dir
from docrag.index.vision_index import vision_dir
from docrag.ingest.pipeline import layout_dir, parsed_dir
from docrag.utils.cost import ESTIMATE_ORIGIN, estimate_text
from docrag.utils.usage import (
    DayUsage,
    RateLimiter,
    UsageStore,
    default_store_path,
    format_local,
)


def _abs(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _count_lines(path: Path) -> int | None:
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


# ---------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------


def corpus_status(cfg: PipelineConfig) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = _abs(cfg.corpus.manifest)
    data = _read_json(manifest) if manifest.exists() else None
    docs = sorted((data or {}).get("documents", []), key=lambda d: d["doc_id"])
    if cfg.corpus.limit:
        docs = docs[: cfg.corpus.limit]
    return (
        {
            "manifest": str(manifest),
            "manifest_exists": manifest.exists(),
            "filings": len(docs),
            "pages": sum(int(d.get("n_pages", 0)) for d in docs),
        },
        docs,
    )


def layout_status(cfg: PipelineConfig, docs: list[dict[str, Any]], now: float) -> dict[str, Any]:
    """Layout-parse progress from the per-document files and their modification times."""
    directory = layout_dir(cfg)
    pages = {d["doc_id"]: int(d.get("n_pages", 0)) for d in docs}
    done = [(d, directory / f"{d}.json") for d in pages if (directory / f"{d}.json").exists()]
    written = sorted((p.stat().st_mtime, d) for d, p in done)
    # Seconds per page: each document's file appears when its parse ends, so the gap to the
    # previous file over the document's page count is that document's rate. The median ignores
    # the long gaps left by stopping and resuming the pass.
    rates = [
        (t - written[i - 1][0]) / pages[d]
        for i, (t, d) in enumerate(written)
        if i > 0 and pages[d] > 0 and t > written[i - 1][0]
    ]
    s_per_page = statistics.median(rates) if rates else None
    pages_done = sum(pages[d] for d, _ in done)
    pages_total = sum(pages.values())
    remaining = pages_total - pages_done
    if not done:
        state = "not started"
    elif len(done) == len(pages):
        state = "complete"
    else:
        state = "partial"
    return {
        "signature": cfg.layout_signature(),
        "directory": str(directory),
        "state": state,
        "docs_done": len(done),
        "docs_total": len(pages),
        "pages_done": pages_done,
        "pages_total": pages_total,
        "s_per_page": round(s_per_page, 2) if s_per_page is not None else None,
        "last_written_at": written[-1][0] if written else None,
        "minutes_since_last_write": round((now - written[-1][0]) / 60, 1) if written else None,
        "eta_seconds": round(remaining * s_per_page)
        if (state == "partial" and s_per_page is not None)
        else None,
    }


def _enrichment_dir(directory: Path, doc_ids: list[str]) -> dict[str, Any]:
    done = sum(1 for d in doc_ids if (directory / f"{d}.json").exists())
    return {
        "directory": str(directory),
        "docs_done": done,
        "docs_total": len(doc_ids),
        "complete": bool(doc_ids) and done == len(doc_ids),
    }


def enrichment_status(cfg: PipelineConfig, docs: list[dict[str, Any]]) -> dict[str, Any]:
    doc_ids = [d["doc_id"] for d in docs]
    real, stub = parsed_dir(cfg, stub=False), parsed_dir(cfg, stub=True)
    others = []
    root = real.parent
    if root.exists():
        for d in sorted(root.iterdir()):
            if d.is_dir() and d not in (real, stub):
                n = sum(1 for f in d.glob("*.json") if f.name != "ingest_report.json")
                others.append({"name": d.name, "docs": n})
    return {
        "parse_signature": cfg.parse_signature(),
        "chart_vlm": cfg.models.llm(cfg.ingest.chart_vlm).model,
        "table_summarizer": cfg.models.llm(cfg.ingest.table_summarizer).model,
        "real": _enrichment_dir(real, doc_ids),
        "stub": _enrichment_dir(stub, doc_ids),
        "other_signatures": others,
    }


def _index_entry(directory: Path) -> dict[str, Any]:
    meta = _read_json(directory / "meta.json") if directory.exists() else None
    return {"directory": str(directory), "built": meta is not None, "meta": meta or {}}


def index_status(cfg: PipelineConfig) -> dict[str, Any]:
    text, vision = index_dir(cfg), vision_dir(cfg)

    def others(root: Path, current: Path) -> list[str]:
        if not root.exists():
            return []
        return sorted(d.name for d in root.iterdir() if d.is_dir() and d != current)

    return {
        "text": {"signature": cfg.index_signature(), **_index_entry(text)},
        "vision": {"signature": cfg.vision_index_signature(), **_index_entry(vision)},
        "other_text_indexes": others(text.parent, text),
        "other_vision_indexes": others(vision.parent, vision),
    }


def eval_status(cfg: PipelineConfig) -> dict[str, Any]:
    settings = get_settings()
    candidates = settings.eval_dir / "candidates.jsonl"
    goldset = _abs(cfg.eval.goldset)
    progress = _read_json(settings.eval_dir / "review_progress.json") or {}
    return {
        "candidates": _count_lines(candidates),
        "candidates_path": str(candidates),
        "goldset_verified": _count_lines(goldset),
        "goldset_path": str(goldset),
        "review_decisions": dict(Counter(v.get("status", "?") for v in progress.values())),
        "chart_labels": len(_read_json(settings.eval_dir / "chart_labels.json") or {}),
    }


def _count(con: Any, table: str) -> int:
    row = con.execute(f"SELECT count(*) FROM {table}").fetchone()
    return int(row[0]) if row else 0


def runs_status() -> dict[str, Any]:
    path = get_settings().runs_db
    out: dict[str, Any] = {"path": str(path), "exists": path.exists(), "runs": [], "error": None}
    if not path.exists():
        return out
    try:
        con = results_db.connect_read_only(path)
    except Exception as e:  # e.g. locked by a running evaluation
        out["error"] = f"could not open read-only ({type(e).__name__}); is a run in progress?"
        return out
    if con is None:
        return out
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "runs" in tables:
            rows = con.execute(
                "SELECT run_name, arm_factor, run_hash, n_questions, stub, finished_at, "
                "metrics_json FROM runs ORDER BY finished_at"
            ).fetchall()
            for name, factor, run_hash, n, stub, finished, metrics in rows:
                out["runs"].append(
                    {
                        "run_name": name,
                        "arm_factor": factor,
                        "run_hash": run_hash,
                        "n_questions": n,
                        "stub": bool(stub),
                        "finished_at": finished,
                        "accuracy": json.loads(metrics or "{}").get("accuracy"),
                    }
                )
        out["ingest_runs"] = _count(con, "ingest_runs") if "ingest_runs" in tables else 0
        out["charts_labeled"] = (
            _count(con, "chart_hallucination") if "chart_hallucination" in tables else 0
        )
    finally:
        con.close()
    return out


class _EmptyUsage:
    """Read-only stand-in for a usage ledger that does not exist yet."""

    def day_usage(self, model: str, day: str) -> DayUsage:
        return DayUsage(model, day)

    def month_tokens(self, model: str, month: str) -> int:
        return 0

    def all_usage(self) -> list[DayUsage]:
        return []

    def stop_until(self, model: str, period: str) -> float | None:
        return None

    def close(self) -> None:
        return None


def usage_status(cfg: PipelineConfig, now: float) -> list[dict[str, Any]]:
    """Today's usage and remaining quota per distinct configured model."""
    path = default_store_path()
    # No ledger yet (nothing was ever called): an empty stand-in, so nothing is created.
    store: Any = UsageStore(path, read_only=True) if path.exists() else _EmptyUsage()
    out: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    try:
        totals: dict[str, list[int]] = {}
        for u in store.all_usage():
            t = totals.setdefault(u.model, [0, 0, 0])
            t[0] += u.requests
            t[1] += u.input_tokens
            t[2] += u.output_tokens
        for role in cfg.models.llm_keys():
            m = cfg.models.llm(role)
            if m.usage_key in seen:
                seen[m.usage_key]["roles"].append(role)
                continue
            lim = m.limits
            snap = RateLimiter(m.usage_key, m.model, lim, store, clock=lambda: now).snapshot()
            total = totals.get(m.usage_key, [0, 0, 0])
            entry = {
                **snap,
                "roles": [role],
                "family": m.family,
                "rpm": lim.rpm,
                "rps": lim.rps,
                "tpm": lim.tpm,
                "limits_confirmed": lim.confirmed,
                "resets_at": _reset_text(snap["resets_at"]) if lim.has_limits else None,
                "all_time": {
                    "requests": total[0],
                    "input_tokens": total[1],
                    "output_tokens": total[2],
                },
            }
            entry.pop("quota_day", None)
            seen[m.usage_key] = entry
            out.append(entry)
    finally:
        store.close()
    return out


def _reset_text(value: object) -> str | None:
    return format_local(value) if isinstance(value, datetime) else None


def keys_status(cfg: PipelineConfig) -> dict[str, bool]:
    """Whether each API key the config needs is set. Values are never read out."""
    settings = get_settings()
    defaults = {"anthropic": "ANTHROPIC_API_KEY", "openai_compatible": "OPENAI_API_KEY"}
    names: dict[str, bool] = {}
    for role in cfg.models.llm_keys():
        m = cfg.models.llm(role)
        env = m.api_key_env or defaults.get(m.provider)
        if env and env not in names:
            names[env] = bool(settings.api_key_for_env(env))
    return names


def spend_status() -> dict[str, Any]:
    """Cumulative spend from the spend ledger (total, per model family, per origin), read
    without opening it for writing. Amounts set by hand (``estimate:`` origins) are part of
    every total and listed in ``estimates``; ``estimated_usd`` is their share of the total and,
    where there is one, of a family's spend."""
    settings = get_settings()
    caps = settings.spend_family_ceilings()
    out: dict[str, Any] = {
        "ceiling_usd": settings.docrag_spend_ceiling_usd,
        "spent_usd": 0.0,
        "estimated_usd": 0.0,
        "by_family": {f: {"spent_usd": 0.0, "ceiling_usd": c} for f, c in caps.items()},
        "by_origin": {},
        "estimates": [],
    }
    db = settings.cache_dir / "spend" / "cache.db"
    if not db.exists():
        return out
    try:
        con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True, timeout=5)
        try:
            rows = con.execute(
                "SELECT key, value FROM Cache WHERE key LIKE 'spend|%' "
                "OR key = 'spend_microusd_total'"
            ).fetchall()
        finally:
            con.close()
        total = 0.0
        for key, value in rows:
            usd = int(value) / 1_000_000
            total += usd
            if key == "spend_microusd_total":  # a ledger from before per-family counters
                origin, family = "legacy", "unknown"
            else:
                _, origin, family = str(key).split("|", 2)
            fam = out["by_family"].setdefault(family, {"spent_usd": 0.0, "ceiling_usd": None})
            fam["spent_usd"] += usd
            out["by_origin"][origin] = out["by_origin"].get(origin, 0.0) + usd
            if origin.startswith(ESTIMATE_ORIGIN):
                fam["estimated_usd"] = fam.get("estimated_usd", 0.0) + usd
                out["estimated_usd"] += usd
                out["estimates"].append(
                    {"label": origin[len(ESTIMATE_ORIGIN) :], "family": family, "usd": usd}
                )
        out["spent_usd"] = total
    except (sqlite3.Error, TypeError, ValueError):
        out["spent_usd"] = None
    return out


def _incl_estimated(usd: float | None) -> str:
    """Marks the part of a spend total that was set by hand, not metered."""
    return f" (incl. ${usd:.2f} estimated)" if usd else ""


def collect_status(cfg: PipelineConfig, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    corpus, docs = corpus_status(cfg)
    return {
        "corpus": corpus,
        "layout": layout_status(cfg, docs, now),
        "enrichment": enrichment_status(cfg, docs),
        "indexes": index_status(cfg),
        "eval": eval_status(cfg),
        "runs": runs_status(),
        "usage": usage_status(cfg, now),
        "api_keys": keys_status(cfg),
        "spend": spend_status(),
    }


# ---------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------


def _n(v: Any) -> str:
    if v is None:
        return "-"
    return f"{v:,}" if isinstance(v, int) else str(v)


def _duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    h, rem = divmod(int(seconds), 3600)
    return f"{h} h {rem // 60:02d} min" if h else f"{rem // 60} min"


def _local_time(ts: float | None) -> str:
    return format_local(datetime.fromtimestamp(ts).astimezone()) if ts else "-"


def render_status(status: dict[str, Any], console: Console) -> None:
    t = Table(title="DocRAG status")
    t.add_column("area")
    t.add_column("item")
    t.add_column("value", overflow="fold")

    c = status["corpus"]
    t.add_row(
        "corpus",
        "filings in manifest",
        f"{c['filings']} filings, {_n(c['pages'])} pages"
        if c["manifest_exists"]
        else "manifest not found (run: docrag acquire)",
    )

    lay = status["layout"]
    t.add_row(
        "layout parse",
        f"signature {lay['signature']}",
        f"{lay['state']}: {lay['docs_done']}/{lay['docs_total']} filings, "
        f"{_n(lay['pages_done'])}/{_n(lay['pages_total'])} pages",
    )
    t.add_row(
        "",
        "speed",
        f"{lay['s_per_page']} s/page (median)" if lay["s_per_page"] is not None else "-",
    )
    if lay["state"] == "partial":
        t.add_row(
            "",
            "ETA if the pass is running",
            f"{_duration(lay['eta_seconds'])}; last filing written "
            f"{lay['minutes_since_last_write']} min ago",
        )
    elif lay["last_written_at"]:
        t.add_row("", "last filing written", _local_time(lay["last_written_at"]))

    e = status["enrichment"]
    for kind, label in (("real", "real (API)"), ("stub", "stub (key-free)")):
        d = e[kind]
        state = (
            "complete" if d["complete"] else ("not started" if not d["docs_done"] else "partial")
        )
        t.add_row(
            "enrichment" if kind == "real" else "",
            f"{label}, signature {e['parse_signature']}{'-stub' if kind == 'stub' else ''}",
            f"{state}: {d['docs_done']}/{d['docs_total']} filings",
        )
    t.add_row("", "models", f"chart VLM {e['chart_vlm']}; table summaries {e['table_summarizer']}")
    if e["other_signatures"]:
        t.add_row(
            "",
            "other parse signatures on disk",
            ", ".join(f"{o['name']} ({o['docs']})" for o in e["other_signatures"]),
        )

    idx = status["indexes"]
    tx, vx = idx["text"], idx["vision"]
    if tx["built"]:
        m = tx["meta"]
        value = (
            f"built: {_n(m.get('n_chunks'))} chunks ({_n(m.get('n_embedded'))} embedded) from "
            f"{m.get('n_docs')} filings, embedder {m.get('embedder')}"
            + (" [STUB embedder]" if m.get("stub") else "")
        )
    else:
        value = "not built"
    t.add_row("indexes", f"text, signature {tx['signature']}", value)
    if vx["built"]:
        m = vx["meta"]
        value = (
            f"built: {_n(m.get('n_pages'))} pages from {m.get('n_docs')} filings, "
            f"embedder {m.get('embedder')}" + (" [STUB embedder]" if m.get("stub") else "")
        )
    else:
        value = "not built"
    t.add_row("", f"vision, signature {vx['signature']}", value)
    if idx["other_text_indexes"] or idx["other_vision_indexes"]:
        t.add_row(
            "",
            "other indexes on disk",
            f"text: {len(idx['other_text_indexes'])}, vision: {len(idx['other_vision_indexes'])}",
        )

    ev = status["eval"]
    t.add_row(
        "eval set",
        "candidates",
        "none (run: docrag eval-candidates)" if ev["candidates"] is None else _n(ev["candidates"]),
    )
    decisions = ", ".join(f"{k} {v}" for k, v in sorted(ev["review_decisions"].items()))
    t.add_row(
        "",
        "verified goldset",
        (
            "none (run: docrag eval-review)"
            if ev["goldset_verified"] is None
            else _n(ev["goldset_verified"])
        )
        + (f"  (review: {decisions})" if decisions else ""),
    )
    t.add_row("", "charts hand-labeled", _n(ev["chart_labels"]))

    r = status["runs"]
    if r["error"]:
        t.add_row("runs", "results/runs.duckdb", r["error"])
    elif not r["exists"]:
        t.add_row("runs", "results/runs.duckdb", "no database yet")
    else:
        real = [x for x in r["runs"] if not x["stub"]]
        stub = [x for x in r["runs"] if x["stub"]]
        t.add_row(
            "runs",
            "results/runs.duckdb",
            f"{len(real)} real, {len(stub)} stub; {r.get('ingest_runs', 0)} ingest records",
        )
        if real:
            t.add_row("", "real arms", ", ".join(sorted(x["run_name"] for x in real)))

    for name, is_set in status["api_keys"].items():
        t.add_row(
            "API keys" if name == next(iter(status["api_keys"])) else "",
            name,
            "yes" if is_set else "no",
        )

    sp = status["spend"]
    spent = "unknown" if sp["spent_usd"] is None else f"${sp['spent_usd']:.4f}"
    t.add_row(
        "spend",
        "all models",
        f"{spent}{_incl_estimated(sp.get('estimated_usd'))} of ceiling ${sp['ceiling_usd']:.2f}",
    )
    for family, f in sorted(sp.get("by_family", {}).items()):
        cap = (
            "no own ceiling" if f["ceiling_usd"] is None else f"of ceiling ${f['ceiling_usd']:.2f}"
        )
        t.add_row(
            "", family, f"${f['spent_usd']:.4f}{_incl_estimated(f.get('estimated_usd'))} {cap}"
        )
    for e in sp.get("estimates", []):
        t.add_row("", f"{e['family']} (estimate)", estimate_text(e))
    console.print(t)

    u = Table(title="API usage today and remaining quota (per model)")
    u.add_column("model", overflow="fold")
    u.add_column("item")
    u.add_column("value", overflow="fold")
    for m in status["usage"]:
        limits = ", ".join(
            f"{k} {_n(m[k])}" for k in ("rps", "rpm", "rpd", "tpm", "tpd", "tpmo") if m.get(k)
        )
        if m.get("tokens_left_today") is not None:
            left = f"{_n(m['tokens_left_today'])} today"
        elif m.get("tokens_left_month") is not None:
            left = f"{_n(m['tokens_left_month'])} this month"
        else:
            left = "no token quota"
        requests_left = "no daily limit" if m["rpd"] is None else f"{_n(m['requests_left'])} left"
        if m["provider_reported_exhausted"]:
            requests_left = "0 left (provider reported the daily quota as used)"
        total = m["all_time"]
        u.add_row(m["model"], "roles", ", ".join(m["roles"]))
        u.add_row("", "requests today", f"{_n(m['requests'])}; {requests_left}")
        u.add_row(
            "",
            "tokens today (in / out)",
            f"{_n(m['input_tokens'])} / {_n(m['output_tokens'])}; {left}",
        )
        u.add_row(
            "",
            "all time",
            f"{_n(total['requests'])} requests, {_n(total['input_tokens'])} in / "
            f"{_n(total['output_tokens'])} out tokens",
        )
        if limits and not m["limits_confirmed"]:
            limits += "  (UNCONFIRMED: check the provider console)"
        u.add_row("", "configured limits", limits or "none")
        u.add_row("", "daily quota resets", m["resets_at"] or "-", end_section=True)
    console.print(u)

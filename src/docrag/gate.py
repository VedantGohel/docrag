"""The gate before the sweep (``docrag gate``): every condition the owner set for starting
Session B without asking, checked from files on this laptop (read-only).

* the goldset has at least ``planning.goldset_size`` verified questions, and the chart labels
  are done;
* Sessions 0, E and A completed (a session counts as complete when a later one that
  ``completes`` it, A2 for A, ran every step it left undone), and Session A's GPU-vs-CPU check
  passed (cosine >= ``offload.min_cosine``; float16 page vectors >= ``offload.min_cosine_half``)
  with no NaN/inf vectors, read from A2's output where A2 ran, and vision-bench found a working
  GPU configuration for every page embedder used;
* no unresolved error: no recorded quota or billing stop, every model check usable;
* the sweep's worst-case projection (``docrag quota-plan``, with the real goldset size) fits the
  remaining balance of every provider with ``planning.gate_headroom`` to spare. Remaining =
  min(usable credit ``planning.provider_credit_usd``, family spend ceiling) - spend so far;
  the total ceiling is checked the same way.

The ColQwen2.5 vision arm (``vision_colqwen.yaml``) waited in ``configs/ablations_optional/``:
there it passes only if the sweep plus its extra cost passes the same budget rule and its page
embeddings were validated too. It joined the sweep (``configs/ablations/``, PROGRESS.md D59), so
its cost is part of the sweep's projection and its page embedder part of the sweep's validation:
every page embedder a run of the sweep uses is checked.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docrag.config import REPO_ROOT, PipelineConfig, get_settings, load_config
from docrag.utils.cost import estimate_text

OPTIONAL_ARMS = REPO_ROOT / "configs" / "ablations_optional"
VISION_ARM = OPTIONAL_ARMS / "vision_colqwen.yaml"  # while it waits outside the sweep
VISION_ARM_IN_SWEEP = REPO_ROOT / "configs" / "ablations" / "vision_colqwen.yaml"


def vision_arm_file() -> Path:
    """The vision arm's config, in the sweep or still waiting outside it."""
    return VISION_ARM_IN_SWEEP if VISION_ARM_IN_SWEEP.exists() else VISION_ARM


def sweep_page_embedders(base: Path, inline: dict[str, Any] | None = None) -> list[str]:
    """The page embedders the sweep's runs use (pipelines B and C), and the base config's."""
    from docrag.index.index_plan import sweep_configs

    runs = sweep_configs(base, inline)
    used = {c.vision.embedder for _, c in runs if c.pipeline in ("B", "C")}
    return sorted(used | {runs[0][1].vision.embedder})


def finished_runs(base: Path, inline: dict[str, Any] | None = None) -> list[str]:
    """The sweep's runs already saved, by run hash: in the local results database or in
    Session B's fetched results (what `docrag kaggle upload resume` sends, so the rerun skips
    them). The gate does not cost them again (D60)."""
    from docrag.eval import results_db
    from docrag.index.index_plan import sweep_configs

    hashes: set[str] = set()
    for path in (get_settings().runs_db, _outputs("B") / "results" / "runs.duckdb"):
        con = results_db.connect_read_only(path)
        if con is None:
            continue
        try:
            hashes |= {
                r[0] for r in con.execute("SELECT run_hash FROM runs WHERE NOT stub").fetchall()
            }
        finally:
            con.close()
    return [name for name, c in sweep_configs(base, inline) if c.run_hash() in hashes]


def finished_cost_by_family(
    base: Path, cfg: PipelineConfig, names: list[str], inline: dict[str, Any] | None = None
) -> dict[str, float]:
    """The worst-case cost the sweep's projection holds for runs that are already done."""
    from docrag.eval.quota_plan import arm_cost_by_family
    from docrag.index.index_plan import sweep_configs

    out: dict[str, float] = {}
    for name, c in sweep_configs(base, inline):
        if name in names:
            for fam, usd in arm_cost_by_family(cfg, name, c).items():
                out[fam] = out.get(fam, 0.0) + usd
    return out


TEXT_EMBEDDERS = ("bge-m3", "bge-small", "e5-base")
USABLE = (None, "usable on free mode", "usable (paid plan)")


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _outputs(session: str) -> Path:
    return get_settings().data_dir / "kaggle" / "outputs" / session


def _completers(session: str) -> list[str]:
    """Sessions that run what ``session`` left undone (``completes`` in configs/kaggle.yaml)."""
    from docrag.remote.sessions import load_remote_config

    cfg = load_remote_config()
    return [name for name, s in cfg.sessions.items() if s.completes == session]


def _session_done(session: str) -> tuple[bool, str]:
    """Complete itself, or every step it did not finish was run, successfully, by a later
    session that completes it (Session A's ColQwen2.5 steps by A2)."""
    from docrag.next_step import _remote_session
    from docrag.remote.sessions import load_remote_config

    st = _remote_session(session)
    if st["complete"]:
        return True, "complete"
    summary = st["summary"]
    if not summary:
        return False, "not complete (or not fetched)"
    configured = ["docrag " + " ".join(a) for a in load_remote_config().session(session).steps]
    ok = {r["step"] for r in summary.get("steps", []) if r.get("status") == "ok"}
    undone = [step for step in configured if step not in ok]
    for later in _completers(session):
        lt = _remote_session(later)
        later_ok = {
            r["step"] for r in (lt["summary"] or {}).get("steps", []) if r.get("status") == "ok"
        }
        if lt["complete"] and all(step in later_ok for step in undone):
            return True, f"complete with session {later} (it ran: {', '.join(undone)})"
    return False, "not complete: " + ", ".join(undone) + " not run successfully" + (
        f" (by {', '.join(_completers(session))} either)" if _completers(session) else ""
    )


def _a_tables() -> list[Path]:
    """Session A's result tables, then those of the sessions completing it (theirs win: they
    started from A's and add to them)."""
    return [_outputs(s) / "results" / "tables" for s in ("A", *_completers("A"))]


def _check(name: str, ok: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "ok": bool(ok), "detail": detail}


def _verified(cfg: PipelineConfig) -> int:
    path = Path(cfg.eval.goldset)
    path = path if path.is_absolute() else REPO_ROOT / path
    n = 0
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line).get("verified_by"):
                n += 1
    except (OSError, json.JSONDecodeError):
        return 0
    return n


def _validation(names: list[str]) -> tuple[bool, str]:
    """Session A's GPU-vs-CPU checks for these (text embedders or page embedders), and for a
    page embedder a working GPU configuration in the benchmark (the one its vectors used), in
    float32: page vectors in half precision never count (PROGRESS.md D56). A later session's
    page check of an embedder supersedes an earlier one in another dtype (A3's float32 check
    replaces A2's float16 one)."""
    from docrag.index.vision_runtime import select
    from docrag.offload.direct import supersede_page_checks

    checks: dict[str, Any] = {}
    bench: list[dict[str, Any]] = []
    for tables in _a_tables():
        later = (_read(tables / "embed_validation.json") or {}).get("checks") or {}
        merged: dict[str, Any] = {"checks": checks}
        for what in later:
            supersede_page_checks(merged, what)
        checks = merged["checks"]
        checks.update(later)
        bench = (_read(tables / "vision_bench.json") or {}).get("runs") or bench
    selected = select(bench)
    missing, failed = [], []
    for name in names:
        prefix = f"text {name} " if name in TEXT_EMBEDDERS else f"pages {name}"
        found = [c for what, c in checks.items() if what.startswith(prefix)]
        if not found:
            missing.append(name)
        elif not all(c.get("passed") is True for c in found):
            worst = min((c.get("min") or 0.0) for c in found)
            failed.append(f"{name} (min cosine {worst:.6f})")
        tried = [r for r in bench if r.get("embedder") == name]
        dtype = (selected.get(name) or {}).get("cuda_dtype")
        if dtype not in (None, "float32"):
            failed.append(
                f"{name}: {dtype} on the GPU; half-precision page vectors are kept out of every "
                "result (PROGRESS.md D56)"
            )
        if tried and name not in selected:
            failed.append(
                f"{name} benchmark: no working GPU configuration ("
                + "; ".join(str(r.get("status")) for r in tried)
                + ")"
            )
    ok = not missing and not failed
    detail = (
        "passed"
        if ok
        else "; ".join(([f"not checked: {', '.join(missing)}"] if missing else []) + failed)
    )
    return ok, detail


def _budget(
    sweep: dict[str, float], spend: dict[str, Any], cfg: PipelineConfig
) -> tuple[bool, list[dict[str, Any]]]:
    p = cfg.planning
    keep = 1.0 - p.gate_headroom
    rows = []
    ok = True
    by_family = spend.get("by_family") or {}
    for fam in sorted(set(sweep) | set(p.provider_credit_usd)):
        spent = float((by_family.get(fam) or {}).get("spent_usd") or 0.0)
        estimated = float((by_family.get(fam) or {}).get("estimated_usd") or 0.0)
        cap = (by_family.get(fam) or {}).get("ceiling_usd")
        credit = p.provider_credit_usd.get(fam)
        limits = [v for v in (cap, credit) if v is not None]
        limit = min(limits) if limits else None
        remaining = None if limit is None else limit - spent
        need = sweep.get(fam, 0.0)
        fits = remaining is not None and need <= keep * remaining
        if need > 0 and limit is None:
            fits = False  # a family with no known balance is never assumed to fit
        ok = ok and (fits or need == 0)
        rows.append(
            {
                "family": fam,
                "sweep_usd": round(need, 4),
                "spent_usd": round(spent, 4),
                "estimated_usd": round(estimated, 4),  # part of spent_usd set by hand
                "limit_usd": limit,
                "remaining_usd": None if remaining is None else round(remaining, 4),
                "allowed_usd": None if remaining is None else round(keep * remaining, 4),
                "fits": fits or need == 0,
            }
        )
    total_need = sum(sweep.values())
    total_spent = float(spend.get("spent_usd") or 0.0)
    total_left = float(spend.get("ceiling_usd") or 0.0) - total_spent
    total_fits = total_need <= keep * total_left
    rows.append(
        {
            "family": "total",
            "sweep_usd": round(total_need, 4),
            "spent_usd": round(total_spent, 4),
            "estimated_usd": round(float(spend.get("estimated_usd") or 0.0), 4),
            "limit_usd": spend.get("ceiling_usd"),
            "remaining_usd": round(total_left, 4),
            "allowed_usd": round(keep * total_left, 4),
            "fits": total_fits,
        }
    )
    return ok and total_fits, rows


def sweep_cost_by_family(base: Path, cfg: PipelineConfig) -> dict[str, float]:
    """Worst-case cost of the sweep's runs per family, from the quota plan's sweep loads."""
    from docrag.eval.quota_plan import PHASE_SWEEP, build_plan, family_costs
    from docrag.ingest.corpus_stats import collect_corpus_stats

    plan = build_plan(cfg, collect_corpus_stats(cfg), base)
    return {f: v[PHASE_SWEEP] for f, v in family_costs(plan.loads).items() if v[PHASE_SWEEP]}


def run_gate(
    base: Path,
    vision_arm: bool = True,
    spend: dict[str, Any] | None = None,
    sweep: dict[str, float] | None = None,
    inline: dict[str, Any] | None = None,
    out_name: str = "gate.json",
) -> dict[str, Any]:
    """Every check, with ``sweep`` (worst case per family) costed against the balances: the
    sweep's runs still to do by default; ``docrag gate --demo`` passes Session D's one answer
    instead and writes ``gate_demo.json``, so the sweep's own record stays as it is."""
    from docrag.eval.quota_plan import arm_cost_by_family
    from docrag.status import spend_status
    from docrag.utils.usage import get_usage_store

    settings = get_settings()
    inline = dict(inline or {})
    base_cfg = load_config(base, inline=inline)
    n_gold = _verified(base_cfg)
    # the sweep is costed for the real goldset, never for fewer questions than planned
    n_plan = max(n_gold, base_cfg.planning.goldset_size)
    cfg = load_config(base, inline={**inline, "planning.goldset_size": n_plan})
    p = cfg.planning
    checks = []

    checks.append(
        _check(
            "goldset",
            n_gold >= base_cfg.planning.goldset_size,
            f"{n_gold} verified questions (need {base_cfg.planning.goldset_size})",
        )
    )
    labels = _read(settings.eval_dir / "chart_labels.json") or {}
    checks.append(
        _check(
            "chart labels",
            len(labels) >= p.chart_label_sample,
            f"{len(labels)} labeled (need {p.chart_label_sample})",
        )
    )
    for s in ("0", "E", "A"):
        done, detail = _session_done(s)
        checks.append(_check(f"session {s}", done, detail))
    val_ok, val_detail = _validation([*TEXT_EMBEDDERS, *sweep_page_embedders(base, inline)])
    checks.append(_check("Session A validation", val_ok, val_detail))

    stops = get_usage_store().stops()
    checks.append(
        _check(
            "no quota or billing stop",
            not stops,
            "none recorded" if not stops else ", ".join(f"{m} ({per})" for m, per, _ in stops),
        )
    )
    verdicts = (
        _read(_outputs("E") / "data" / "cache" / "check_models.json")
        or _read(settings.cache_dir / "check_models.json")
        or {}
    ).get("models", [])
    bad = [m["model"] for m in verdicts if m.get("verdict") not in USABLE]
    checks.append(
        _check(
            "model check",
            bool(verdicts) and not bad,
            "all usable"
            if verdicts and not bad
            else (f"not usable: {bad}" if bad else "no result"),
        )
    )

    spend = spend if spend is not None else spend_status()
    finished: list[str] = []
    if sweep is None:
        sweep = sweep_cost_by_family(base, cfg)
        finished = finished_runs(base, inline)
        if finished:  # the rerun skips them: only the runs still to do are costed
            held = finished_cost_by_family(base, cfg, finished, inline)
            sweep = {f: max(0.0, v - held.get(f, 0.0)) for f, v in sweep.items()}
    budget_ok, budget = _budget(sweep, spend, cfg)
    checks.append(
        _check(
            f"budget ({p.gate_headroom:.0%} headroom)",
            budget_ok,
            (f"{len(finished)} finished runs not costed again; " if finished else "")
            + "; ".join(
                f"{r['family']}: ${r['sweep_usd']:.2f} vs ${r['allowed_usd']:.2f} allowed"
                if r["allowed_usd"] is not None
                else f"{r['family']}: ${r['sweep_usd']:.2f}, balance unknown"
                for r in budget
            )
            + "".join(
                f"; spent so far includes {estimate_text(e)}" for e in spend.get("estimates", [])
            ),
        )
    )
    sweep_ok = all(c["ok"] for c in checks)

    arm: dict[str, Any] = {"considered": vision_arm}
    if VISION_ARM_IN_SWEEP.exists():
        # one of the sweep's runs: its cost and its page check are in the checks above
        arm.update({"in_sweep": True, "ok": sweep_ok, "validation": "checked with the sweep"})
    elif vision_arm and VISION_ARM.exists():
        arm_cfg = load_config(base, [VISION_ARM], {**inline, "planning.goldset_size": n_plan})
        extra = arm_cost_by_family(cfg, VISION_ARM.stem, arm_cfg)
        with_arm = {f: sweep.get(f, 0.0) + extra.get(f, 0.0) for f in set(sweep) | set(extra)}
        arm_budget_ok, arm_budget = _budget(with_arm, spend, cfg)
        q_ok, q_detail = _validation([arm_cfg.vision.embedder])
        arm.update(
            {
                "extra_usd": {f: round(v, 4) for f, v in extra.items()},
                "budget": arm_budget,
                "validation": q_detail,
                "ok": sweep_ok and arm_budget_ok and q_ok,
            }
        )
    result = {
        "checks": checks,
        "sweep_usd": {f: round(v, 4) for f, v in sweep.items()},
        "finished_runs": finished,
        "budget": budget,
        "spend_estimates": spend.get("estimates", []),
        "goldset_verified": n_gold,
        "sweep_ok": sweep_ok,
        "vision_arm": arm,
    }
    out = settings.data_dir / "kaggle" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result

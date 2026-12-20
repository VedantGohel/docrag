"""Citation grounding re-measured after the D69 fix (PROGRESS.md D71).

The sweep kept only citation counts, so its citation precision cannot be recomputed. This
re-answers the goldset for a few configurations with the fixed verifier and keeps every cited
string as the model wrote it. Each new answer is scored two ways:

* ``exact``: the check the sweep used (a cited string must equal a shown element id);
* ``fixed``: the D69 check (the element ids inside a cited string).

No judge is called and nothing is written to the results database. These are new answers, so
they are reported apart from the official results ("re-measured after D69, new answers").

Each arm is re-measured on its own (one Session D step each, D72) and writes its own files;
``citation_remeasure.{json,md}`` combine whatever arms are there.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from docrag.config import ABLATIONS_DIR, DEFAULT_BASE_CONFIG, PipelineConfig, load_config
from docrag.generate.citations import ELEMENT_ID_RE, extract_inline_citations
from docrag.utils.logging import get_logger

log = get_logger("docrag.cite_remeasure")

# The four headline systems (ADV-021, D72): base, the serving default (top_k_12, D70), the
# naive baseline and pipeline C, in Session D's order (pipeline C last: it loads page vectors).
# pipeline_B, vision_colqwen and generator_alt had 2 to 6 citations flagged each; not re-measured.
REMEASURE_ARMS = ("base", "top_k_12", "naive_baseline", "pipeline_C")
DEFAULT_CAP_USD = 0.75  # actual spend of the whole re-measure, every arm together (ADV-021)
TABLE = "citation_remeasure"


def arm_config(arm: str, base: Path = DEFAULT_BASE_CONFIG) -> PipelineConfig:
    return load_config(base, [] if arm == "base" else [ABLATIONS_DIR / f"{arm}.yaml"])


# The provider's tokenizer and its image tokens can count more than the context packer's
# tokenizer and the configured image estimate: the bound doubles the input (D72). The run files
# keep every answer's tokens; the sweep's largest inputs for the four arms are 0.13 to 0.35 of
# this bound (tests/test_cite_remeasure.py, D73).
INPUT_MARGIN = 2.0


def answer_input_bound_tokens(cfg: PipelineConfig) -> int:
    """Input tokens one answer can use, with ``INPUT_MARGIN``: the context budget, the prompt,
    the question and every image slot. The answerer attaches up to ``max_crops`` images in any
    pipeline (figure crops in pipeline A, pages in B and C), so every pipeline counts them; the
    planning's bound counts images only for B and C (D73)."""
    from docrag.eval.quota_plan import QUESTION_TOKENS, _sweep_prompts

    m, g = cfg.answerer_model, cfg.generation
    images = g.max_crops if (m.supports_images and g.include_page_crops) else 0
    raw = (
        g.max_context_tokens
        + _sweep_prompts(cfg)[0]
        + QUESTION_TOKENS
        + images * m.limits.image_tokens_estimate
    )
    return round(raw * INPUT_MARGIN)


def answer_output_bound_tokens(cfg: PipelineConfig) -> int:
    """The answerer's whole output budget, thinking included."""
    m = cfg.answerer_model
    return max(m.max_tokens, cfg.generation.max_output_tokens) + m.reasoning_reserve_tokens


def question_worst_usd(cfg: PipelineConfig) -> float:
    """A hard bound on one re-measure answer, for the cap (D72, D73): the input and output
    bounds above at the answerer's prices, plus the query transform if the configuration has
    one. The planning's per-answer bound is lower: it counts the expected 200 output tokens and
    no image for pipeline A, and the sweep's largest answers cost more than it."""
    from docrag.eval.quota_plan import QUESTION_TOKENS, _sweep_prompts, cost_at_config_prices

    usd = cost_at_config_prices(
        cfg.answerer_model, answer_input_bound_tokens(cfg), answer_output_bound_tokens(cfg)
    )
    if cfg.retrieval.query_transform != "none":
        tm = cfg.models.llm(cfg.retrieval.transform_model)
        usd += cost_at_config_prices(
            tm,
            round((_sweep_prompts(cfg)[1] + QUESTION_TOKENS) * INPUT_MARGIN),
            tm.max_tokens + tm.reasoning_reserve_tokens,
        )
    return usd


def citation_forms(raw: Sequence[str]) -> dict[str, int]:
    """How the model wrote its citation strings: a bare element id, a copied ``element_id=``
    or ``element_ids=`` tag, another wrapping around ids (brackets, quotes, several ids in one
    string), or no id at all."""
    out = {"bare": 0, "tag": 0, "other_wrapped": 0, "no_id": 0}
    for s in raw:
        if ELEMENT_ID_RE.fullmatch(s):
            out["bare"] += 1
        elif "element_id" in s and extract_inline_citations(s):
            out["tag"] += 1
        elif extract_inline_citations(s):
            out["other_wrapped"] += 1
        else:
            out["no_id"] += 1
    return out


def score_answer(
    raw: Sequence[str], answer_text: str, grounded_fixed: Sequence[str]
) -> dict[str, Any]:
    """Both checks on one answer. A string the sweep's exact check counted as grounded is one
    the fixed check keeps as it is and grounds, so ``exact`` is derived from the fixed report."""
    cited_exact = list(dict.fromkeys(raw or extract_inline_citations(answer_text)))
    grounded = set(grounded_fixed)
    exact_grounded = [c for c in cited_exact if c in grounded]
    return {
        "cited_exact": cited_exact,
        "grounded_exact": exact_grounded,
        "precision_exact": (len(exact_grounded) / len(cited_exact)) if cited_exact else None,
    }


def _mean(xs: Sequence[float | None]) -> float | None:
    vals = [x for x in xs if x is not None]
    return sum(vals) / len(vals) if vals else None


def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    forms = {"bare": 0, "tag": 0, "other_wrapped": 0, "no_id": 0}
    for r in rows:
        for k, v in r["forms"].items():
            forms[k] += v
    with_sweep = [r for r in rows if r.get("same_as_sweep") is not None]
    return {
        "n": len(rows),
        "answers_with_citations": sum(1 for r in rows if r["cited_fixed"]),
        "raw_citations": sum(len(r["raw_citations"]) for r in rows),
        "forms": forms,
        "citation_precision_exact": _mean([r["precision_exact"] for r in rows]),
        "citation_precision_fixed": _mean([r["precision_fixed"] for r in rows]),
        "ungrounded_rate_exact": _mean(
            [float(len(r["grounded_exact"]) < len(r["cited_exact"])) for r in rows]
        ),
        "ungrounded_rate_fixed": _mean([float(bool(r["ungrounded_fixed"])) for r in rows]),
        "no_answers": sum(1 for r in rows if r["no_answer"]),
        "same_answer_text_as_sweep": sum(1 for r in with_sweep if r["same_as_sweep"]),
        "compared_with_sweep": len(with_sweep),
        "cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
    }


def sweep_answers(db: Path, run_hash: str) -> dict[str, str]:
    """The sweep's answer text per question for one run (read only), if the database is here."""
    if not db.exists():
        return {}
    import duckdb

    con = duckdb.connect(str(db), read_only=True)
    try:
        rows = con.execute(
            "SELECT qid, predicted FROM question_results WHERE run_hash = ?", [run_hash]
        ).fetchall()
    finally:
        con.close()
    return {q: p or "" for q, p in rows}


def arm_path(out_dir: Path, arm: str) -> Path:
    """One arm's summary; each arm is its own Session D step and writes only its own files."""
    return out_dir / f"{TABLE}_{arm}.json"


def answers_path(out_dir: Path, arm: str) -> Path:
    return out_dir / f"{TABLE}_{arm}_answers.jsonl"


def _read_arm(out_dir: Path, arm: str) -> dict[str, Any] | None:
    p = arm_path(out_dir, arm)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def spent_by_other_arms(out_dir: Path, arm: str) -> float:
    """What the arms already re-measured in this output spent: the cap covers all of them."""
    total = 0.0
    for p in sorted(out_dir.glob(f"{TABLE}_*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if s.get("arm") and s["arm"] != arm:
            total += float(s.get("cost_usd") or 0.0)
    return total


def remeasure_arm(
    arm: str,
    cap_usd: float = DEFAULT_CAP_USD,
    out_dir: Path | None = None,
    max_questions: int | None = None,
    base: Path = DEFAULT_BASE_CONFIG,
) -> dict[str, Any]:
    """Re-answer the goldset for one configuration with the fixed verifier (no judge), stopping
    before a question whose worst case would take the re-measure's total spend (every arm in
    ``out_dir``) past ``cap_usd``.

    A failure (a missing index, a model error) is recorded in the arm's summary and returned,
    so the other arms keep theirs. A quota, spend-ceiling or time-budget stop is recorded, then
    raised: those stop the session."""
    from docrag.config import get_settings
    from docrag.eval.runner import answer_one, load_goldset
    from docrag.generate.answerer import Answerer
    from docrag.retrieve.router import build_retriever
    from docrag.utils.budget import TimeBudgetStop, check_deadline
    from docrag.utils.cost import SpendCeilingExceeded
    from docrag.utils.usage import QuotaStop

    settings = get_settings()
    out_dir = out_dir or settings.results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    spent_before = spent_by_other_arms(out_dir, arm)
    spent = 0.0
    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"arm": arm, "run_hash": None, "questions": 0, "stopped": None}
    meta["error"] = None
    t0 = time.perf_counter()
    try:
        with open(answers_path(out_dir, arm), "w", encoding="utf-8") as fh:
            cfg = arm_config(arm, base)
            meta["run_hash"] = cfg.run_hash()
            gold = load_goldset(cfg.eval.goldset)[:max_questions]
            meta["questions"] = len(gold)
            worst = question_worst_usd(cfg)
            meta["worst_case_per_question_usd"] = round(worst, 6)
            sweep = sweep_answers(settings.results_dir / "runs.duckdb", cfg.run_hash())
            retriever = build_retriever(cfg)
            answerer = Answerer(cfg, retriever)
            for i, g in enumerate(gold, start=1):
                if spent_before + spent + worst > cap_usd:
                    meta["stopped"] = (
                        f"stopped before {arm} {g.qid}: ${spent_before + spent:.4f} spent, a "
                        f"question's worst case ${worst:.4f} would pass the ${cap_usd:.2f} cap"
                    )
                    log.warning(meta["stopped"])
                    break
                check_deadline(f"cite-remeasure {arm} (before {g.qid})")
                res = answer_one(g, retriever, answerer)
                spent += res.cost_usd
                rep = res.citation_report
                raw = list(res.answer.citations)
                row = {
                    "arm": arm,
                    "run_hash": cfg.run_hash(),
                    "qid": g.qid,
                    "predicted": res.answer.answer,
                    "raw_citations": raw,
                    "forms": citation_forms(raw),
                    "cited_fixed": rep.cited,
                    "grounded_fixed": rep.grounded,
                    "ungrounded_fixed": rep.ungrounded,
                    "precision_fixed": rep.precision,
                    **score_answer(raw, res.answer.answer, rep.grounded),
                    "no_answer": res.no_answer,
                    "same_as_sweep": (res.answer.answer == sweep[g.qid])
                    if g.qid in sweep
                    else None,
                    "cost_usd": res.cost_usd,
                }
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                if i % 25 == 0:
                    log.info("%s: %d/%d answered, $%.4f spent", arm, i, len(gold), spent)
    except (QuotaStop, SpendCeilingExceeded, TimeBudgetStop) as e:
        meta["stopped"] = f"{type(e).__name__}: {e}"
        _save_arm(out_dir, cap_usd, meta, rows, spent, t0)
        raise
    except Exception as e:  # recorded; the other arms keep their results
        log.exception("cite-remeasure %s failed", arm)
        meta["error"] = f"{type(e).__name__}: {e}"
    return _save_arm(out_dir, cap_usd, meta, rows, spent, t0)


def _save_arm(
    out_dir: Path,
    cap_usd: float,
    meta: dict[str, Any],
    rows: list[dict[str, Any]],
    spent: float,
    t0: float,
) -> dict[str, Any]:
    summary = {**summarize(rows), **meta}
    summary["cost_usd"] = round(spent, 6)
    summary["seconds"] = round(time.perf_counter() - t0, 1)
    summary["complete"] = (
        meta["error"] is None and meta["stopped"] is None and summary["n"] == meta["questions"]
    )
    arm_path(out_dir, meta["arm"]).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    write_combined(out_dir, cap_usd)
    return summary


def write_combined(out_dir: Path, cap_usd: float = DEFAULT_CAP_USD) -> dict[str, Any]:
    """``citation_remeasure.{json,md}`` from every arm summary in ``out_dir``: the planned arms
    in their order, then any other arm re-measured there."""
    arms: dict[str, dict[str, Any]] = {}
    for arm in REMEASURE_ARMS:
        s = _read_arm(out_dir, arm)
        if s is not None:
            arms[arm] = s
    for p in sorted(out_dir.glob(f"{TABLE}_*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        if s.get("arm") and s["arm"] not in arms:
            arms[s["arm"]] = s
    result = {
        "arms": arms,
        "cap_usd": cap_usd,
        "spent_usd": round(sum(float(s.get("cost_usd") or 0.0) for s in arms.values()), 6),
        "not_run": [a for a in REMEASURE_ARMS if a not in arms],
        "complete": all(a in arms and arms[a]["complete"] for a in REMEASURE_ARMS),
    }
    (out_dir / f"{TABLE}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out_dir / f"{TABLE}.md").write_text(render_md(result), encoding="utf-8")
    return result


def remeasure(
    arms: Sequence[str] = REMEASURE_ARMS,
    cap_usd: float = DEFAULT_CAP_USD,
    out_dir: Path | None = None,
    max_questions: int | None = None,
    base: Path = DEFAULT_BASE_CONFIG,
) -> dict[str, Any]:
    """``remeasure_arm`` for each arm in turn; a cap stop ends the loop (the cap is shared)."""
    from docrag.config import get_settings

    out_dir = out_dir or get_settings().results_dir / "tables"
    for arm in arms:
        s = remeasure_arm(arm, cap_usd, out_dir, max_questions, base)
        if s["stopped"]:
            break
    return write_combined(out_dir, cap_usd)


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Citation grounding, re-measured after D69 (new answers)",
        "",
        "New answers to the goldset, made after the citation fix (PROGRESS.md D69, D71, D72); "
        "no judge. They are not the sweep's answers, so these numbers stand apart from the "
        "official results. Each answer is scored with the sweep's exact check and with the "
        "fixed check.",
        "",
        "| arm | run_hash | answered | with citations | citations | bare | tag | other | no id "
        "| CitPrec exact | CitPrec fixed | Ungrnd exact | Ungrnd fixed | same text as sweep "
        "| $ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    notes = []
    for arm, s in result["arms"].items():
        f = s["forms"]
        same = (
            f"{s['same_answer_text_as_sweep']}/{s['compared_with_sweep']}"
            if s["compared_with_sweep"]
            else "-"
        )
        lines.append(
            f"| {arm} | {s['run_hash'] or '-'} | {s['n']}/{s['questions']} | "
            f"{s['answers_with_citations']} | {s['raw_citations']} | {f['bare']} | {f['tag']} | "
            f"{f['other_wrapped']} | {f['no_id']} | {_f(s['citation_precision_exact'])} | "
            f"{_f(s['citation_precision_fixed'])} | {_f(s['ungrounded_rate_exact'])} | "
            f"{_f(s['ungrounded_rate_fixed'])} | {same} | {s['cost_usd']:.4f} |"
        )
        if s.get("error"):
            notes.append(f"- {arm} failed: {s['error']}")
        elif s.get("stopped"):
            notes.append(f"- {arm}: {s['stopped']}")
    notes += [f"- {arm}: not run" for arm in result["not_run"]]
    lines += [
        "",
        f"Spent ${result['spent_usd']:.4f} of the ${result['cap_usd']:.2f} cap; "
        + ("complete." if result["complete"] else "not complete:"),
        *notes,
        "",
        "Forms: bare = exactly an element id; tag = a copied `element_id=` / `element_ids=` "
        "tag; other = ids inside other wrapping (brackets, quotes, several ids in one string); "
        "no id = no element id at all (ungrounded under both checks). Each arm's answers, "
        f"with the cited strings as written: `{TABLE}_<arm>_answers.jsonl`.",
    ]
    return "\n".join(lines) + "\n"

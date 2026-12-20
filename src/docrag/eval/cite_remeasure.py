"""Citation grounding re-measured after the D69 fix (PROGRESS.md D71).

The sweep kept only citation counts, so its citation precision cannot be recomputed. This
re-answers the goldset for a few configurations with the fixed verifier and keeps every cited
string as the model wrote it. Each new answer is scored two ways:

* ``exact``: the check the sweep used (a cited string must equal a shown element id);
* ``fixed``: the D69 check (the element ids inside a cited string).

No judge is called and nothing is written to the results database. These are new answers, so
they are reported apart from the official results ("re-measured after D69, new answers").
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

# The configurations the README features: base and the serving default (top_k_12, D70)
REMEASURE_ARMS = ("base", "top_k_12")
DEFAULT_CAP_USD = 0.50  # actual spend of the whole re-measure (ADV-020)
TABLE = "citation_remeasure"


def arm_config(arm: str, base: Path = DEFAULT_BASE_CONFIG) -> PipelineConfig:
    return load_config(base, [] if arm == "base" else [ABLATIONS_DIR / f"{arm}.yaml"])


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


def remeasure(
    arms: Sequence[str] = REMEASURE_ARMS,
    cap_usd: float = DEFAULT_CAP_USD,
    out_dir: Path | None = None,
    max_questions: int | None = None,
    base: Path = DEFAULT_BASE_CONFIG,
) -> dict[str, Any]:
    """Re-answer the goldset for ``arms`` with the fixed verifier (no judge), stopping before a
    question whose worst case would take the spend past ``cap_usd``."""
    from docrag.config import get_settings
    from docrag.eval.quota_plan import demo_cost_by_family
    from docrag.eval.runner import answer_one, load_goldset
    from docrag.generate.answerer import Answerer
    from docrag.retrieve.router import build_retriever

    settings = get_settings()
    out_dir = out_dir or settings.results_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_path = out_dir / f"{TABLE}_answers.jsonl"
    spent = 0.0
    stopped: str | None = None
    result: dict[str, Any] = {"arms": {}, "cap_usd": cap_usd}
    with open(answers_path, "w", encoding="utf-8") as fh:
        for arm in arms:
            cfg = arm_config(arm, base)
            gold = load_goldset(cfg.eval.goldset)[:max_questions]
            worst = sum(demo_cost_by_family(cfg).values())
            sweep = sweep_answers(settings.results_dir / "runs.duckdb", cfg.run_hash())
            retriever = build_retriever(cfg)
            answerer = Answerer(cfg, retriever)
            rows: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            for i, g in enumerate(gold, start=1):
                if spent + worst > cap_usd:
                    stopped = (
                        f"stopped before {arm} {g.qid}: ${spent:.4f} spent, a question's worst "
                        f"case ${worst:.4f} would pass the ${cap_usd:.2f} cap"
                    )
                    log.warning(stopped)
                    break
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
            summary = summarize(rows)
            summary.update(
                run_hash=cfg.run_hash(),
                questions=len(gold),
                worst_case_per_question_usd=round(worst, 6),
                seconds=round(time.perf_counter() - t0, 1),
            )
            result["arms"][arm] = summary
            if stopped:
                break
    result.update(spent_usd=round(spent, 6), stopped=stopped, complete=stopped is None)
    (out_dir / f"{TABLE}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (out_dir / f"{TABLE}.md").write_text(render_md(result), encoding="utf-8")
    return result


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Citation grounding, re-measured after D69 (new answers)",
        "",
        "New answers to the goldset, made after the citation fix (PROGRESS.md D69, D71); no "
        "judge. They are not the sweep's answers, so these numbers stand apart from the "
        "official results. Each answer is scored with the sweep's exact check and with the "
        "fixed check.",
        "",
        "| arm | run_hash | answered | with citations | citations | bare | tag | other | no id "
        "| CitPrec exact | CitPrec fixed | Ungrnd exact | Ungrnd fixed | same text as sweep "
        "| $ |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, s in result["arms"].items():
        f = s["forms"]
        same = (
            f"{s['same_answer_text_as_sweep']}/{s['compared_with_sweep']}"
            if s["compared_with_sweep"]
            else "-"
        )
        lines.append(
            f"| {arm} | {s['run_hash']} | {s['n']}/{s['questions']} | "
            f"{s['answers_with_citations']} | {s['raw_citations']} | {f['bare']} | {f['tag']} | "
            f"{f['other_wrapped']} | {f['no_id']} | {_f(s['citation_precision_exact'])} | "
            f"{_f(s['citation_precision_fixed'])} | {_f(s['ungrounded_rate_exact'])} | "
            f"{_f(s['ungrounded_rate_fixed'])} | {same} | {s['cost_usd']:.4f} |"
        )
    lines += [
        "",
        f"Spent ${result['spent_usd']:.4f} of the ${result['cap_usd']:.2f} cap"
        + (f"; {result['stopped']}." if result["stopped"] else "; complete."),
        "",
        "Forms: bare = exactly an element id; tag = a copied `element_id=` / `element_ids=` "
        "tag; other = ids inside other wrapping (brackets, quotes, several ids in one string); "
        "no id = no element id at all (ungrounded under both checks).",
    ]
    return "\n".join(lines) + "\n"

"""Quota plan (``docrag quota-plan`` -> ``results/tables/quota_plan.md``).

Projects, for every API stage, how many calls and tokens it needs, on which model, and how
many quota days that takes under the model's configured limits; then lays the stages out
day by day. Inputs:

* the real corpus statistics (``docrag corpus-stats``: figures to read, tables to summarise,
  measured table tokens),
* the ablation arm files (which arms use a query transform, pipeline B/C, another generator),
* ``models.<role>.limits`` and the ``planning:`` assumptions of the selected base config.

Calls are upper bounds: the content cache serves identical requests once, across arms too.
The plan is regenerated, not edited: change the limits in the config after checking them in
the provider consoles and run the command again.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from docrag.config import (
    LLMModelConfig,
    PipelineConfig,
    RateLimitConfig,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.eval.generate_candidates import QUESTIONS_PER_PAGE, plan_counts
from docrag.generate.prompts import get_prompt
from docrag.index.chunking import Tokenizer
from docrag.ingest.corpus_stats import CorpusStats
from docrag.utils.cost import estimate_text
from docrag.utils.usage import format_local, next_daily_reset

# A line of the element menu shown to the question generator: id + type + 110 chars of text
# (see ``generate_candidates.element_menu``).
MENU_LINE_CHARS = 160
# Text around the question in an answer / judge / transform prompt (question, gold, prediction)
QUESTION_TOKENS = 60

PHASE_ENRICH = "enrich"
PHASE_SWEEP = "sweep"


@dataclass
class Load:
    """API work of one stage on one model."""

    stage: str
    phase: str
    role: str
    model: LLMModelConfig
    calls: int
    input_tokens: int
    output_tokens: int
    note: str = ""

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cost_usd(self) -> float:
        """Cost at the configured prices (0 on a free tier)."""
        return cost_at_config_prices(self.model, self.input_tokens, self.output_tokens)


def cost_at_config_prices(model: LLMModelConfig, input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * model.input_price_per_m + output_tokens * model.output_price_per_m
    ) / 1_000_000


def _out(model: LLMModelConfig, calls: int, per_call: int) -> int:
    """Output tokens of ``calls`` calls: the expected answer plus, as an upper bound, the
    model's whole reasoning reserve (thinking counts as output and is billed as output)."""
    return calls * (per_call + model.reasoning_reserve_tokens)


@dataclass
class QuotaPlan:
    base_name: str
    loads: list[Load]
    arms: list[dict[str, Any]]
    stats: CorpusStats
    cfg: PipelineConfig
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------
# Limits arithmetic
# ---------------------------------------------------------------------------------------


def days_needed(calls: int, tokens: int, lim: RateLimitConfig) -> int:
    """Quota days a block of work needs under daily request / token limits (0 if no work)."""
    if calls <= 0:
        return 0
    days = 1
    if lim.rpd is not None:
        days = max(days, math.ceil(calls / lim.rpd))
    if lim.tpd is not None:
        days = max(days, math.ceil(tokens / lim.tpd))
    return days


def pacing_minutes(calls: int, tokens: int, lim: RateLimitConfig) -> float:
    """Minimum wall-clock minutes the per-second / per-minute limits impose (latency excluded)."""
    minutes = 0.0
    if lim.rps is not None:
        minutes = max(minutes, calls / (lim.rps * 60))
    if lim.rpm is not None:
        minutes = max(minutes, calls / lim.rpm)
    if lim.tpm is not None:
        minutes = max(minutes, tokens / lim.tpm)
    return minutes


def by_model(loads: list[Load]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for ld in loads:
        m = out.setdefault(
            ld.model.usage_key,
            {"model": ld.model, "calls": 0, "input_tokens": 0, "output_tokens": 0, "roles": []},
        )
        m["calls"] += ld.calls
        m["input_tokens"] += ld.input_tokens
        m["output_tokens"] += ld.output_tokens
        if ld.role not in m["roles"]:
            m["roles"].append(ld.role)
    return out


def family_costs(loads: list[Load]) -> dict[str, dict[str, Any]]:
    """Cost at the configured prices per model family (= provider, as the spend ceilings
    count it), split into the enrichment + question phase and the sweep."""
    out: dict[str, dict[str, Any]] = {}
    for ld in loads:
        f = out.setdefault(ld.model.family, {"models": [], PHASE_ENRICH: 0.0, PHASE_SWEEP: 0.0})
        f[ld.phase] += ld.cost_usd
        if ld.model.model not in f["models"]:
            f["models"].append(ld.model.model)
    return out


def phase_days(loads: list[Load], phase: str, rpd_override: int | None = None) -> int:
    """Quota days a phase needs: its slowest model decides. ``rpd_override`` replaces the daily
    request limit of every model that has one (the "what if the limit is lower" table)."""
    days = 0
    for m in by_model([ld for ld in loads if ld.phase == phase]).values():
        lim = m["model"].limits
        if rpd_override is not None and lim.rpd is not None:
            lim = lim.model_copy(update={"rpd": rpd_override})
        days = max(days, days_needed(m["calls"], m["input_tokens"] + m["output_tokens"], lim))
    return days


# ---------------------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------------------


def _prompt_tokens(tok: Tokenizer, version: str, *keys: str) -> int:
    return sum(tok.count(get_prompt(version, k)) for k in keys)


def arm_workload(name: str, arm: PipelineConfig, p: Any) -> dict[str, Any]:
    """What one run needs from the APIs (``p``: the planning assumptions)."""
    vision = arm.pipeline in ("B", "C")
    questions = math.ceil(p.goldset_size * p.vision_subset_share) if vision else p.goldset_size
    return {
        "arm": name,
        "pipeline": arm.pipeline,
        "questions": questions,
        "answer_role": arm.generation.model,
        "query_transform": arm.retrieval.query_transform,
        "judged": math.ceil(questions * p.judged_share),
        "cfg": arm,
    }


def sweep_arms(base: Path, cfg: PipelineConfig) -> list[dict[str, Any]]:
    """Base plus every arm file, with what each needs from the APIs."""
    return [
        arm_workload(name, arm, cfg.planning)
        for name, arm in [("base", cfg)]
        + [(f.stem, load_config(base, [f])) for f in list_ablation_files()]
    ]


def _sweep_prompts(cfg: PipelineConfig) -> tuple[int, int, int]:
    """Prompt tokens of an answer, the longest query transform and a judge call."""
    tok = Tokenizer(cfg.chunking.tokenizer)
    v_gen = cfg.generation.prompt_version
    answer = _prompt_tokens(tok, v_gen, "answer_system", "answer_user")
    transform = _prompt_tokens(tok, v_gen, "rewrite_system") + max(
        _prompt_tokens(tok, v_gen, k) for k in ("rewrite_user", "hyde_user", "multi_query_user")
    )
    judge = _prompt_tokens(tok, v_gen, "judge_system", "judge_user")
    return answer, transform, judge


def arm_loads(
    a: dict[str, Any], prompts: tuple[int, int, int], out_tok: dict[str, int]
) -> list[tuple[str, str, LLMModelConfig, int, int, int]]:
    """(stage, role, model, calls, input tokens, output tokens) of one run, upper bounds."""
    answer_prompt, transform_prompt, judge_prompt = prompts
    arm: PipelineConfig = a["cfg"]
    q = a["questions"]
    out = [
        (
            "ablation: answers",
            a["answer_role"],
            arm.answerer_model,
            q,
            q * _answer_input_tokens(arm, answer_prompt),
            _out(arm.answerer_model, q, out_tok["answer"]),
        )
    ]
    if a["query_transform"] != "none":
        tm = arm.models.llm(arm.retrieval.transform_model)
        out.append(
            (
                "ablation: query transforms",
                arm.retrieval.transform_model,
                tm,
                q,
                q * (transform_prompt + QUESTION_TOKENS),
                _out(tm, q, out_tok["query_transform"]),
            )
        )
    jm = arm.models.llm(arm.eval.judge)
    out.append(
        (
            "ablation: judge",
            arm.eval.judge,
            jm,
            a["judged"],
            a["judged"] * (judge_prompt + 3 * QUESTION_TOKENS),
            _out(jm, a["judged"], out_tok["judge"]),
        )
    )
    return out


def arm_cost_by_family(cfg: PipelineConfig, name: str, arm: PipelineConfig) -> dict[str, float]:
    """Upper-bound cost of one more run, per model family, at the configured prices."""
    out: dict[str, float] = {}
    a = arm_workload(name, arm, cfg.planning)
    for _stage, _role, model, _calls, t_in, t_out in arm_loads(
        a, _sweep_prompts(cfg), cfg.planning.output_tokens
    ):
        out[model.family] = out.get(model.family, 0.0) + cost_at_config_prices(model, t_in, t_out)
    return out


def demo_cost_by_family(cfg: PipelineConfig, questions: int = 1) -> dict[str, float]:
    """Upper-bound cost of the demo screenshot (``docrag demo-screenshot``, Session D): one
    answer with ``cfg`` (and its query transform, if it has one), at the same per-call bounds
    as the sweep's; nothing is judged."""
    a = {**arm_workload("demo", cfg, cfg.planning), "questions": questions, "judged": 0}
    out: dict[str, float] = {}
    for stage, _role, model, _calls, t_in, t_out in arm_loads(
        a, _sweep_prompts(cfg), cfg.planning.output_tokens
    ):
        if stage == "ablation: judge":
            continue
        out[model.family] = out.get(model.family, 0.0) + cost_at_config_prices(model, t_in, t_out)
    return out


def _answer_input_tokens(arm: PipelineConfig, prompt_tokens: int) -> int:
    """Upper bound per answer: the full context budget, the prompt, and every image slot."""
    model = arm.answerer_model
    images = 0
    if model.supports_images and arm.generation.include_page_crops:
        images = (
            min(arm.generation.max_crops, arm.vision.top_k_pages)
            if arm.pipeline == "B"
            else (arm.generation.max_crops if arm.pipeline == "C" else 0)
        )
    return (
        arm.generation.max_context_tokens
        + prompt_tokens
        + QUESTION_TOKENS
        + images * model.limits.image_tokens_estimate
    )


def build_plan(cfg: PipelineConfig, stats: CorpusStats, base: Path) -> QuotaPlan:
    p = cfg.planning
    out_tok = p.output_tokens
    tok = Tokenizer(cfg.chunking.tokenizer)
    v_ingest, v_gen = cfg.ingest.prompt_version, cfg.generation.prompt_version
    loads: list[Load] = []
    notes: list[str] = []

    # -- enrichment ---------------------------------------------------------------------
    chart = cfg.models.llm(cfg.ingest.chart_vlm)
    n_fig = stats.unique_figure_readings
    fig_in = chart.limits.image_tokens_estimate + _prompt_tokens(
        tok, v_ingest, "chart_system", "chart_user"
    )
    loads.append(
        Load(
            "enrichment: figure readings",
            PHASE_ENRICH,
            cfg.ingest.chart_vlm,
            chart,
            n_fig,
            n_fig * fig_in,
            _out(chart, n_fig, out_tok["figure_reading"]),
            f"{stats.figure_readings:,} figures above the size floor, {n_fig:,} distinct",
        )
    )
    table = cfg.models.llm(cfg.ingest.table_summarizer)
    n_tab = stats.unique_table_summaries
    share = n_tab / stats.table_summaries if stats.table_summaries else 0.0
    tab_in = round(stats.table_summary_input_tokens * share) + n_tab * _prompt_tokens(
        tok, v_ingest, "table_summary_system", "table_summary_user"
    )
    loads.append(
        Load(
            "enrichment: table summaries",
            PHASE_ENRICH,
            cfg.ingest.table_summarizer,
            table,
            n_tab,
            tab_in,
            _out(table, n_tab, out_tok["table_summary"]),
            f"{stats.table_summaries:,} qualifying tables, {n_tab:,} distinct; input measured",
        )
    )

    # -- question generation --------------------------------------------------------------
    qgen = cfg.models.llm(cfg.eval.question_generator)
    pages = sum(math.ceil(n / QUESTIONS_PER_PAGE) for n in plan_counts(p.candidates).values())
    per_page = stats.total["elements"] / stats.total["pages"] if stats.total.get("pages") else 0.0
    menu = round(per_page * MENU_LINE_CHARS / qgen.limits.chars_per_token_estimate)
    qgen_in = (
        qgen.limits.image_tokens_estimate
        + _prompt_tokens(tok, v_gen, "qgen_system", "qgen_user")
        + menu
    )
    loads.append(
        Load(
            f"question generation ({p.candidates} candidates)",
            PHASE_ENRICH,
            cfg.eval.question_generator,
            qgen,
            pages,
            pages * qgen_in,
            _out(qgen, pages, out_tok["question_generation"]),
            f"{QUESTIONS_PER_PAGE} questions per sampled page, one page image per call",
        )
    )

    # -- ablation sweep --------------------------------------------------------------------
    arms = sweep_arms(base, cfg)
    prompts = _sweep_prompts(cfg)
    sweep: dict[tuple[str, str], Load] = {}

    def add(
        stage: str, role: str, model: LLMModelConfig, calls: int, t_in: int, t_out: int
    ) -> None:
        key = (stage, model.usage_key)
        if key not in sweep:
            sweep[key] = Load(stage, PHASE_SWEEP, role, model, 0, 0, 0)
        sweep[key].calls += calls
        sweep[key].input_tokens += t_in
        sweep[key].output_tokens += t_out

    for a in arms:
        for load in arm_loads(a, prompts, out_tok):
            add(*load)
    n_arms = len(arms)
    n_vision = sum(1 for a in arms if a["pipeline"] in ("B", "C"))
    n_qt = sum(1 for a in arms if a["query_transform"] != "none")
    for ld in sweep.values():
        if ld.stage == "ablation: answers":
            ld.note = (
                f"{n_arms} runs x {p.goldset_size} questions ({n_vision} pipeline B/C runs on "
                f"the {p.vision_subset_share:.0%} vision subset); input = full context budget"
            )
        elif ld.stage == "ablation: query transforms":
            ld.note = f"{n_qt} arms, one call per question"
        else:
            ld.note = f"string answers only: at most {p.judged_share:.0%} of the questions per run"
        loads.append(ld)
    if stats.missing:
        notes.append(
            f"{len(stats.missing)} filings have no layout parse yet: enrichment counts are too low."
        )
    return QuotaPlan(Path(base).name, loads, arms, stats, cfg, notes)


# ---------------------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------------------


def _n(v: float | int | None) -> str:
    if v is None:
        return "-"
    return f"{round(v):,}"


def _duration(minutes: float) -> str:
    if minutes < 1:
        return "< 1 min"
    if minutes < 90:
        return f"{minutes:.0f} min"
    return f"{minutes / 60:.1f} h"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def _limits_text(lim: RateLimitConfig) -> str:
    parts = [
        f"{name} {_n(val)}"
        for name, val in (
            ("requests/s", lim.rps),
            ("requests/min", lim.rpm),
            ("requests/day", lim.rpd),
            ("tokens/min", lim.tpm),
            ("tokens/day", lim.tpd),
            ("tokens/month", lim.tpmo),
        )
        if val is not None
    ]
    return ", ".join(parts) if parts else "none configured"


def _split_over_days(calls: int, lim: RateLimitConfig, days: int) -> list[int]:
    """Requests per quota day when a block of ``calls`` runs as fast as the daily limit allows."""
    out = []
    left = calls
    for _ in range(days):
        today = left if lim.rpd is None else min(left, lim.rpd)
        out.append(today)
        left -= today
    return out


def _usd(v: float | None) -> str:
    if v is None:
        return "-"
    return f"-${-v:,.2f}" if v < 0 else f"${v:,.2f}"


def _est(usd: float | None) -> str:
    """Marks the part of a spend figure that was set by hand, not metered."""
    return f" (incl. ${usd:,.2f} est.)" if usd else ""


def _provider_costs(loads: list[Load], spend: dict[str, Any]) -> list[str]:
    """The per-provider table: the plan's upper bound next to what is spent and the ceilings
    (``spend`` is ``docrag.status.spend_status()``: merged ledger, both kinds of ceiling)."""
    fams = family_costs(loads)
    by_family = spend.get("by_family") or {}
    rows, over = [], []
    for fam in sorted(set(fams) | set(by_family)):
        f = fams.get(fam, {"models": [], PHASE_ENRICH: 0.0, PHASE_SWEEP: 0.0})
        total = f[PHASE_ENRICH] + f[PHASE_SWEEP]
        spent = (by_family.get(fam) or {}).get("spent_usd")
        estimated = (by_family.get(fam) or {}).get("estimated_usd")
        cap = (by_family.get(fam) or {}).get("ceiling_usd")
        left = None if cap is None else cap - (spent or 0.0) - total
        if left is not None and left < 0:
            over.append((fam, total, cap, spent or 0.0))
        rows.append(
            [
                f"`{fam}`",
                ", ".join(f"`{m}`" for m in f["models"]) or "-",
                _usd(f[PHASE_ENRICH]),
                _usd(f[PHASE_SWEEP]),
                _usd(total),
                _usd(spent) + _est(estimated),
                _usd(cap) if cap is not None else "none (total only)",
                "-" if left is None else (f"**{_usd(left)}**" if left < 0 else _usd(left)),
            ]
        )
    total = sum(ld.cost_usd for ld in loads)
    spent_all, cap_all = spend.get("spent_usd"), spend.get("ceiling_usd")
    left_all = None if cap_all is None else cap_all - (spent_all or 0.0) - total
    if left_all is not None and left_all < 0:
        over.append(("total", total, cap_all, spent_all or 0.0))
    rows.append(
        [
            "**all**",
            "",
            _usd(sum(f[PHASE_ENRICH] for f in fams.values())),
            _usd(sum(f[PHASE_SWEEP] for f in fams.values())),
            _usd(total),
            _usd(spent_all) + _est(spend.get("estimated_usd")),
            _usd(cap_all),
            "-" if left_all is None else _usd(left_all),
        ]
    )
    lines = [
        "## Cost per provider",
        "",
        "Upper bounds at the configured prices (every call, the full reasoning reserve, the "
        "worst-case answer context), next to the spend so far (the spend ledger, merged across "
        "this laptop and the Kaggle sessions) and the ceilings: `DOCRAG_SPEND_CEILING_BY_FAMILY_USD` "
        "per provider, inside `DOCRAG_SPEND_CEILING_USD`. A ceiling stops the run cleanly before "
        "the provider runs out of credit; finished calls stay cached.",
        "",
        _table(
            [
                "provider (family)",
                "models",
                "enrichment + questions",
                "ablation sweep",
                "total (upper bound)",
                "spent so far",
                "ceiling",
                "left after the plan",
            ],
            rows,
        ),
    ]
    if spend.get("estimates"):  # the table ends in a blank line
        lines += [
            "Spent so far includes amounts the meter missed, set by hand (not metered): "
            + "; ".join(estimate_text(e) for e in spend["estimates"])
            + ".",
            "",
        ]
    for fam, total_f, cap, spent_f in over:
        lines += [
            f"> **Worst case above a ceiling: `{fam}`.** The plan's upper bound ({_usd(total_f)}) "
            f"plus the spend so far ({_usd(spent_f)}) exceeds the ceiling ({_usd(cap)}). Real "
            "calls use far less than the reserved output, so this is not a forecast; the "
            "ceiling stops the run before it is crossed. The enrichment spend is measured when "
            "it runs, and `docrag ablate --dry-run` re-projects the sweep against what is left.",
            "",
        ]
    return lines


def render_plan(
    plan: QuotaPlan,
    index_plan: dict[str, Any] | None = None,
    spend: dict[str, Any] | None = None,
) -> str:
    cfg, p, loads = plan.cfg, plan.cfg.planning, plan.loads
    models = by_model(loads)
    d_enrich, d_sweep = phase_days(loads, PHASE_ENRICH), phase_days(loads, PHASE_SWEEP)
    unconfirmed = [m["model"].model for m in models.values() if not m["model"].limits.confirmed]
    cost = sum(ld.cost_usd for ld in loads)
    priced = sorted({ld.model.model for ld in loads if ld.cost_usd > 0})
    cost_text = (
        f"API cost at the configured prices: **${cost:,.2f}**, all of it on "
        + ", ".join(f"`{m}`" for m in priced)
        + " (upper bound: every call, the full reasoning reserve, worst-case answer context)."
        if cost > 0
        else "API cost at the configured prices: $0."
    )
    lines = [
        "# Quota plan",
        "",
        f"Generated by `docrag quota-plan` from `configs/{plan.base_name}`, the real corpus "
        "statistics (`results/tables/corpus_stats.md`) and the ablation arm files. Regenerate "
        "it after changing any limit; do not edit it by hand.",
        "",
        f"**Bottom line: {d_enrich + d_sweep} quota days** ({d_enrich} for enrichment + question "
        f"generation, {d_sweep} for the ablation sweep), plus your review time and the CPU-bound "
        f"steps listed at the end. {cost_text}",
        "",
    ]
    if unconfirmed:
        lines += [
            "> **Limits not confirmed.** The limits of "
            + ", ".join(f"`{m}`" for m in unconfirmed)
            + " are placeholders (published or commonly reported values), not numbers read "
            "from your account. Check them in the provider consoles, correct `models.<role>.limits` in "
            f"`configs/{plan.base_name}`, set `confirmed: true`, and regenerate this plan. The "
            "sensitivity table below shows how the plan changes if the daily limit is lower.",
            "",
        ]
    for note in plan.notes:
        lines += [f"> **Note.** {note}", ""]

    lines += ["## Limits used", ""]
    lines.append(
        _table(
            ["model", "roles", "limits", "daily reset", "confirmed"],
            [
                [
                    f"`{m['model'].model}`",
                    ", ".join(
                        sorted(
                            r for r in cfg.models.llm_keys() if cfg.models.llm(r).usage_key == key
                        )
                    ),
                    _limits_text(m["model"].limits),
                    f"{m['model'].limits.daily_reset_time} {m['model'].limits.daily_reset_tz}"
                    if (m["model"].limits.rpd or m["model"].limits.tpd)
                    else "no daily limit",
                    "yes" if m["model"].limits.confirmed else "**no**",
                ]
                for key, m in models.items()
            ],
        )
    )

    lines += [
        "## Stages",
        "",
        "Calls are upper bounds (identical requests are served once from the content cache). "
        '"Pacing" is the minimum wall-clock time the per-second and per-minute limits impose, '
        "before provider latency.",
        "",
    ]
    rows = []
    for ld in loads:
        lim = ld.model.limits
        rows.append(
            [
                ld.stage,
                f"`{ld.model.model}` ({ld.role})",
                _n(ld.calls),
                _n(ld.input_tokens),
                _n(ld.output_tokens),
                str(days_needed(ld.calls, ld.tokens, lim)),
                _duration(pacing_minutes(ld.calls, ld.tokens, lim)),
                ld.note,
            ]
        )
    for stage, sample in (
        ("judge validation", p.judge_validation_sample),
        ("chart labeling", p.chart_label_sample),
    ):
        rows.append(
            [
                stage,
                "none (human labeling)",
                "0",
                "0",
                "0",
                "0",
                "-",
                f"you label {sample} stored items; no API calls",
            ]
        )
    lines.append(
        _table(
            [
                "stage",
                "model (role)",
                "calls",
                "input tokens",
                "output tokens",
                "quota days",
                "pacing",
                "basis",
            ],
            rows,
        )
    )

    lines += ["## Totals per model", ""]
    rows = []
    for m in models.values():
        lim = m["model"].limits
        tokens = m["input_tokens"] + m["output_tokens"]
        monthly = f"{tokens / lim.tpmo:.2%} of the monthly token quota" if lim.tpmo else "-"
        daily = f"{m['calls'] / lim.rpd:.1f} days of requests" if lim.rpd else "no daily limit"
        model_cost = cost_at_config_prices(m["model"], m["input_tokens"], m["output_tokens"])
        rows.append(
            [
                f"`{m['model'].model}`",
                _n(m["calls"]),
                _n(m["input_tokens"]),
                _n(m["output_tokens"]),
                daily,
                monthly,
                f"${model_cost:,.2f}",
            ]
        )
    lines.append(
        _table(
            [
                "model",
                "calls",
                "input tokens",
                "output tokens",
                "vs daily limit",
                "vs monthly limit",
                "cost at configured prices",
            ],
            rows,
        )
    )

    if spend is not None:
        lines += _provider_costs(loads, spend)

    lines += _calendar(plan, d_enrich, d_sweep)

    scen = [s for s in p.rpd_scenarios]
    limited = [m["model"].model for m in models.values() if m["model"].limits.rpd is not None]
    if scen and limited:
        lines += [
            "## If the daily request limit is lower",
            "",
            "Quota days per phase if "
            + ", ".join(f"`{m}`" for m in limited)
            + " allowed this many requests per day:",
            "",
            _table(
                ["requests/day", "enrichment + question generation", "ablation sweep", "total"],
                [
                    [
                        _n(s),
                        str(phase_days(loads, PHASE_ENRICH, s)),
                        str(phase_days(loads, PHASE_SWEEP, s)),
                        str(phase_days(loads, PHASE_ENRICH, s) + phase_days(loads, PHASE_SWEEP, s)),
                    ]
                    for s in scen
                ],
            ),
            "Below roughly 250 requests/day the sweep is no longer practical on this model: "
            "pick another judge model (a config change) rather than waiting weeks.",
            "",
        ]

    lines += [
        "## Not limited by API quota",
        "",
        "These decide the calendar more than the quotas do:",
        "",
        f"* **Goldset review (you).** {p.candidates} candidates to accept, edit or reject in "
        f"`docrag eval-review`; the sweep is planned for {p.goldset_size} verified questions.",
        *_index_lines(index_plan, p.vision_subset_share),
        f"* **Chart labels and judge validation (you).** {p.chart_label_sample} charts and "
        f"{p.judge_validation_sample} judged answers, labeled by hand; no API calls.",
        "",
        "## Assumptions",
        "",
        f"* Goldset of {p.goldset_size} questions; {len(plan.arms)} runs (base + "
        f"{len(plan.arms) - 1} arm files, including the naive baseline).",
        f"* At most {p.judged_share:.0%} of the questions have a string answer and reach the "
        "LLM judge; numeric, boolean and unanswerable questions are scored without it.",
        "* Answer input is the worst case (full context budget, every image slot filled); "
        "real prompts are shorter. Output tokens per call are the `planning.output_tokens` "
        "estimates and include thinking tokens for models that always think.",
        f"* Token counts use `{cfg.chunking.tokenizer}` as a stand-in for each provider's own "
        "tokenizer (expect differences of 10-20%).",
        "* `docrag check-models` adds at most 10 requests once; it is not counted above.",
        "",
    ]
    return "\n".join(lines)


def _hours(seconds: float | None) -> str:
    if seconds is None:
        return "not measured"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def _index_lines(ip: dict[str, Any] | None, vision_share: float) -> list[str]:
    """The CPU side of the calendar, from ``results/tables/index_plan.json`` when present."""
    if not ip:
        return [
            "* **Text indexes (CPU).** One index per distinct index signature (chunking, table "
            "representation, chart handling and embedder arms each need their own); embeddings "
            "are content-cached, so chunks shared between arms are embedded once. Run "
            "`docrag index-plan --measure` for the measured speed and the projected CPU time.",
            "* **Vision index (CPU).** ColSmol-256M measured at about 30-60 s/page on this CPU "
            "(PROGRESS.md D12), so pipelines B and C run on a document subset "
            f"(planned here as {vision_share:.0%} of the goldset questions).",
        ]
    pr, speed, disk = ip["projection"], ip.get("speed", {}), ip.get("disk", {})
    rates = []
    for name, w in ip["embedders"].items():
        sp = (speed.get(name) or {}).get("chunks") or {}
        if sp:
            rates.append(
                f"{name} {sp['tokens_per_s']:,.0f} tokens/s ({sp['texts_per_s']:.2f} chunks/s; "
                f"{_n(w['distinct_chunks'])} distinct chunks and {_n(w['distinct_sentences'])} "
                f"sentences to embed: {_hours(pr['embedders'][name]['seconds'])})"
            )
    measured = (
        f"Measured on this CPU ({speed.get('measured_at', '?')}, {speed.get('sample', '?')} "
        "sampled chunks): " + "; ".join(rates) + "."
        if rates
        else "Embedding speed not measured yet (`docrag index-plan --measure`)."
    )
    per_page = pr["vision_seconds"] / max(1, pr["vision_pages"])
    return [
        f"* **Text indexes (CPU).** {len(ip['indexes'])} distinct text indexes serve the "
        f"{sum(len(i['arms']) for i in ip['indexes'])} pipeline A/C runs ({_n(pr['points'])} "
        "points). Embeddings are content-cached by (model, text), so chunks shared between "
        f"arms are embedded once. {measured} **Projected embedding CPU time: "
        f"{_hours(pr['embedding_seconds'])}**, plus Qdrant writes "
        f"({_hours(pr['qdrant_write_seconds_index_root'])} at `{disk.get('index_root', '?')}`, "
        f"{_hours(pr['qdrant_write_seconds_temp'])} on an SSD). Disk: "
        f"{pr['text_disk_bytes'] / 1e9:.1f} GB. Details: `results/tables/index_plan.md`.",
        f"* **Vision index (CPU).** {_n(pr['vision_pages'])} pages "
        f"({ip['vision']['subset_basis']}) at about {per_page:.0f} s/page "
        f"(ColSmol-256M, PROGRESS.md D12): {_hours(pr['vision_seconds'])}; "
        f"{pr['vision_disk_bytes'] / 1e9:.1f} GB.",
    ]


def _calendar(plan: QuotaPlan, d_enrich: int, d_sweep: int) -> list[str]:
    cfg, p, loads = plan.cfg, plan.cfg.planning, plan.loads
    lines = [
        "## Suggested order, day by day",
        "",
        'A "quota day" is one daily-limit period of the model that limits the phase. When a '
        "model's daily quota is used the command stops with the reset time; run the same "
        "command again after it. Finished work is never repeated.",
        "",
    ]
    rows: list[list[str]] = [
        [
            "0",
            "Setup: keys in `.env`, verify model ids, confirm limits in the consoles",
            "`uv run docrag check-models`",
            "at most 10 requests in total",
        ]
    ]
    day = 0
    for phase, days, title, command in (
        (
            PHASE_ENRICH,
            d_enrich,
            "Real enrichment, then candidate questions",
            "`uv run docrag ingest`, then `uv run docrag eval-candidates`",
        ),
        (
            PHASE_SWEEP,
            d_sweep,
            "Ablation sweep (answers, query transforms, judge)",
            "`uv run python scripts/run_ablations.py`",
        ),
    ):
        per_model = by_model([ld for ld in loads if ld.phase == phase])
        splits = {
            key: _split_over_days(m["calls"], m["model"].limits, days)
            for key, m in per_model.items()
        }
        for i in range(days):
            day += 1
            usage = "; ".join(
                f"`{m['model'].model}`: {_n(splits[key][i])} requests"
                + (f" of {_n(m['model'].limits.rpd)}/day" if m["model"].limits.rpd else "")
                for key, m in per_model.items()
                if splits[key][i]
            )
            label = title if days == 1 else f"{title} (day {i + 1} of {days})"
            rows.append([str(day), label, command if i == 0 else "same command again", usage])
        if phase == PHASE_ENRICH:
            rows.append(
                [
                    "then",
                    f"Review {p.candidates} candidates into the goldset; build indexes; "
                    f"label {p.chart_label_sample} charts",
                    "`uv run docrag eval-review`, `uv run docrag index --all-arms`, "
                    "`uv run docrag chart-label`",
                    "no API calls (your time and CPU time)",
                ]
            )
    rows.append(
        [
            "last",
            f"Judge validation ({p.judge_validation_sample} labels) and report",
            "`uv run docrag judge-validate`, `uv run docrag report`",
            "no API calls",
        ]
    )
    lines.append(_table(["quota day", "what", "commands", "API usage that day"], rows))
    judge = cfg.models.llm(cfg.eval.judge)
    if judge.limits.rpd is not None:
        reset = next_daily_reset(judge.limits, time.time())
        lines += [
            f"The judge (`{judge.model}`) runs inside every evaluation run, so its daily limit "
            "is what stops the sweep; answers already generated stay cached and are not "
            f"requested again on the next day. Its quota day currently starts at "
            f"{format_local(reset).split(' ', 1)[1]} ({judge.limits.daily_reset_time} "
            f"{judge.limits.daily_reset_tz}).",
            "",
        ]
    lines += [
        "Before the sweep, also run `uv run docrag ingest --arm naive_baseline` once: the "
        "naive baseline uses its own PyMuPDF text dump (minutes of CPU, no API calls).",
        "",
    ]
    return lines


def write_plan(plan: QuotaPlan, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or (get_settings().results_dir / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "quota_plan.md"
    from docrag.index.index_plan import load_index_plan
    from docrag.status import spend_status

    text = render_plan(plan, load_index_plan(out_dir / "index_plan.json"), spend_status())
    path.write_text(text, encoding="utf-8", newline="\n")
    return path

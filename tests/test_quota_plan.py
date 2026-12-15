"""`docrag quota-plan`: limit arithmetic, workload per stage and the rendered plan."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import (
    DEFAULT_BASE_CONFIG,
    PAID_BASE_CONFIG,
    RateLimitConfig,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.eval.quota_plan import (
    PHASE_ENRICH,
    PHASE_SWEEP,
    build_plan,
    by_model,
    days_needed,
    family_costs,
    pacing_minutes,
    phase_days,
    render_plan,
    sweep_arms,
    write_plan,
)
from docrag.ingest.corpus_stats import collect_corpus_stats
from docrag.schemas import ParsedDocument
from docrag.status import spend_status
from tests.test_corpus_stats import _corpus


def test_days_needed_and_pacing() -> None:
    gemini = RateLimitConfig(rpm=15, rpd=1000, tpm=250_000)
    assert days_needed(0, 0, gemini) == 0
    assert days_needed(1000, 10, gemini) == 1 and days_needed(1001, 10, gemini) == 2
    assert days_needed(50, 2_500_000, RateLimitConfig(tpd=1_000_000)) == 3
    assert days_needed(10**6, 10**9, RateLimitConfig()) == 1  # no daily limit
    assert pacing_minutes(150, 1000, gemini) == pytest.approx(10.0)  # rpm binds
    assert pacing_minutes(10, 1_000_000, gemini) == pytest.approx(4.0)  # tpm binds
    assert pacing_minutes(120, 0, RateLimitConfig(rps=1)) == pytest.approx(2.0)
    assert pacing_minutes(120, 0, RateLimitConfig()) == 0.0


def test_planning_assumptions_do_not_change_hashes() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    other = load_config(
        DEFAULT_BASE_CONFIG,
        inline={"planning.goldset_size": 90, "planning.output_tokens.answer": 999},
    )
    assert other.planning.goldset_size == 90
    assert other.run_hash() == base.run_hash()
    assert other.index_signature() == base.index_signature()


def test_sweep_arms_cover_base_and_every_arm_file() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    arms = {a["arm"]: a for a in sweep_arms(DEFAULT_BASE_CONFIG, cfg)}
    assert set(arms) == {"base"} | {f.stem for f in list_ablation_files()}
    p = cfg.planning
    assert arms["base"]["questions"] == p.goldset_size
    bc = math.ceil(p.goldset_size * p.vision_subset_share)  # all 150 since D41 (was 25%, D12)
    assert arms["pipeline_B"]["questions"] == arms["pipeline_C"]["questions"] == bc
    assert arms["qt_hyde"]["query_transform"] == "hyde"
    assert arms["generator_alt"]["answer_role"] == "generator_alt"
    assert arms["base"]["judged"] == 60  # 40% of 150


def test_plan_workload_matches_the_corpus_and_the_arms(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    stats = collect_corpus_stats(cfg)
    plan = build_plan(cfg, stats, DEFAULT_BASE_CONFIG)
    loads = {(ld.stage.split(" (")[0], ld.model.model): ld for ld in plan.loads}
    small, large = cfg.models.llm("answerer").model, cfg.models.llm("generator_alt").model
    gemini = cfg.models.llm("judge").model
    flash = cfg.models.llm("chart_vlm").model  # figures: the stronger Flash model

    figures = loads[("enrichment: figure readings", flash)]
    assert figures.calls == stats.unique_figure_readings == 1 and figures.phase == PHASE_ENRICH
    assert figures.input_tokens > cfg.models.llm("chart_vlm").limits.image_tokens_estimate
    tables = loads[("enrichment: table summaries", small)]
    assert tables.calls == stats.unique_table_summaries == 2
    assert tables.input_tokens > stats.table_summary_input_tokens  # measured tables + prompts
    assert loads[("question generation", gemini)].calls == 132  # 260 candidates, 2 per page

    arms = plan.arms
    n_small = sum(a["questions"] for a in arms if a["answer_role"] == "answerer")
    bc = math.ceil(150 * cfg.planning.vision_subset_share)
    # pipeline_B, pipeline_C and vision_colqwen (D59) answer the vision subset only
    assert loads[("ablation: answers", small)].calls == n_small == 23 * 150 + 3 * bc - 150
    assert loads[("ablation: answers", large)].calls == 150
    assert loads[("ablation: query transforms", small)].calls == 3 * 150
    assert loads[("ablation: judge", gemini)].calls == sum(a["judged"] for a in arms)
    # pipeline B answers budget the page images, pipeline A answers do not
    per_answer = loads[("ablation: answers", small)].input_tokens / n_small
    assert per_answer > cfg.generation.max_context_tokens

    totals = by_model(plan.loads)
    assert totals[cfg.models.llm("judge").usage_key]["calls"] == 132 + sum(
        a["judged"] for a in arms
    )
    assert totals[cfg.models.llm("chart_vlm").usage_key]["calls"] == 1
    judge_rpd = cfg.models.llm("judge").limits.rpd
    assert phase_days(plan.loads, PHASE_ENRICH) == 1
    assert phase_days(plan.loads, PHASE_SWEEP) == -(-1560 // judge_rpd)  # judge calls
    assert phase_days(plan.loads, PHASE_SWEEP, rpd_override=100) == 16
    assert phase_days(plan.loads, PHASE_ENRICH, rpd_override=100) == 2


def test_rendered_plan(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    plan = build_plan(cfg, collect_corpus_stats(cfg), DEFAULT_BASE_CONFIG)
    md = render_plan(plan)
    for heading in (
        "# Quota plan",
        "## Limits used",
        "## Stages",
        "## Totals per model",
        "## Suggested order, day by day",
        "## If the daily request limit is lower",
        "## Not limited by API quota",
        "## Assumptions",
    ):
        assert heading in md, heading
    days = phase_days(plan.loads, PHASE_ENRICH) + phase_days(plan.loads, PHASE_SWEEP)
    assert f"**Bottom line: {days} quota days**" in md
    # base.yaml's limits are all confirmed (AI Studio, Mistral's headers); an unconfirmed one
    # is flagged
    assert "Limits not confirmed" not in md
    for role in ("answerer", "table_llm", "transform_llm"):
        cfg.models.llm(role).limits.confirmed = False
    flagged = render_plan(build_plan(cfg, collect_corpus_stats(cfg), DEFAULT_BASE_CONFIG))
    assert "Limits not confirmed" in flagged and "| **no** |" in flagged
    for stage in (
        "enrichment: figure readings",
        "enrichment: table summaries",
        "question generation (260 candidates)",
        "ablation: answers",
        "ablation: query transforms",
        "ablation: judge",
        "judge validation",
        "chart labeling",
    ):
        assert f"| {stage} |" in md, stage
    assert "docrag ingest --arm naive_baseline" in md
    path = write_plan(plan, tmp_path / "tables")
    assert path.name == "quota_plan.md"
    assert path.read_text(encoding="utf-8") == render_plan(plan, None, spend_status())
    assert "## Cost per provider" not in md  # only with the spend ledger

    data = cfg.model_dump(mode="json")
    for role in cfg.models.llm_keys():
        data["models"][role]["limits"]["confirmed"] = True
    base = tmp_path / "confirmed.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert "Limits not confirmed" not in render_plan(
        build_plan(load_config(base), plan.stats, base)
    )


def test_lower_daily_limit_lengthens_the_plan(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    data = cfg.model_dump(mode="json")
    for role in ("chart_vlm", "question_generator", "judge"):
        data["models"][role]["limits"]["rpd"] = 500
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = CliRunner().invoke(app, ["quota-plan", "--base", str(base)])
    assert result.exit_code == 0, result.output
    assert "quota days: 1 (enrichment + questions) + 4 (sweep) = 5" in result.output
    md = (get_settings().results_dir / "tables" / "quota_plan.md").read_text(encoding="utf-8")
    assert "**Bottom line: 5 quota days**" in md and "requests/day 500" in md
    assert "(day 2 of 4)" in md and "same command again" in md


def test_paid_base_has_no_quota_days_beyond_one_per_phase(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    free = _corpus(parsed_doc, tmp_path)
    paid = load_config(PAID_BASE_CONFIG, inline={"corpus.manifest": free.corpus.manifest})
    plan = build_plan(paid, collect_corpus_stats(free), PAID_BASE_CONFIG)
    assert phase_days(plan.loads, PHASE_ENRICH) == phase_days(plan.loads, PHASE_SWEEP) == 1
    md = render_plan(plan)
    assert "none configured" in md and "If the daily request limit is lower" not in md


def test_cost_per_provider_against_the_ceilings(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = _corpus(parsed_doc, tmp_path)
    plan = build_plan(cfg, collect_corpus_stats(cfg), DEFAULT_BASE_CONFIG)
    fams = family_costs(plan.loads)
    assert set(fams) == {"google", "mistral"}
    assert "gemini-3.5-flash-lite" in fams["google"]["models"]
    google = fams["google"][PHASE_ENRICH] + fams["google"][PHASE_SWEEP]
    mistral = fams["mistral"][PHASE_ENRICH] + fams["mistral"][PHASE_SWEEP]
    assert google > 0 and mistral > 0
    assert google + mistral == pytest.approx(sum(ld.cost_usd for ld in plan.loads))

    roomy = {
        "ceiling_usd": 100.0,
        "spent_usd": 0.5,
        "by_family": {
            "google": {"spent_usd": 0.5, "ceiling_usd": 50.0},
            "mistral": {"spent_usd": 0.0, "ceiling_usd": 40.0},
        },
    }
    md = render_plan(plan, spend=roomy)
    assert "## Cost per provider" in md and "Worst case above a ceiling" not in md
    assert (
        "| `google` | " in md
        and f"${google:,.2f} | $0.50 | $50.00 | ${50 - 0.5 - google:,.2f} |" in md
    )
    assert "| **all** |  | " in md

    tight = {
        **roomy,
        "by_family": {**roomy["by_family"], "google": {"spent_usd": 0.5, "ceiling_usd": 0.5}},
    }
    md = render_plan(plan, spend=tight)
    assert "Worst case above a ceiling: `google`" in md and "`mistral`." not in md
    assert f"**-${google:,.2f}** |" in md

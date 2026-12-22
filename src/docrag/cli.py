"""DocRAG command-line interface (``uv run docrag ...``).

Heavy modules are imported inside each command so the CLI stays fast and works before
optional runtime dependencies (models, API keys) are configured.
"""

from __future__ import annotations

import functools
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.table import Table

from docrag.config import (
    ABLATIONS_DIR,
    DEFAULT_BASE_CONFIG,
    SERVE_CONFIG,
    PipelineConfig,
    arm_factor,
    diff_factors,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.utils.logging import (
    command_log_path,
    configure_logging,
    get_console,
    write_log_header,
)

app = typer.Typer(
    help="DocRAG: multimodal RAG over documents with tables and charts.", no_args_is_help=True
)
config_app = typer.Typer(help="Inspect resolved configs and run hashes.")
app.add_typer(config_app, name="config")
kaggle_app = typer.Typer(
    help="Run the heavy steps on Kaggle: datasets, push, status, fetch (docs/KAGGLE.md)."
)
app.add_typer(kaggle_app, name="kaggle")
console = get_console()
READ_ONLY_COMMANDS = frozenset({"status"})
EXIT_CODE_SPEND_CEILING = 2  # same as scripts/run_ablations.py
EXIT_CODE_RUNS_FAILED = 5  # ablate: some runs failed, the others were saved (D60)

ArmOpt = Annotated[
    str | None,
    typer.Option("--arm", "-a", help="Ablation arm name (file stem in configs/ablations/)."),
]
BaseOpt = Annotated[Path, typer.Option("--base", help="Base config YAML.")]
LimitOpt = Annotated[int | None, typer.Option("--limit", "-n", help="Process at most N documents.")]
WorkersOpt = Annotated[
    int | None,
    typer.Option(
        "--workers",
        min=1,
        help="Questions evaluated at once (default: eval.workers). Results are the same for "
        "any value; API calls stay within each provider's limits.max_concurrency.",
    ),
]
IngestWorkersOpt = Annotated[
    int | None,
    typer.Option(
        "--workers",
        min=1,
        help="Table summaries and figure readings made at once (default: ingest.workers). "
        "Results are the same for any value; API calls stay within each provider's "
        "limits.max_concurrency.",
    ),
]
SetOpt = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Inline override key=value (dotted keys, YAML values)."),
]


def _resolve(
    arm: str | None, base: Path, sets: list[str] | None, limit: int | None = None
) -> PipelineConfig:
    overrides: list[str | Path] = []
    if arm:
        p = Path(arm)
        if not p.exists():
            p = ABLATIONS_DIR / f"{arm}.yaml"
        if not p.exists():
            raise typer.BadParameter(f"arm {arm!r} not found (looked for {p})")
        overrides.append(p)
    inline = _parse_sets(sets)
    if limit is not None:
        inline["corpus.limit"] = limit
    return load_config(base, overrides, inline)


def _parse_sets(sets: list[str] | None) -> dict[str, object]:
    """``--set key=value`` options as a dotted-key dict (values parsed as YAML)."""
    import yaml

    inline: dict[str, object] = {}
    for kv in sets or []:
        if "=" not in kv:
            raise typer.BadParameter(f"--set expects key=value, got {kv!r}")
        k, v = kv.split("=", 1)
        inline[k.strip()] = yaml.safe_load(v)
    return inline


@app.callback()
def _main(
    ctx: typer.Context,
    log_level: Annotated[
        str | None, typer.Option(help="Log level (default: DOCRAG_LOG_LEVEL).")
    ] = None,
    json_logs: Annotated[bool, typer.Option(help="Emit JSON lines instead of rich logs.")] = False,
) -> None:
    settings = get_settings()
    command = ctx.invoked_subcommand
    # `status` is strictly read-only, so it is the one command that writes no log file.
    log_file = (
        command_log_path(command, settings.results_dir / "logs")
        if command is not None and command not in READ_ONLY_COMMANDS
        else None
    )
    configure_logging(
        log_level or settings.docrag_log_level,
        json_logs or settings.docrag_log_json,
        force=True,
        log_file=log_file,
    )
    write_log_header(f"docrag {' '.join(sys.argv[1:])}")


# ---------------------------------------------------------------------------------------
# Phase 0
# ---------------------------------------------------------------------------------------


@app.command()
def env(out: Annotated[Path | None, typer.Option(help="Where to write env.json")] = None) -> None:
    """Detect the hardware/software profile and write results/env.json."""
    from docrag.utils.env import write_env_json

    path = write_env_json(out)
    data = json.loads(path.read_text(encoding="utf-8"))
    t = Table(title=f"Environment profile: {data['profile']}")
    t.add_column("item")
    t.add_column("value")
    t.add_row("python", data["python"])
    t.add_row("cpu", f"{data['cpu']['model']} x{data['cpu']['logical_cores']}")
    t.add_row("memory", json.dumps(data["memory"]))
    gpu = data["gpu"]
    t.add_row(
        "gpu",
        f"{gpu.get('name', 'none')} vram={gpu.get('vram_total_mb', 0)}MB "
        f"torch_cuda={gpu.get('torch_cuda_available')}",
    )
    t.add_row("docker", json.dumps(data["docker"]))
    t.add_row(
        "disk free", f"{data['disk']['free_gb']} GB (enough={data['disk']['enough_for_plan']})"
    )
    console.print(t)
    console.print(f"wrote {path}")


@config_app.command("show")
def config_show(
    arm: ArmOpt = None, base: BaseOpt = DEFAULT_BASE_CONFIG, set_: SetOpt = None
) -> None:
    """Print the resolved config and its run hash."""
    cfg = _resolve(arm, base, set_)
    console.print_json(json.dumps(cfg.model_dump(mode="json")))
    console.print(f"run_hash={cfg.run_hash()} index_signature={cfg.index_signature()}")


@config_app.command("arms")
def config_arms(base: BaseOpt = DEFAULT_BASE_CONFIG) -> None:
    """List all ablation arms with the single factor each one varies (validates one-factor rule)."""
    base_cfg = load_config(base)
    t = Table(title="Ablation arms")
    for col in ("arm", "factor", "changed keys", "run_hash"):
        t.add_column(col)
    bad = 0
    for f in list_ablation_files():
        cfg = load_config(base, [f])
        if cfg.run.arm_kind == "baseline":
            t.add_row(
                cfg.run.name, "[baseline]", ", ".join(diff_factors(base_cfg, cfg)), cfg.run_hash()
            )
            continue
        try:
            factor = arm_factor(base, base_cfg, cfg)
            ref = cfg.run.reference
            changed = ", ".join(diff_factors(base_cfg, cfg)) + (f" (vs {ref})" if ref else "")
            t.add_row(cfg.run.name, factor, changed, cfg.run_hash())
        except ValueError as e:
            bad += 1
            t.add_row(cfg.run.name, "[red]INVALID[/red]", str(e), "")
    console.print(t)
    if bad:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------------------
# Phase 1+
# ---------------------------------------------------------------------------------------


@app.command()
def acquire(
    limit: LimitOpt = None,
    plan: Annotated[Path, typer.Option(help="Corpus plan YAML")] = Path("configs/corpus.yaml"),
    force: Annotated[bool, typer.Option(help="Re-download even if the PDF exists")] = False,
    rerender: Annotated[
        bool,
        typer.Option(
            help="Print the filings in the manifest to PDF again with the encoding fix; ids stay "
            "the same, old PDFs and page images are moved to _old folders (resumable)"
        ),
    ] = False,
    redownload: Annotated[
        bool, typer.Option(help="With --rerender: fetch each filing's HTML from EDGAR again")
    ] = False,
) -> None:
    """Download SEC 10-K filings from EDGAR and convert them to PDF."""
    from docrag.ingest.acquire import acquire_corpus, rerender_corpus

    if redownload and not rerender:
        raise typer.BadParameter("--redownload only applies together with --rerender")
    if rerender:
        rerender_corpus(plan_path=plan, limit=limit, redownload=redownload)
        return
    acquire_corpus(plan_path=plan, limit=limit, force=force)


@app.command()
def ingest(
    arm: ArmOpt = None,
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    limit: LimitOpt = None,
    set_: SetOpt = None,
    stub: Annotated[bool, typer.Option(help="Use the stub LLM/VLM (no API calls)")] = False,
    force: Annotated[bool, typer.Option(help="Re-parse even if cached")] = False,
    workers: IngestWorkersOpt = None,
) -> None:
    """Parse the corpus (render, layout, tables, figures) into typed elements."""
    from docrag.ingest.pipeline import ingest_corpus

    cfg = _resolve(arm, base, set_, limit)
    ingest_corpus(cfg, stub=stub, force=force, workers=workers)


@app.command()
def index(
    arm: ArmOpt = None,
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    limit: LimitOpt = None,
    set_: SetOpt = None,
    stub: Annotated[bool, typer.Option(help="Use the offline hash embedder")] = False,
    force: Annotated[bool, typer.Option(help="Rebuild even if present")] = False,
    all_arms: Annotated[
        bool,
        typer.Option(
            "--all-arms",
            help="Build every text and vision index the sweep needs (base + all arm files), "
            "skipping the ones already built; resumable",
        ),
    ] = False,
    keep_going: Annotated[
        bool,
        typer.Option(
            "--keep-going",
            help="A failed build exits with 5 instead of 1: the Kaggle runner then goes on to "
            "the next step (D72)",
        ),
    ] = False,
) -> None:
    """Chunk, embed and store the parsed corpus for the given config (text + vision as needed)."""
    if keep_going:
        try:
            _index(arm, base, limit, set_, stub, force, all_arms)
        except Exception as e:
            console.print(f"index FAILED: {type(e).__name__}: {e}", markup=False)
            raise SystemExit(EXIT_CODE_RUNS_FAILED) from None
        return
    _index(arm, base, limit, set_, stub, force, all_arms)


def _index(
    arm: str | None,
    base: Path,
    limit: int | None,
    set_: list[str] | None,
    stub: bool,
    force: bool,
    all_arms: bool,
) -> None:
    from docrag.eval.runner import ensure_indexes
    from docrag.index.store import build_index
    from docrag.ingest.pipeline import load_parsed_corpus

    if all_arms:
        if arm:
            raise typer.BadParameter("--all-arms builds every arm's indexes; drop --arm")
        from docrag.index.index_plan import sweep_configs

        built: dict[str, dict[str, object]] = {}
        for name, cfg in sweep_configs(base):
            if limit is not None or set_:
                cfg = _resolve(None if name == "base" else name, base, set_, limit)
            keys = []
            if cfg.pipeline in ("A", "C"):
                keys.append(f"text {cfg.index_signature()}")
            if cfg.pipeline in ("B", "C"):
                keys.append(f"vision {cfg.vision_index_signature()}")
            if all(k in built for k in keys):
                continue
            from docrag.utils.budget import check_deadline

            check_deadline(f"index --all-arms (before {name})")
            console.print(f"indexes for {name}: {', '.join(keys)}", markup=False)
            meta, vmeta = ensure_indexes(cfg, stub=stub)
            for k in keys:
                built[k] = (vmeta if k.startswith("vision") else meta) or {}
        console.print_json(json.dumps(built, default=str))
        return
    cfg = _resolve(arm, base, set_, limit)
    if force:
        build_index(cfg, load_parsed_corpus(cfg, stub=stub), stub=stub, force=True)
    meta, vmeta = ensure_indexes(cfg, stub=stub)
    console.print_json(json.dumps({"text": meta, "vision": vmeta}, default=str))


@app.command("index-plan")
def index_plan_cmd(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    set_: SetOpt = None,
    measure: Annotated[
        bool,
        typer.Option(
            help="Time each embedder on this CPU (loads, and on first use downloads, the models); "
            "without it the last measurement is reused"
        ),
    ] = False,
) -> None:
    """CPU time and disk for every index the sweep needs -> results/tables/index_plan.{json,md}."""
    from docrag.index.index_plan import (
        count_workload,
        load_index_plan,
        measure_embedders,
        plan_to_dict,
        probe_disk,
        save_speed,
        write_index_plan,
    )

    inline = _parse_sets(set_)
    cfg = load_config(base, inline=inline)
    plan = count_workload(base, inline)
    previous = load_index_plan() or {}
    if measure:
        plan.speed = measure_embedders(base, inline=inline, on_result=save_speed)
    else:
        plan.speed = previous.get("speed", {})
    plan.disk = probe_disk()
    d = plan_to_dict(plan, cfg.planning.colsmol_seconds_per_page)
    for path in write_index_plan(d):
        console.print(f"wrote {path}")
    p = d["projection"]
    secs = p["embedding_seconds"]
    console.print(
        f"{len(d['indexes'])} text indexes, {p['points']:,} points; embedding CPU time "
        + (f"{secs / 3600:.1f} h" if secs else "not measured (run with --measure)")
    )


@app.command("embed-export")
def embed_export(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    set_: SetOpt = None,
    stub: Annotated[
        bool, typer.Option(help="Export from the stub-enriched parse (tests and dry runs only)")
    ] = False,
    vision: Annotated[
        bool | None,
        typer.Option(
            "--vision/--no-vision",
            help="Include the pipeline B/C page images (default: when vision.doc_ids is set)",
        ),
    ] = None,
) -> None:
    """Texts and pages the indexes need that are not in the embedding cache -> parquet + manifest
    for the Kaggle GPU notebook (data/gpu_offload/<run-id>/input)."""
    from docrag.offload.common import read_json
    from docrag.offload.export import export_offload

    run_dir = export_offload(base, _parse_sets(set_), stub=stub, vision=vision)
    if run_dir is None:
        console.print("nothing to export: every text and page is already in the embedding cache")
        return
    m = read_json(run_dir / "input" / "manifest.json") or {}
    for e in m.get("text", []):
        console.print(
            f"{e['job']}: {e['n_texts']:,} texts to embed ({e['n_distinct']:,} distinct in the "
            f"indexes), {len(e['shards'])} shards",
            markup=False,
        )
    if m.get("vision"):
        console.print(f"pages: {m['vision']['n_pages']:,}", markup=False)
    waiting = sum((m.get("pending_semantic") or {}).values())
    if waiting:
        console.print(
            f"semantic chunking: {waiting} filings export their chunks next time (after the "
            "import, once their sentence vectors are cached)",
            markup=False,
        )
    console.print(f"wrote {run_dir}; next: uv run docrag gpu-push {run_dir}", markup=False)


@app.command("eval-candidates")
def eval_candidates(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    n: Annotated[int, typer.Option(help="Number of candidates to generate")] = 260,
    limit: LimitOpt = None,
    set_: SetOpt = None,
    stub: Annotated[bool, typer.Option(help="Use the stub generator (no API calls)")] = False,
    round_: Annotated[
        int,
        typer.Option(
            "--round",
            min=1,
            max=2,
            help="2: more multi_hop and unanswerable candidates into "
            "data/eval/candidates_round2.jsonl (round 1's file is only read; PROGRESS D55)",
        ),
    ] = 1,
    multi_hop: Annotated[int, typer.Option(help="Round 2: multi_hop candidates to keep")] = 30,
    unanswerable: Annotated[
        int, typer.Option(help="Round 2: unanswerable candidates to keep")
    ] = 15,
    seed: Annotated[int, typer.Option(help="Round 2: page sampling seed (round 1: 42)")] = 43,
    max_usd: Annotated[
        float, typer.Option(help="Round 2: stop once this much is spent on new calls")
    ] = 0.45,
) -> None:
    """Generate candidate Q/A pairs with the (different-family) question generator."""
    cfg = _resolve(None, base, set_, limit)
    if round_ == 2:
        from docrag.eval.generate_round2 import generate_round2

        summary = generate_round2(
            cfg,
            {"multi_hop": multi_hop, "unanswerable": unanswerable},
            seed=seed,
            max_usd=max_usd,
            stub=stub,
        )
        console.print(json.dumps(summary), markup=False)
        return
    from docrag.eval.generate_candidates import generate_candidates

    generate_candidates(cfg, n_candidates=n, stub=stub)


@app.command("eval-review")
def eval_review(
    candidates: Annotated[Path, typer.Option()] = Path("data/eval/candidates.jsonl"),
    goldset: Annotated[Path, typer.Option()] = Path("data/eval/goldset.jsonl"),
    reviewer: Annotated[str, typer.Option(help="Your name/handle for verified_by")] = "human",
    target: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Verify this many questions in the planned category mix, then stop (the "
            "candidates come interleaved by category; a category at its quota is not offered)",
        ),
    ] = None,
    assist: Annotated[
        bool,
        typer.Option(
            "--assist",
            help="Show the pre-screen's recommendation, evidence and proposed edit for each "
            "candidate (data/eval/prescreen.jsonl); every decision is typed, Enter alone does "
            "nothing, key p takes the proposed edit",
        ),
    ] = False,
    prescreen: Annotated[
        Path | None, typer.Option(help="Pre-screen file (default data/eval/prescreen.jsonl)")
    ] = None,
) -> None:
    """Human review of candidates (rich TUI); the reviewer's keypress is the decision."""
    from docrag.eval.review_cli import run_review

    seed = load_config(DEFAULT_BASE_CONFIG).run.seed
    run_review(
        candidates,
        goldset,
        reviewer,
        target=target,
        seed=seed,
        assist=assist,
        prescreen_path=prescreen,
    )


@app.command("embed-all")
def embed_all(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    set_: SetOpt = None,
    texts: Annotated[
        bool, typer.Option("--texts", help="Every text the 13 text indexes embed")
    ] = False,
    pages: Annotated[
        str | None,
        typer.Option("--pages", help="Every page of the pipeline B/C documents, this embedder"),
    ] = None,
) -> None:
    """Compute embeddings straight into the content cache (Kaggle GPU; no index is written)."""
    from docrag.offload.direct import embed_all_pages, embed_all_texts

    inline = _parse_sets(set_)
    if not texts and not pages:
        raise typer.BadParameter("give --texts and/or --pages <embedder>")
    if texts:
        rep = embed_all_texts(base, inline)
        for r in rep["rounds"]:
            jobs = ", ".join(
                f"{k} {v['texts']:,} in {v['seconds']:.0f} s" for k, v in r["jobs"].items()
            )
            console.print(f"round {r['round']}: {jobs or 'nothing missing'}", markup=False)
        if not rep["complete"]:
            raise typer.Exit(1)
    if pages:
        rep = embed_all_pages(base, inline, embedder=pages)
        console.print(json.dumps(rep), markup=False)


@app.command("embed-validate")
def embed_validate(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    set_: SetOpt = None,
    only: Annotated[
        list[str] | None, typer.Option(help='"text" and/or page-embedder names (default: all)')
    ] = None,
) -> None:
    """Recompute the saved GPU samples on the CPU and compare (results/tables/embed_validation.md)."""
    from docrag.offload.direct import validate

    res = validate(base, _parse_sets(set_), only=only)
    for c in res["checks"]:
        console.print(
            f"{c['what']}: n={c['n']}, min cosine {c['min']}, passed {c['passed']}", markup=False
        )
    if not res["passed"]:
        raise typer.Exit(1)


@app.command("vision-bench")
def vision_bench_cmd(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    pages: Annotated[int, typer.Option(help="Sample pages per candidate")] = 24,
    only: Annotated[
        list[str] | None,
        typer.Option(
            help='Only the candidates whose label starts with this, e.g. "colqwen2.5 float32" '
            "(repeatable; default: all)"
        ),
    ] = None,
) -> None:
    """Time ColSmol and ColQwen2.5 on sample pages (NaN/inf, memory) -> results/tables/vision_bench.md."""
    from docrag.offload.direct import vision_bench

    rep = vision_bench(base, n_pages=pages, only=only)
    for r in rep["runs"]:
        console.print(
            f"{r['candidate']}: {r['status']}, {r.get('seconds_per_page', '-')} s/page, "
            f"full corpus {r.get('full_corpus_hours', '-')} h",
            markup=False,
        )


@app.command("gate")
def gate_cmd(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    vision_arm: Annotated[
        bool,
        typer.Option(
            "--vision-arm/--no-vision-arm",
            help="Also check the optional ColQwen2.5 vision arm (its extra cost and validation)",
        ),
    ] = True,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo",
            help="Cost Session D instead of the sweep's runs still to do: one demo answer "
            "with the serving default and the citation re-measure (D71), worst case -> "
            "data/kaggle/gate_demo.json",
        ),
    ] = False,
    record: Annotated[
        bool,
        typer.Option(
            "--record",
            help="Cost the recording session (R) instead: two demo answers with the serving "
            "default (D77, D80), worst case -> data/kaggle/gate_record.json",
        ),
    ] = False,
) -> None:
    """Check every condition for starting the sweep (Session B) -> data/kaggle/gate.json."""
    from docrag.gate import run_gate

    if record:
        from docrag.demo_record import RECORDING_ANSWERS
        from docrag.eval.quota_plan import demo_cost_by_family

        # the recording asks one question with the serving default, and once more to time it
        # without a prepared search; its previews and that search make no model call
        worst = demo_cost_by_family(load_config(base, [SERVE_CONFIG]), questions=RECORDING_ANSWERS)
        res = run_gate(base, vision_arm=False, sweep=worst, out_name="gate_record.json")
        t = Table(title="Gate before Session R: the recording's two answers")
        for col in ("check", "ok", "detail"):
            t.add_column(col, overflow="fold")
        for c in res["checks"]:
            t.add_row(c["check"], "yes" if c["ok"] else "NO", c["detail"])
        console.print(t)
        console.print(
            "Session R worst case: "
            + ", ".join(f"{f} ${v:.4f}" for f, v in sorted(worst.items()))
            + "; gate: "
            + ("PASSED" if res["sweep_ok"] else "NOT passed"),
            markup=False,
        )
        if not res["sweep_ok"]:
            raise typer.Exit(1)
        return
    if demo:
        from docrag.eval.cite_remeasure import (
            DEFAULT_CAP_USD,
            REMEASURE_ARMS,
            arm_config,
            question_worst_usd,
        )
        from docrag.eval.quota_plan import demo_cost_by_family
        from docrag.eval.runner import load_goldset

        # one demo answer with the serving default (D70), then the re-measure's answers (D71,
        # D72) at a hard per-answer bound; the re-measure stops before its cap, so Session D
        # can spend at most the cap on it
        worst = demo_cost_by_family(load_config(base, [SERVE_CONFIG]))
        remeasure_worst = 0.0
        families: dict[str, float] = {}
        for arm_name in REMEASURE_ARMS:
            arm_cfg = arm_config(arm_name, base)
            n_q = len(load_goldset(arm_cfg.eval.goldset))
            v = n_q * question_worst_usd(arm_cfg)
            fam = arm_cfg.answerer_model.family
            families[fam] = families.get(fam, 0.0) + v
            remeasure_worst += v
            console.print(f"re-measure {arm_name}: {n_q} x ${v / n_q:.6f} = ${v:.4f}", markup=False)
        capped = min(remeasure_worst, DEFAULT_CAP_USD)
        for fam, v in families.items():
            worst[fam] = worst.get(fam, 0.0) + v * capped / remeasure_worst
        res = run_gate(base, vision_arm=False, sweep=worst, out_name="gate_demo.json")
        t = Table(title="Gate before Session D: the demo answer and the citation re-measure")
        for col in ("check", "ok", "detail"):
            t.add_column(col, overflow="fold")
        for c in res["checks"]:
            t.add_row(c["check"], "yes" if c["ok"] else "NO", c["detail"])
        console.print(t)
        console.print(
            "Session D worst case: "
            + ", ".join(f"{f} ${v:.4f}" for f, v in sorted(worst.items()))
            + f" (citation re-measure: ${remeasure_worst:.4f} uncapped, at most its "
            f"${DEFAULT_CAP_USD:.2f} cap)"
            + "; gate: "
            + ("PASSED" if res["sweep_ok"] else "NOT passed"),
            markup=False,
        )
        if not res["sweep_ok"]:
            raise typer.Exit(1)
        return
    res = run_gate(base, vision_arm=vision_arm)
    t = Table(title="Gate before the sweep")
    for col in ("check", "ok", "detail"):
        t.add_column(col, overflow="fold")
    for c in res["checks"]:
        t.add_row(c["check"], "yes" if c["ok"] else "NO", c["detail"])
    console.print(t)
    if res.get("finished_runs"):
        done = res["finished_runs"]
        console.print(
            f"finished runs, skipped by the rerun and not costed again ({len(done)}): "
            + ", ".join(done),
            markup=False,
        )
    arm = res["vision_arm"]
    if arm.get("in_sweep"):
        console.print(
            "vision arm (ColQwen2.5 vs ColSmol): one of the sweep's runs; its cost and its page "
            "check are part of the checks above",
            markup=False,
        )
    elif arm.get("extra_usd") is not None:
        extra = ", ".join(f"{f} ${v:.2f}" for f, v in sorted(arm["extra_usd"].items()))
        console.print(
            f"vision arm (ColQwen2.5 vs ColSmol): extra {extra}; validation {arm['validation']}; "
            + ("fits" if arm["ok"] else "does NOT fit / not ready"),
            markup=False,
        )
    console.print("gate: " + ("PASSED" if res["sweep_ok"] else "NOT passed"), markup=False)
    if not res["sweep_ok"]:
        raise typer.Exit(1)


@app.command("review-pack")
def review_pack(base: BaseOpt = DEFAULT_BASE_CONFIG, set_: SetOpt = None) -> None:
    """Bundle what eval-review and chart-label need into data/review_pack/: the candidates, a
    review crop per candidate, the enriched parse and the chart crops (built on Kaggle)."""
    from docrag.eval.review_pack import build_review_pack, pack_dir

    m = build_review_pack(_resolve(None, base, set_))
    console.print(
        f"review pack {pack_dir()}: {m['candidates']} candidates ({m['review_crops']} review "
        f"crops), {m['parsed_docs']} enriched filings, {m['chart_crops']} chart crops; "
        f"{len(m['files'])} files, {_mb(m['bytes'])}",
        markup=False,
    )
    for key in ("candidates_without_crop", "docs_without_parse", "charts_without_crop"):
        if m[key]:
            console.print(f"{key}: {len(m[key])} (e.g. {m[key][:3]})", markup=False)


@app.command()
def run(
    arm: ArmOpt = None,
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    limit: LimitOpt = None,
    set_: SetOpt = None,
    max_questions: Annotated[int | None, typer.Option(help="Evaluate at most N questions")] = None,
    stub: Annotated[bool, typer.Option(help="Use the stub LLM (no API calls)")] = False,
    workers: WorkersOpt = None,
) -> None:
    """Run one full evaluation for a config and write a row to results/runs.duckdb."""
    from docrag.eval.runner import run_eval

    cfg = _resolve(arm, base, set_, limit)
    summary = run_eval(cfg, max_questions=max_questions, stub=stub, workers=workers)
    console.print_json(json.dumps({"run_hash": summary.run_hash, "metrics": summary.metrics}))


@app.command()
def ablate(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    only: Annotated[list[str] | None, typer.Option(help="Run only these arms")] = None,
    limit: LimitOpt = None,
    max_questions: Annotated[int | None, typer.Option()] = None,
    stub: Annotated[bool, typer.Option(help="Use the stub LLM (no API calls)")] = False,
    dry_run: Annotated[bool, typer.Option(help="Only project cost and validate arms")] = False,
    workers: WorkersOpt = None,
) -> None:
    """Run every ablation arm (one factor at a time) plus base and baseline. A run that fails
    is recorded as failed and the sweep goes on; the command exits with 5 at the end (D60)."""
    from docrag.eval.runner import SweepRunsFailed, run_ablations

    try:
        run_ablations(
            base,
            only=only,
            limit=limit,
            max_questions=max_questions,
            stub=stub,
            dry_run=dry_run,
            workers=workers,
        )
    except SweepRunsFailed as e:
        console.print(f"FAILED RUNS: {e}", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(EXIT_CODE_RUNS_FAILED) from None


@app.command()
def preflight(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    docs: Annotated[
        int, typer.Option(help="Filings in the real-data page-search parity check (3b)")
    ] = 2,
    queries: Annotated[int, typer.Option(help="Goldset questions in that check")] = 20,
) -> None:
    """Session B's checks before its first API call (PROGRESS.md D63): restored runs and
    cache, page search vs embedded Qdrant on real page vectors, base retrieval vs the official
    base run, and a memory smoke of each page file. Writes results/parity/; makes no API call;
    exits 6 if any check fails."""
    from docrag.eval.preflight import PREFLIGHT_FAIL_CODE, run_preflight

    res = run_preflight(base, n_docs=docs, n_queries=queries)
    if not res["ok"]:
        failed = [k for k, v in res["checks"].items() if not v]
        console.print(
            f"PRE-FLIGHT FAILED: {', '.join(failed) or 'spend moved'} (results/parity/)",
            markup=False,
            highlight=False,
            soft_wrap=True,
        )
        raise SystemExit(PREFLIGHT_FAIL_CODE)


@app.command()
def report(
    include_stub: Annotated[
        bool, typer.Option(help="Also include runs made with the offline stub models")
    ] = False,
) -> None:
    """Regenerate results/tables and results/figures from results/runs.duckdb."""
    from docrag.eval.report import build_report

    build_report(include_stub=include_stub)


@app.command()
def serve(
    host: Annotated[str, typer.Option()] = "0.0.0.0",
    port: Annotated[int, typer.Option()] = 8000,
    arm: ArmOpt = None,
    reload: Annotated[bool, typer.Option()] = False,
) -> None:
    """Start the FastAPI service. It serves configs/serve.yaml (the top_k_12 arm, D70) unless
    --arm names an arm (--arm base for base.yaml) or DOCRAG_CONFIG names an overlay file."""
    import os

    import uvicorn

    if arm:
        os.environ["DOCRAG_ARM"] = arm
    uvicorn.run("docrag.api.main:app", host=host, port=port, reload=reload, log_config=None)


@app.command()
def sample() -> None:
    """Write, parse and index the offline sample: three synthetic filings, stub models, no key
    and no download (configs/sample.yaml, D70). Then serve it with
    DOCRAG_STUB=1 DOCRAG_CONFIG=configs/sample.yaml docrag serve."""
    from docrag.sample import prepare_sample

    info = prepare_sample()
    console.print(
        f"sample ready: {info['n_docs']} filings, {info['n_pages']} pages, "
        f"manifest {info['manifest']}, run {info['run_hash']}",
        markup=False,
    )


@app.command()
def thumbs(
    width: Annotated[int, typer.Option(help="Thumbnail width in pixels.")] = 300,
    workers: Annotated[int, typer.Option(help="Pages made in parallel.")] = 4,
    limit: LimitOpt = None,
) -> None:
    """Small WebP thumbnails of every page, for the demo's search preview (D76). Made from the
    rendered page images (or the PDF for a page never rendered); existing ones are kept. The
    pages are those of what the API serves (configs/serve.yaml, DOCRAG_ARM or DOCRAG_CONFIG)."""
    from docrag.api.main import serving_overrides
    from docrag.config import REPO_ROOT
    from docrag.ingest.acquire import load_documents
    from docrag.ingest.thumbs import build_thumbnails

    served, overrides = serving_overrides()
    cfg = load_config(DEFAULT_BASE_CONFIG, overrides)
    manifest = Path(cfg.corpus.manifest)
    manifest = manifest if manifest.is_absolute() else REPO_ROOT / manifest
    docs = load_documents(manifest, limit)
    info = build_thumbnails(docs, cfg.ingest.dpi, width=width, workers=workers)
    console.print(
        f"thumbnails ({served}): {info['pages']} pages of {info['documents']} filings, "
        f"{info['made']} made, {info['kept']} kept, {info['bytes'] / 1e6:.1f} MB in {info['root']}",
        markup=False,
    )


@app.command("preview-latency")
def preview_latency_cmd(
    url: Annotated[str, typer.Option(help="The running server.")] = "http://127.0.0.1:8000",
    n: Annotated[int, typer.Option(help="Previews to time (the typed queries repeat).")] = 200,
    goldset: Annotated[
        Path | None, typer.Option(help="Time these questions (read only) instead of the sample's")
    ] = None,
    questions: Annotated[int, typer.Option(help="Goldset questions to use.")] = 20,
    warmup: Annotated[int, typer.Option(help="Untimed previews first.")] = 3,
    ready_timeout: Annotated[float, typer.Option(help="Seconds to wait for /health.")] = 300.0,
    label: Annotated[str, typer.Option()] = "stub models, offline sample",
    out: Annotated[Path | None, typer.Option(help="Also write <out>.json and <out>.md")] = None,
) -> None:
    """Time the search preview (GET /retrieve) on a running server as the demo page would ask
    it while someone types (D76); prints a Markdown table. No model call, no spend."""
    from docrag.demo_shot import wait_ready
    from docrag.eval.runner import load_goldset
    from docrag.offload.common import write_json
    from docrag.preview_latency import SAMPLE_QUESTIONS, get_json, markdown, measure

    health = wait_ready(url, ready_timeout, poll_s=1.0)
    qs = SAMPLE_QUESTIONS
    if goldset is not None:
        qs = [g.question for g in load_goldset(goldset)][:questions]
    # the untimed first previews may load the embedder: they get the ready timeout (D78)
    res = measure(
        url, qs, n=n, warmup=warmup, warm_get=functools.partial(get_json, timeout=ready_timeout)
    )
    text = markdown(res, label, health.get("run_hash"))
    if out is not None:
        write_json(
            out.with_suffix(".json"), {**res, "label": label, "run_hash": health.get("run_hash")}
        )
        out.with_suffix(".md").write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    sys.stdout.flush()


@app.command("cite-remeasure")
def cite_remeasure(
    arm: Annotated[
        list[str] | None,
        typer.Option(
            "--arm",
            "-a",
            help="Configuration to re-measure (repeatable); default: base, top_k_12, "
            "naive_baseline and pipeline_C, in that order",
        ),
    ] = None,
    cap_usd: Annotated[
        float,
        typer.Option(
            help="Stop before the actual spend of every arm re-measured so far could pass this "
            "(USD)"
        ),
    ] = 0.75,
    max_questions: Annotated[int | None, typer.Option("--max-questions", "-n")] = None,
) -> None:
    """Re-answer the goldset with the fixed citation check and keep every cited string as the
    model wrote it; no judge (D71, D72) -> results/tables/citation_remeasure_<arm>.{json,
    _answers.jsonl} and the combined citation_remeasure.{md,json}. New answers, reported apart
    from the official results. An arm that fails or stops at the cap is recorded and the
    command exits with 5, which the Kaggle runner does not treat as a stop."""
    from docrag.config import get_settings
    from docrag.eval.cite_remeasure import REMEASURE_ARMS, remeasure_arm, write_combined

    incomplete = []
    for name in arm or list(REMEASURE_ARMS):
        s = remeasure_arm(name, cap_usd=cap_usd, max_questions=max_questions)
        console.print(
            f"{name}: {s['n']}/{s['questions']} answered; citation precision exact "
            f"{s['citation_precision_exact']} -> fixed {s['citation_precision_fixed']}; "
            f"forms {s['forms']}; ${s['cost_usd']:.4f}"
            + (f"; FAILED: {s['error']}" if s["error"] else "")
            + (f"; {s['stopped']}" if s["stopped"] else ""),
            markup=False,
        )
        if not s["complete"]:
            incomplete.append(name)
        if s["stopped"]:
            break
    res = write_combined(get_settings().results_dir / "tables", cap_usd)
    console.print(
        f"re-measure so far: ${res['spent_usd']:.4f} of ${res['cap_usd']:.2f}; "
        + (f"not complete: {', '.join(incomplete)}" if incomplete else "these arms complete"),
        markup=False,
    )
    if incomplete:
        raise SystemExit(EXIT_CODE_RUNS_FAILED)


@app.command("demo-screenshot")
def demo_screenshot(
    question: Annotated[str | None, typer.Option(help="Question to ask in the demo")] = None,
    arm: ArmOpt = None,
    port: Annotated[int, typer.Option()] = 8765,
    install: Annotated[
        bool, typer.Option(help="Install Chromium for Playwright first (Kaggle sessions)")
    ] = False,
) -> None:
    """Serve the demo, ask one question in headless Chromium and save a screenshot of the
    answer with its cited region (results/demo/demo.png, for the README). One generator call."""
    from docrag.demo_shot import DEFAULT_QUESTION, capture, install_browser
    from docrag.offload.common import write_json

    if install:
        install_browser()
    out = get_settings().results_dir / "demo" / "demo.png"
    info = capture(out, question or DEFAULT_QUESTION, port=port, arm=arm)
    write_json(out.with_suffix(".json"), info)
    console.print(f"wrote {out}: {info['meta']}", markup=False)


@app.command("demo-record")
def demo_record_cmd(
    question: Annotated[str | None, typer.Option(help="Question to type, at least 3 words")] = None,
    arm: ArmOpt = None,
    port: Annotated[int, typer.Option()] = 8765,
    latency_goldset: Annotated[
        Path | None,
        typer.Option(help="Time the preview on these questions first (read only)"),
    ] = None,
    latency_n: Annotated[int, typer.Option(help="Previews to time first (0: none)")] = 0,
    latency_questions: Annotated[int, typer.Option(help="Goldset questions to time")] = 20,
    latency_label: Annotated[str, typer.Option()] = "the served corpus and models",
    max_mb: Annotated[float, typer.Option(help="Largest GIF, in MB (10^6 bytes)")] = 8.0,
    install: Annotated[
        bool, typer.Option(help="Install Chromium for Playwright and ffmpeg first (Kaggle)")
    ] = False,
    unprepared: Annotated[
        bool,
        typer.Option(
            help="Then ask the question once more without a prepared search, not recorded, to "
            "compare the times: a second generator call"
        ),
    ] = False,
) -> None:
    """Serve the demo, time its search preview, then record it while one question is typed and
    answered: a GIF for the README (results/demo/demo.gif) of at most --max-mb, and when each
    step happened (demo_record.json; D77, D79, D80). One generator call, two with --unprepared;
    the previews and the search prepared while typing cost nothing."""
    from docrag.demo_record import find_ffmpeg, record
    from docrag.demo_shot import DEFAULT_QUESTION, install_browser
    from docrag.eval.runner import load_goldset
    from docrag.preview_latency import SAMPLE_QUESTIONS

    question = (question or DEFAULT_QUESTION).strip()
    if len(question.split()) < 3:
        raise typer.BadParameter("the question needs at least 3 words: the page previews from 3")
    if install:
        install_browser()
    ffmpeg = find_ffmpeg(install=install)  # before the server starts
    latency_qs = SAMPLE_QUESTIONS
    if latency_goldset is not None:
        latency_qs = [g.question for g in load_goldset(latency_goldset)][:latency_questions]
    out_dir = get_settings().results_dir / "demo"
    info = record(
        out_dir,
        question,
        port=port,
        arm=arm,
        latency_questions=latency_qs,
        latency_n=latency_n,
        latency_label=latency_label,
        max_bytes=int(max_mb * 1e6),
        ffmpeg=ffmpeg,
        unprepared=unprepared,
    )
    gif, video = info["gif"], info["video"]
    console.print(
        f"wrote {gif['path']}: {gif['bytes'] / 1e6:.2f} MB, {gif['duration_s']} s at "
        f"{gif['fps']} fps, {gif['width']} px; cited box drawn: {video['cited_box_drawn']}; "
        f"Enter to answer {video['enter_to_answer_s']} s in the recording; {video['meta']}",
        markup=False,
    )
    if "unprepared" in info:
        console.print("the same question with no prepared search:", markup=False)
        console.print_json(json.dumps(info["unprepared"]))
    if "preview_latency" in info:
        console.print_json(json.dumps(info["preview_latency"]))


@app.command("judge-validate")
def judge_validate(
    draw: Annotated[
        bool,
        typer.Option(
            "--draw",
            help="Draw and freeze the sample, once, when every run of the sweep is in the "
            "results database: 50 distinct judged answers from all runs, seed 42, at most 3 "
            "per run, no verdicts (data/judge_validation/sample.jsonl and its manifest)",
        ),
    ] = False,
    assist: Annotated[
        bool,
        typer.Option(
            "--assist",
            help="Show the pre-screen's suggested label, reasons and evidence for each answer "
            "(data/judge_validation/prescreen.jsonl, made from the frozen sample); every label "
            "is typed, Enter alone does nothing",
        ),
    ] = False,
    score_only: Annotated[
        bool,
        typer.Option(
            "--score",
            help="Only join the judge's verdicts to the labels stored so far and write the "
            "tables (labeling does this by itself once every item is labeled)",
        ),
    ] = False,
    prescreen: Annotated[
        Path | None,
        typer.Option(help="Pre-screen file (default data/judge_validation/prescreen.jsonl)"),
    ] = None,
    labeler: Annotated[str, typer.Option()] = "human",
    base: BaseOpt = DEFAULT_BASE_CONFIG,
) -> None:
    """Label a frozen sample of judged answers by hand; agreement and Cohen's kappa vs the judge."""
    from docrag.eval import judge_validation as jv
    from docrag.eval.runner import load_goldset

    cfg = load_config(base, inline={"run.arm_kind": "base"})
    cfg.assert_eval_families()
    if draw:
        expected = jv.sweep_runs(base)
        jv.sweep_in_db(expected)  # before anything else is read
        questions = {g.qid: g.question for g in load_goldset(cfg.eval.goldset)}
        items, info = jv.draw_sample(expected, questions)
        path = jv.freeze_sample(items, info, expected)
        _, manifest = jv.load_sample(path.parent)
        console.print(
            f"froze {path}: {len(items)} items from {len(expected)} runs, SHA-256 "
            f"{manifest['sha256']}; no verdicts in it",
            markup=False,
        )
        console.print_json(json.dumps({k: info[k] for k in ("pool", "families")}))
        return
    if not score_only:
        labels = jv.run_labeling(labeler=labeler, assist=assist, prescreen_path=prescreen)
        items, _ = jv.load_sample()
        if any(it.item not in labels for it in items):
            console.print(
                "the judge's verdicts are joined once every item is labeled (or with --score)",
                markup=False,
            )
            return
    report, paths = jv.score(prescreen_path=prescreen)
    console.print_json(json.dumps(report))
    console.print(f"wrote {paths[0]}", markup=False)


@app.command("chart-label")
def chart_label(
    n: Annotated[int, typer.Option(help="Charts to label")] = 40,
    labeler: Annotated[str, typer.Option()] = "human",
    tolerance: Annotated[float, typer.Option(help="Relative tolerance for 'within_tol'")] = 0.02,
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    set_: SetOpt = None,
) -> None:
    """Hand-label ground truth for sampled charts and compute VLM hallucination rates by chart type."""
    from docrag.eval.chart_labels import AXIS_READ, hand_verified, run_labeling, write_results

    cfg = _resolve(None, base, set_)
    labels = run_labeling(cfg, n=n, labeler=labeler)
    console.print(f"wrote {write_results(labels, tol=tolerance)}")
    left_out = sorted(k for k, lab in labels.items() if not hand_verified(lab))
    if left_out:
        console.print(
            f"left out of every metric ({AXIS_READ}): {len(left_out)} entries: "
            + ", ".join(left_out),
            markup=False,
        )


@app.command("chart-axis-score")
def chart_axis_score(
    tolerance: Annotated[float, typer.Option(help="Relative tolerance for 'within_tol'")] = 0.02,
    window: Annotated[int, typer.Option(help="Pages either side to look for the table")] = 2,
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    set_: SetOpt = None,
) -> None:
    """Score the VLM's axis-read chart values against the filing's own table ($0, no API calls)."""
    from docrag.eval.axis_read import is_axis_read, score_axis_read, summarise, write_axis_tables
    from docrag.ingest.pipeline import load_parsed_corpus

    cfg = _resolve(None, base, set_)
    docs = load_parsed_corpus(cfg)
    ids = sorted(e.element_id for d in docs for e in d.elements if is_axis_read(e))
    results = score_axis_read(docs, ids, window)
    s = summarise(results, tolerance)
    paths = write_axis_tables(results, tolerance, get_settings().results_dir / "tables")
    console.print(
        f"{s['charts_axis_read']} axis-read charts: {s['charts_scored']} scored, "
        f"{s['values_scored']} values, {s['pct_within_tol']}% within {tolerance:.0%}, "
        f"mean {s['mean_abs_rel_err']}, max {s['max_abs_rel_err']}; "
        f"{s['charts_unmeasured']} unmeasured",
        markup=False,
    )
    for p in paths:
        console.print(f"wrote {p}", markup=False)


@app.command("check-models")
def check_models_cmd(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    probe: Annotated[
        bool, typer.Option(help="Also send one text and one image call per configured model")
    ] = True,
    max_calls: Annotated[int, typer.Option(help="Hard cap on real API calls")] = 10,
) -> None:
    """Check configured model ids against the providers' model lists and probe text + image calls."""
    from docrag.generate.model_check import check_models, save_check_result

    cfg = load_config(base)
    result = check_models(cfg, probe=probe, max_calls=max_calls)

    def mark(v: bool | None) -> str:
        return "-" if v is None else ("yes" if v else "NO")

    t = Table(title=f"Configured models ({base.name})")
    for col in ("roles", "model", "key set", "listed", "vision", "text", "image", "notes"):
        t.add_column(col, overflow="fold")
    for m in result.models:
        t.add_row(
            ", ".join(m.roles),
            m.cfg.model,
            "yes" if m.key_set else "no",
            mark(m.listed),
            mark(m.vision),
            mark(m.text_ok),
            mark(m.image_ok),
            "; ".join(m.notes),
        )
    console.print(t)
    for endpoint, entries in result.available.items():
        ids = [e["id"] + (" [vision]" if e["vision"] else "") for e in entries]
        console.print(f"{endpoint}: {len(ids)} models listed")
        console.print("  " + ", ".join(ids), soft_wrap=True, markup=False, highlight=False)
    for m in result.models:
        if m.verdict:
            console.print(
                f"{m.cfg.model} ({', '.join(sorted(m.roles))}): {m.verdict}", markup=False
            )
            console.print(f"  -> {m.action}", markup=False, soft_wrap=True)
    console.print(f"real API calls made: {result.calls_made} (cap {max_calls})")
    saved = save_check_result(result, get_settings().cache_dir / "check_models.json")
    console.print(f"saved {saved}")
    if not result.ok:
        raise typer.Exit(code=1)


@app.command("corpus-stats")
def corpus_stats(
    base: BaseOpt = DEFAULT_BASE_CONFIG, limit: LimitOpt = None, set_: SetOpt = None
) -> None:
    """Real corpus statistics from the cached layout parse -> results/tables/corpus_stats.{csv,md}."""
    from docrag.ingest.corpus_stats import collect_corpus_stats, write_corpus_stats

    stats = collect_corpus_stats(_resolve(None, base, set_, limit))
    t = Table(title=f"Corpus statistics (layout {stats.layout_signature})")
    t.add_column("measure")
    t.add_column("value", justify="right")
    total = stats.total
    for key in ("filings", "pages", "elements"):
        t.add_row(key, f"{total[key]:,}")
    for key, value in total.items():
        if key in (
            "text",
            "heading",
            "list_item",
            "table",
            "figure",
            "footnote",
            "caption",
            "other",
        ):
            t.add_row(f"elements: {key}", f"{value:,}")
    t.add_row("tables to summarise", f"{stats.table_summaries:,}")
    t.add_row("figures to read", f"{stats.figure_readings:,}")
    t.add_row(
        "enrichment calls (distinct)",
        f"{stats.enrichment_calls:,} ({stats.unique_enrichment_calls:,})",
    )
    t.add_row("text tokens", f"{total['text_tokens']:,}")
    t.add_row("table tokens", f"{total['table_tokens']:,}")
    console.print(t)
    if stats.missing:
        console.print(f"{len(stats.missing)} filings not parsed yet: not counted")
    for path in write_corpus_stats(stats):
        console.print(f"wrote {path}")


@app.command("quota-plan")
def quota_plan(base: BaseOpt = DEFAULT_BASE_CONFIG, set_: SetOpt = None) -> None:
    """Project API calls, tokens and quota days per stage -> results/tables/quota_plan.md."""
    from docrag.eval.quota_plan import (
        PHASE_ENRICH,
        PHASE_SWEEP,
        build_plan,
        family_costs,
        phase_days,
        write_plan,
    )
    from docrag.ingest.corpus_stats import collect_corpus_stats
    from docrag.status import spend_status

    cfg = _resolve(None, base, set_)
    plan = build_plan(cfg, collect_corpus_stats(cfg), base)
    t = Table(title="Quota plan")
    for col in ("stage", "model", "calls", "tokens"):
        t.add_column(col, overflow="fold")
    for ld in plan.loads:
        t.add_row(ld.stage, ld.model.model, f"{ld.calls:,}", f"{ld.tokens:,}")
    console.print(t)
    d1, d2 = phase_days(plan.loads, PHASE_ENRICH), phase_days(plan.loads, PHASE_SWEEP)
    console.print(f"quota days: {d1} (enrichment + questions) + {d2} (sweep) = {d1 + d2}")
    spend = spend_status()
    caps = spend["by_family"]
    for fam, f in sorted(family_costs(plan.loads).items()):
        total = f[PHASE_ENRICH] + f[PHASE_SWEEP]
        cap = (caps.get(fam) or {}).get("ceiling_usd")
        spent = (caps.get(fam) or {}).get("spent_usd") or 0.0
        est = (caps.get(fam) or {}).get("estimated_usd")
        console.print(
            f"{fam}: upper bound ${total:,.2f} (enrichment + questions ${f[PHASE_ENRICH]:,.2f}, "
            f"sweep ${f[PHASE_SWEEP]:,.2f}); spent ${spent:,.4f}"
            + (f" (incl. ${est:,.2f} estimated)" if est else "")
            + "; ceiling "
            + (f"${cap:,.2f}" if cap is not None else "none")
        )
    console.print(f"wrote {write_plan(plan)}")


@app.command()
def status(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    as_json: Annotated[bool, typer.Option("--json", help="Print the status as JSON")] = False,
) -> None:
    """Show corpus, parse, enrichment, index, eval-set, run and API-quota state (read-only)."""
    from docrag.status import collect_status, render_status

    data = collect_status(load_config(base))
    if as_json:
        console.print_json(json.dumps(data, default=str))
    else:
        render_status(data, console)


@app.command("next")
def next_(
    base: BaseOpt = DEFAULT_BASE_CONFIG,
    as_json: Annotated[bool, typer.Option("--json", help="Print the step as JSON")] = False,
) -> None:
    """Print the single next step towards the final report (read-only)."""
    from dataclasses import asdict

    from docrag.next_step import next_step, render_step

    step = next_step(base)
    if as_json:
        console.print_json(json.dumps(asdict(step)))
    else:
        render_step(step, console)


@app.command("clear-stops")
def clear_stops(
    model: Annotated[
        str | None, typer.Option(help="Only this model's stops (family/model, e.g. mistral/x)")
    ] = None,
) -> None:
    """Forget recorded quota stops, e.g. after enabling billing or raising a provider limit."""
    from docrag.utils.usage import UsageStore, default_store_path, format_local

    path = default_store_path()
    if not path.exists():
        console.print("no usage ledger yet: nothing to clear")
        return
    store = UsageStore(path)
    try:
        for m, period, until in store.stops():
            if model is None or m == model:
                when = format_local(datetime.fromtimestamp(until).astimezone())
                console.print(f"clearing {period} stop for {m} (was until {when})", markup=False)
        console.print(f"removed {store.clear_stops(model)} stop(s)")
    finally:
        store.close()


@app.command()
def spend() -> None:
    """Show cumulative API spend versus the ceiling."""
    from docrag.utils.cost import estimate_entries, estimate_text, get_tracker

    tr = get_tracker()
    estimates = estimate_entries(tr.counters())
    est = sum(e["usd"] for e in estimates)
    console.print(
        f"spent=${tr.total_usd:.4f}"
        + (f" (incl. ${est:.2f} estimated)" if est else "")
        + f" of ceiling=${tr.ceiling_usd:.2f} "
        f"({tr.total_calls} calls); remaining=${tr.remaining_usd:.2f}"
    )
    for e in estimates:
        console.print(f"  {e['family']}: {estimate_text(e)}", markup=False)


@app.command("spend-estimate")
def spend_estimate(
    family: Annotated[str, typer.Option(help="Model family the amount belongs to (google, ...)")],
    usd: Annotated[float, typer.Option(help="Amount in USD", min=0.0)],
    label: Annotated[
        str, typer.Option(help='What it is, e.g. "uncounted Gemini thinking tokens, Session E"')
    ],
) -> None:
    """Add spend the meter missed to the ledger as a labelled estimate (counted by every
    ceiling, marked as an estimate in every spend report). It can be raised, never lowered."""
    from docrag.utils.cost import estimate_entries, estimate_text, get_tracker

    tr = get_tracker()
    try:
        changed = tr.record_estimate(family, usd, label)
    except ValueError as err:
        raise typer.BadParameter(str(err)) from err
    for entry in estimate_entries(tr.counters()):
        if entry["label"] == label.strip() and entry["family"] == family.strip():
            what = "recorded" if changed else "unchanged (already recorded at this amount or more)"
            console.print(f"{family}: {estimate_text(entry)} - {what}", markup=False)
    console.print(f"spend now ${tr.total_usd:.4f}; {family} ${tr.family_usd(family):.4f}")


SessionArg = Annotated[
    str, typer.Argument(help="Session name in configs/kaggle.yaml (0, E, A, A2, B)")
]


def _mb(n: int) -> str:
    return f"{n / 1e6:,.1f} MB"


def _sizes(files: list[dict[str, Any]]) -> str:
    known = [f["bytes"] for f in files if f["bytes"] is not None]
    if files and len(known) == len(files):
        return f"{_mb(sum(known))} in total"
    return "sizes not reported by the Kaggle CLI"


@kaggle_app.command("upload-raw")
def kaggle_upload_raw() -> None:
    """Create or update the private dataset docrag-raw: the 60 re-rendered PDFs and the manifest
    (never _old_pdfs, HTML or assets). Prints the size first."""
    from docrag.remote.kaggle import (
        dir_size,
        stage_raw,
        upload_dataset,
        username,
        wait_dataset_ready,
    )
    from docrag.remote.sessions import load_remote_config

    cfg = load_remote_config()
    user = username()
    folder = stage_raw(cfg, user)
    n, size = dir_size(folder)
    console.print(f"docrag-raw: {n} files, {_mb(size)} (staged in {folder})", markup=False)
    ref = f"{user}/{cfg.datasets['raw'].slug}"
    action = upload_dataset(folder, ref, "re-rendered PDFs (UTF-8) and manifest")
    console.print(f"{ref}: {action}; waiting until Kaggle has processed it", markup=False)
    console.print(wait_dataset_ready(ref), markup=False)
    from docrag.offload.common import write_json

    write_json(
        folder.parent / f"{cfg.datasets['raw'].slug}.uploaded.json",
        {"ref": ref, "files": n, "bytes": size, "action": action},
    )


@kaggle_app.command("upload")
def kaggle_upload(
    kind: Annotated[
        str,
        typer.Argument(
            help="eval: the verified goldset and chart labels (dataset docrag-eval, before "
            "Session B); resume_run3: Session B's fetched results (docrag-b-resume-run3, for a "
            "rerun; run 2's docrag-b-resume stays as it is); "
            "e_resume: what a stopped Session E left (docrag-e-resume, after `docrag kaggle "
            "fetch E --partial`)"
        ),
    ],
) -> None:
    """Create or update a private dataset for Session B (reads local files, never changes them)."""
    from docrag.remote.kaggle import resume_kinds, upload
    from docrag.remote.sessions import load_remote_config

    allowed = ["eval", *sorted(resume_kinds(load_remote_config()))]
    if kind not in allowed:
        raise typer.BadParameter(" or ".join(allowed))
    rec = upload(kind)
    console.print(
        f"{rec['dataset']}: {rec['action']}, {rec['files']} files, {_mb(rec['bytes'])}; ready",
        markup=False,
    )


@kaggle_app.command("push")
def kaggle_push(
    session: SessionArg,
    run: Annotated[
        bool,
        typer.Option(
            "--run/--no-run",
            help="Start the session now; without it the notebook is saved but not run, so the "
            "Kaggle Secrets can be attached first",
        ),
    ] = False,
    accelerator: Annotated[
        str | None,
        typer.Option(
            help="GPU for this push instead of configs/kaggle.yaml's (a fallback_accelerators id "
            "when the T4 queue is long)"
        ),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(
            help="Also attach the session's resume dataset (`docrag kaggle upload resume` for "
            "B, `upload e_resume` for E): the rerun skips what the earlier run finished"
        ),
    ] = False,
    prepare: Annotated[
        bool,
        typer.Option(
            help="Create the notebook early, never run, so its secrets and settings can be set "
            "in the editor ahead of time; datasets that do not exist yet are left out"
        ),
    ] = False,
) -> None:
    """Push a session notebook (pinned to HEAD, which must be on GitHub) and the laptop's
    ledgers (dataset docrag-state)."""
    from docrag.remote.kaggle import push

    rec = push(session, start=run, accelerator=accelerator, resume=resume, prepare=prepare)
    if rec["prepared"]:
        console.print(
            f"{rec['kernel']} prepared (not run), datasets left out: "
            f"{rec['datasets_left_out'] or 'none'}; push it again (without --prepare) before "
            "starting it.",
            markup=False,
        )
        return
    console.print(
        f"{rec['kernel']} at {rec['commit'][:12]}"
        + (f" on {rec['accelerator']}" if rec.get("accelerator") else "")
        + ": "
        + ("running" if rec["started"] else "saved, NOT started"),
        markup=False,
    )
    if not rec["started"]:
        from docrag.remote.kaggle import editor_steps
        from docrag.remote.sessions import load_remote_config

        cfg = load_remote_config()
        if cfg.session(session).required_secrets:  # CLI-started runs get no secrets
            console.print(f"To start it: {editor_steps(cfg, session)}.", markup=False)
        else:
            console.print(f"To start it: `docrag kaggle push {session} --run`.", markup=False)


@kaggle_app.command("status")
def kaggle_status(session: SessionArg) -> None:
    """The session notebook's run status on Kaggle."""
    from docrag.remote.kaggle import status

    console.print(status(session), markup=False)


@kaggle_app.command("outputs")
def kaggle_outputs(session: SessionArg) -> None:
    """List the session's output files with sizes (nothing is downloaded)."""
    from docrag.remote.kaggle import list_outputs

    files = list_outputs(session)
    for f in sorted(files, key=lambda f: -(f["bytes"] or 0))[:40]:
        size = _mb(f["bytes"]) if f["bytes"] is not None else "?"
        console.print(f"{size:>12}  {f['name']}", markup=False)
    console.print(f"{len(files)} files, {_sizes(files)}", markup=False)


@kaggle_app.command("fetch")
def kaggle_fetch(
    session: SessionArg,
    large: Annotated[
        bool, typer.Option("--large", help="Download every output file, not only the summaries")
    ] = False,
    review: Annotated[
        bool,
        typer.Option(
            "--review",
            help="Download the review pack (data/review_pack/) and install it into data/",
        ),
    ] = False,
    overwrite: Annotated[
        bool, typer.Option(help="With --review: replace different local files (kept as .bak)")
    ] = False,
    partial: Annotated[
        bool,
        typer.Option(
            "--partial",
            help="Download what a stopped or cancelled run left for a rerun: content cache, "
            "parsed filings, ledgers (merged here), logs",
        ),
    ] = False,
    version: Annotated[
        int | None,
        typer.Option(
            min=1,
            help="Notebook version to read (a run cancelled at the 12-hour limit is not the "
            "latest run the Kaggle CLI serves)",
        ),
    ] = None,
) -> None:
    """Download the session's summaries (sizes shown first) and merge its ledgers into this
    laptop's, so the spend ceilings stay global. ``--review`` fetches the review pack instead."""
    from docrag.offload.common import read_json
    from docrag.remote.kaggle import REVIEW_PREFIX, KaggleError, fetch, list_outputs, staging_root

    if large or review or partial:  # the summaries alone are small; list before a big one
        try:
            files = list_outputs(session, version=version)
            console.print(
                f"session {session} outputs: {len(files)} files, {_sizes(files)}", markup=False
            )
        except KaggleError as e:
            console.print(f"could not list the outputs ({e}); downloading anyway", markup=False)
    if review:  # its size from the manifest fetched with the summaries
        manifest = read_json(
            staging_root() / "outputs" / session / REVIEW_PREFIX / "review_pack.json"
        )
        if manifest:
            console.print(
                f"review pack: {len(manifest.get('files', []))} files, "
                f"{_mb(manifest.get('bytes', 0))}",
                markup=False,
            )
    res = fetch(
        session, large=large, review=review, overwrite=overwrite, partial=partial, version=version
    )
    n, size = res["files"]
    console.print(f"downloaded {n} files ({_mb(size)}) to {res['dest']}", markup=False)
    if res.get("partial"):
        console.print_json(json.dumps(res["partial"]))
    if res.get("review_pack"):
        rp = res["review_pack"]
        console.print(
            f"installed into data/: {rp['copied']} copied, {rp['already_there']} already there, "
            f"{len(rp['replaced'])} replaced, {len(rp['conflicts'])} conflicts; "
            f"{rp['candidates']} candidates ({rp['review_crops']} review crops), "
            f"{rp['parsed_docs']} enriched filings (parse {rp['parse_signature']}), "
            f"{rp['chart_crops']} chart crops",
            markup=False,
        )
        if rp["conflicts"]:
            console.print(
                f"kept your different local files (rerun with --overwrite to replace): "
                f"{rp['conflicts'][:5]}",
                markup=False,
            )
        console.print("next: uv run docrag eval-review; uv run docrag chart-label", markup=False)
    if res.get("ledgers"):
        led = res["ledgers"]
        est = sum(e["usd"] for e in led.get("spend_estimates", []))
        console.print(
            f"spend now ${led['spend_usd']:.4f} in total"
            + (f" (incl. ${est:.2f} estimated)" if est else "")
            + f"; by family {led['spend_by_family_usd']}",
            markup=False,
        )
    if res.get("summary"):
        sm = res["summary"]
        console.print(
            f"session {sm['session']}: {'complete' if sm['complete'] else 'NOT complete'}; "
            + "; ".join(f"{r['step']}: {r['status']}" for r in sm["steps"]),
            markup=False,
        )


def main() -> None:
    """Console entry point: ``app()`` plus a clean exit when a model's quota is used up.

    A quota stop is expected on free tiers: print the one-line message (which model, when it
    resets, "rerun the same command to continue") and exit with a distinct code instead of a
    traceback. Nothing is retried and no other model is tried.
    """
    from docrag.utils.budget import EXIT_CODE_TIME_BUDGET, TimeBudgetStop
    from docrag.utils.cost import SpendCeilingExceeded
    from docrag.utils.usage import EXIT_CODE_QUOTA_STOP, QuotaStop

    try:
        app()
    except TimeBudgetStop as e:
        console.print(f"STOPPED (time budget): {e}", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(EXIT_CODE_TIME_BUDGET) from None
    except QuotaStop as e:
        console.print(str(e), markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(EXIT_CODE_QUOTA_STOP) from None
    except SpendCeilingExceeded as e:
        # Same exit code as scripts/run_ablations.py; the reply that crossed the ceiling is
        # already cached, so raising the ceiling and rerunning loses nothing.
        console.print(f"STOPPED: {e}", markup=False, highlight=False, soft_wrap=True)
        raise SystemExit(EXIT_CODE_SPEND_CEILING) from None


if __name__ == "__main__":
    main()

"""`docrag next`: read-only, prints the single next step, stops at human steps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.ingest.acquire import RERENDER_MARKER
from docrag.next_step import next_step, render_step, suggest_vision_docs
from docrag.utils.logging import get_console
from tests.test_status import _tree, _write

UA = "DocRAG test tester@example.org"
KEYS = ("MISTRAL_API_KEY", "GEMINI_API_KEY")


def _inline(confirmed: bool = False) -> dict[str, Any]:
    settings = get_settings()
    inline: dict[str, Any] = {
        "corpus.manifest": (settings.raw_dir / "manifest.json").as_posix(),
        "eval.goldset": (settings.eval_dir / "goldset.jsonl").as_posix(),
    }
    # Explicit either way, so the "confirm the limits" step is tested whatever base.yaml says.
    for role in load_config(DEFAULT_BASE_CONFIG).models.llm_keys():
        inline[f"models.{role}.limits.confirmed"] = confirmed
    return inline


def _corpus(n: int = 3, rerendered: bool = True, layout: bool = True) -> list[str]:
    """``layout``: Session 0 ran on Kaggle and its complete summary was fetched."""
    settings = get_settings()
    ids = [f"CO{i}_2024" for i in range(n)]
    docs = [{"doc_id": d, "n_pages": 10} for d in ids]
    _write(settings.raw_dir / "manifest.json", json.dumps({"documents": docs}))
    for d in ids:
        if rerendered:
            _write(settings.raw_dir / d / RERENDER_MARKER)
    if layout:
        _session0(uploaded=True, pushed=True, started=True, summary={"complete": True, "steps": []})
    return ids


def _session0(
    uploaded: bool = False,
    pushed: bool = False,
    started: bool = False,
    summary: dict[str, Any] | None = None,
) -> None:
    _session("0", uploaded, pushed, started, summary)


def _session(
    name: str,
    uploaded: bool = True,
    pushed: bool = False,
    started: bool = False,
    summary: dict[str, Any] | None = None,
) -> None:
    """What the laptop knows about Kaggle session ``name`` (pushes, the fetched summary)."""
    root = get_settings().data_dir / "kaggle"
    if uploaded:
        _write(root / "datasets" / "docrag-raw.uploaded.json", "{}")
    if pushed:
        _write(
            root / "sessions" / f"{name}.pushes.json",
            json.dumps({"pushes": [{"started": started}]}),
        )
    if summary is not None:
        _write(root / "outputs" / name / "summary.json", json.dumps(summary))


DONE = {"complete": True, "steps": []}


def _corpus_stats(signature: str, repaired: int) -> None:
    _write(
        get_settings().results_dir / "tables" / "corpus_stats.md",
        f"from the cached layout parse (layout signature `{signature}`); regenerate after "
        f"re-parsing.\n\nText repair: mojibake was undone in {repaired:,} elements before "
        "counting.\n",
    )
    _write(
        get_settings().results_dir / "tables" / "corpus_stats.csv",
        "scope,key,tables_to_summarize,figures_above_min_area\ntotal,all,40,6\n",
    )


def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in KEYS:
        monkeypatch.setenv(k, "test-key-not-real")
    get_settings.cache_clear()


def _repair_off() -> dict[str, Any]:
    return {"ingest.repair_mojibake": False}


def _checked(models: list[dict[str, Any]]) -> None:
    _write(get_settings().cache_dir / "check_models.json", json.dumps({"models": models}))


def test_empty_checkout_starts_with_the_download_and_writes_nothing(tmp_path: Path) -> None:
    before = _tree(tmp_path)
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert step.command == "uv run docrag acquire" and not step.human
    render_step(step, get_console())
    assert _tree(tmp_path) == before


def test_unrendered_filings_are_re_rendered_first() -> None:
    _corpus(rerendered=False, layout=False)
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert step.command == "uv run docrag acquire --rerender --redownload"
    assert "0/3 filings re-rendered" in step.why


def test_the_layout_parse_is_kaggle_session_0_never_the_laptop() -> None:
    _corpus(layout=False)  # re-rendered; Session 0 not run yet
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert step.command == "uv run docrag kaggle upload-raw" and "Kaggle" in step.who
    _session0(uploaded=True)
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert step.command == "uv run docrag kaggle push 0" and not step.human
    _session0(uploaded=True, pushed=True)
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert not step.human and step.command == "uv run docrag kaggle push 0 --run"  # no keys
    _session0(uploaded=True, pushed=True, started=True)
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert "kaggle fetch 0" in step.command and step.who == "Kaggle GPU"
    bad = {"complete": False, "steps": [{"step": "docrag ingest --stub", "status": "failed"}]}
    _session0(uploaded=True, pushed=True, started=True, summary=bad)
    step = next_step(DEFAULT_BASE_CONFIG, _inline())
    assert step.human and "docrag ingest --stub (failed)" in step.what


def test_mojibake_follow_up_after_the_reparse() -> None:
    _corpus()
    on = {**_inline(), "ingest.repair_mojibake": True}  # as before Session 0 (D34)
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=on)
    _corpus_stats("0000000000000000", 39783)  # from the old parse
    step = next_step(DEFAULT_BASE_CONFIG, on)
    assert step.command == "uv run docrag corpus-stats"

    _corpus_stats(cfg.layout_signature(), 12)
    step = next_step(DEFAULT_BASE_CONFIG, on)
    assert step.human and "repair_mojibake: false" in step.command and "12 elements" in step.what

    # still many repairs: the repair stays on and the checklist moves on (to the API keys)
    _corpus_stats(cfg.layout_signature(), 5000)
    step = next_step(DEFAULT_BASE_CONFIG, on)
    assert "API keys" in step.title


def test_model_check_verdicts_drive_the_next_step(monkeypatch: pytest.MonkeyPatch) -> None:
    _corpus()
    _keys(monkeypatch)
    inline = {**_inline(), **_repair_off()}
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.command == "uv run docrag check-models" and step.who == "API"

    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    answerer = cfg.models.llm("answerer")
    billing = "Enable billing in the Mistral console, keep the list prices"
    _checked(
        [
            {
                "model": answerer.model,
                "roles": ["answerer"],
                "verdict": "billing required (402/403)",
                "action": billing,
            }
        ]
    )
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.human and answerer.model in step.title and billing in step.what

    # usable on free mode but the prices are still the list prices -> set them to 0
    _checked(
        [
            {
                "model": answerer.model,
                "roles": ["answerer"],
                "verdict": "usable on free mode",
                "action": "set input_price_per_m and output_price_per_m to 0.0",
            }
        ]
    )
    priced = answerer.input_price_per_m or answerer.output_price_per_m
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert ("price" in step.what) == bool(priced)

    # a failed Gemini probe (no verdict) also stops the checklist
    _checked([{"model": "gemini-x", "roles": ["judge"], "verdict": None, "text_ok": False}])
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.human and "gemini-x" in step.title


def test_session_e_follows_the_model_check_and_limits_do_not_block_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _corpus()
    _keys(monkeypatch)
    _checked([])
    _corpus_stats("x", 0)
    inline = {**_inline(), **_repair_off()}  # limits still unconfirmed (placeholders)
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.command == "uv run docrag kaggle push E" and "Kaggle" in step.who
    _session("E", pushed=True)
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    # E needs the API keys: started from the notebook editor, never with push --run
    assert step.human and "Save & Run All" in step.command and "push E --run" not in step.command
    _session("E", pushed=True, started=True)
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert "kaggle fetch E" in step.command and step.who == "Kaggle CPU"
    _session("E", pushed=True, started=True, summary=DONE)
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.command == "uv run docrag kaggle fetch E --review"


def _through_session_e(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[str]]:
    ids = _corpus()
    _keys(monkeypatch)
    _checked([])
    _session("E", pushed=True, started=True, summary=DONE)
    return {**_inline(), **_repair_off()}, ids


def test_session_a_starts_before_the_review_and_runs_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inline, ids = _through_session_e(monkeypatch)
    ev = get_settings().eval_dir
    _write(ev / "candidates.jsonl", "\n".join(["{}"] * 4) + "\n")  # the review pack
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.command == "uv run docrag kaggle push A"
    _session("A", pushed=True, started=True)  # running: the review does not wait for it

    _write(
        ev / "review_progress.json",
        json.dumps({"c1": {"status": "accepted"}, "c2": {"status": "skipped"}}),
    )
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.human and step.command == "uv run docrag eval-review"
    assert "1/4 candidates decided" in step.why  # skipped is not a decision

    _write(
        ev / "review_progress.json",
        json.dumps({f"c{i}": {"status": "accepted"} for i in range(4)}),
    )
    gold = [{"gold_doc_id": ids[0]}] * 3 + [{"gold_doc_id": ids[1]}]
    _write(ev / "goldset.jsonl", "\n".join(json.dumps(g) for g in gold) + "\n")
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.human and step.command == "uv run docrag chart-label"

    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    labels = {f"chart{i}": {} for i in range(cfg.planning.chart_label_sample)}
    _write(ev / "chart_labels.json", json.dumps(labels))
    # pipeline B on all filings (the default, D41): no subset to choose; wait for Session A
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert "kaggle fetch A" in step.command and "vision.doc_ids" not in step.command
    subset = {**inline, "planning.vision_subset_share": 0.25}  # a CPU-only host (D12)
    step = next_step(DEFAULT_BASE_CONFIG, subset)
    assert step.human and f"vision.doc_ids: [{ids[0]}]" in step.command

    _session("A", pushed=True, started=True, summary=DONE)
    step = next_step(DEFAULT_BASE_CONFIG, inline)
    assert step.human and "limits" in step.title  # before the sweep, not before Session E
    confirmed = {**_inline(confirmed=True), **_repair_off()}
    step = next_step(DEFAULT_BASE_CONFIG, confirmed)
    gate_cmd = "uv run docrag gate; uv run docrag ablate --dry-run"
    assert not step.human and step.command == gate_cmd and "Gate" in step.title
    kaggle = get_settings().data_dir / "kaggle"
    failing = {"sweep_ok": False, "checks": [{"check": "budget", "ok": False}]}
    _write(kaggle / "gate.json", json.dumps(failing))
    step = next_step(DEFAULT_BASE_CONFIG, confirmed)
    assert step.human and step.command == gate_cmd and "budget" in step.why
    _write(kaggle / "gate.json", json.dumps({"sweep_ok": True, "checks": []}))
    step = next_step(DEFAULT_BASE_CONFIG, confirmed)
    assert step.command == "uv run docrag kaggle upload eval"
    _write(kaggle / "datasets" / "docrag-eval.uploaded.json", "{}")
    step = next_step(DEFAULT_BASE_CONFIG, confirmed)
    assert step.command == "uv run docrag kaggle push B"


def test_vision_subset_suggestion_covers_the_planned_share() -> None:
    settings = get_settings()
    gold = (
        [{"gold_doc_id": "A"}] * 5
        + [{"gold_doc_id": "B"}] * 3
        + [{"gold_doc_id": "C"}] * 2
        + [{"gold_doc_id": "D"}] * 10
    )
    _write(settings.eval_dir / "goldset.jsonl", "\n".join(json.dumps(g) for g in gold))
    cfg = load_config(
        DEFAULT_BASE_CONFIG,
        inline={**_inline(), "planning.vision_subset_share": 0.6},
    )
    assert suggest_vision_docs(cfg) == ["D", "A"]  # 10/20 < 60%, then 15/20 >= 60%


def test_next_cli_prints_json() -> None:
    result = CliRunner().invoke(app, ["next", "--json"])
    assert result.exit_code == 0, result.output
    step = json.loads(result.output)
    assert {"title", "command", "what", "who", "expected", "why", "human"} <= set(step)

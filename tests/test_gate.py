"""`docrag gate`: the owner's conditions for starting the sweep without asking."""

from __future__ import annotations

import json
from typing import Any

import pytest

from docrag import gate
from docrag.config import (
    DEFAULT_BASE_CONFIG,
    arm_factor,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.gate import run_gate, vision_arm_file
from tests.test_next_step import DONE, _inline, _session
from tests.test_status import _write

SPEND = {
    "ceiling_usd": 19.0,
    "spent_usd": 3.0,
    "by_family": {
        "google": {"spent_usd": 2.5, "ceiling_usd": 11.0},
        "mistral": {"spent_usd": 0.5, "ceiling_usd": 8.0},
    },
}
SWEEP = {"google": 5.0, "mistral": 5.0}


def _ready(n_gold: int = 150, labels: int = 40, passed: bool = True) -> dict[str, Any]:
    settings = get_settings()
    _write(
        settings.eval_dir / "goldset.jsonl",
        "".join(json.dumps({"qid": f"q{i}", "verified_by": "me"}) + "\n" for i in range(n_gold)),
    )
    _write(
        settings.eval_dir / "chart_labels.json", json.dumps({f"c{i}": {} for i in range(labels)})
    )
    for s in ("0", "E", "A"):
        _session(s, pushed=True, started=True, summary=DONE)
    out = settings.data_dir / "kaggle" / "outputs"
    checks = {
        f"text {e} (max_length 1024)": {"passed": passed, "min": 0.99999 if passed else 0.98}
        for e in ("bge-m3", "bge-small", "e5-base")
    }
    for v in ("colsmol-256m", "colqwen2.5"):
        checks[f"pages {v}"] = {"passed": True, "min": 0.99995}
    _write(
        out / "A" / "results" / "tables" / "embed_validation.json", json.dumps({"checks": checks})
    )
    bench = [
        {"embedder": "colsmol-256m", "cuda_dtype": "float32", "status": "ok", "nonfinite_pages": 0},
        {"embedder": "colqwen2.5", "cuda_dtype": "float32", "status": "ok", "nonfinite_pages": 0},
        {"embedder": "colqwen2.5", "cuda_dtype": "float16", "status": "NaN/inf"},  # not used
    ]
    bench = [{**r, "device_map": "single"} for r in bench]
    _write(out / "A" / "results" / "tables" / "vision_bench.json", json.dumps({"runs": bench}))
    models = [{"model": "m", "verdict": "usable (paid plan)"}]
    _write(out / "E" / "data" / "cache" / "check_models.json", json.dumps({"models": models}))
    return _inline()


def _by_name(res: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {c["check"]: c for c in res["checks"]}


def test_everything_ready_passes_with_the_vision_arm() -> None:
    inline = _ready()
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    assert res["sweep_ok"], res["checks"]
    google = next(r for r in res["budget"] if r["family"] == "google")
    # remaining = min(credit 10.0, ceiling 11) - 2.5 spent; 15% headroom
    assert google["limit_usd"] == 10.0 and google["allowed_usd"] == pytest.approx(0.85 * 7.5)
    # the vision arm is one of the sweep's runs (D59): checked with it, nothing apart
    arm = res["vision_arm"]
    assert arm["in_sweep"] and arm["ok"] and "extra_usd" not in arm
    saved = json.loads((get_settings().data_dir / "kaggle" / "gate.json").read_text("utf-8"))
    assert saved["sweep_ok"] is True


@pytest.mark.parametrize(
    ("change", "failing"),
    [
        ({"n_gold": 149}, "goldset"),
        ({"labels": 39}, "chart labels"),
        ({"passed": False}, "Session A validation"),
    ],
)
def test_each_missing_condition_stops_the_gate(change: dict[str, Any], failing: str) -> None:
    inline = _ready(**change)
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    assert not res["sweep_ok"]
    assert [c["check"] for c in res["checks"] if not c["ok"]] == [failing]


def test_budget_needs_headroom_on_every_provider() -> None:
    inline = _ready()
    # Mistral: min(credit 8.47, ceiling 8) - 0.5 = 7.5 remaining -> at most 6.375 allowed
    res = run_gate(
        DEFAULT_BASE_CONFIG, spend=SPEND, sweep={"google": 1.0, "mistral": 6.5}, inline=inline
    )
    assert not res["sweep_ok"]
    failing = [c for c in res["checks"] if not c["ok"]]
    assert len(failing) == 1 and failing[0]["check"].startswith("budget")
    mistral = next(r for r in res["budget"] if r["family"] == "mistral")
    assert not mistral["fits"] and mistral["allowed_usd"] == pytest.approx(6.375)
    # the vision arm cannot pass when the sweep alone does not
    assert res["vision_arm"]["ok"] is False


def test_a_waiting_vision_arm_needs_its_own_budget_room(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """As it was before D59, while the arm waited in configs/ablations_optional/."""
    monkeypatch.setattr(gate, "VISION_ARM", vision_arm_file())
    monkeypatch.setattr(gate, "VISION_ARM_IN_SWEEP", tmp_path / "not-in-the-sweep.yaml")
    inline = _ready()
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    arm = res["vision_arm"]
    assert arm["ok"] and arm["extra_usd"]["mistral"] > 0 and arm["extra_usd"]["google"] > 0
    tight = {"google": 0.85 * 7.5 - 0.001, "mistral": 1.0}  # the sweep fits, sweep + arm not
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=tight, inline=inline)
    assert res["sweep_ok"] and res["vision_arm"]["ok"] is False


def test_vision_arm_is_one_factor_against_pipeline_b() -> None:
    assert vision_arm_file() in list_ablation_files()  # in the sweep since D59
    assert gate.sweep_page_embedders(DEFAULT_BASE_CONFIG) == ["colqwen2.5", "colsmol-256m"]
    base = load_config(DEFAULT_BASE_CONFIG)
    arm = load_config(DEFAULT_BASE_CONFIG, [vision_arm_file()])
    assert arm_factor(DEFAULT_BASE_CONFIG, base, arm) == "vision_embedder"
    assert arm.run.reference == "pipeline_B" and arm.vision.embedder == "colqwen2.5"
    ref = load_config(DEFAULT_BASE_CONFIG, [vision_arm_file().parent / "pipeline_B.yaml"])
    assert arm.vision_index_signature() != ref.vision_index_signature()
    assert arm.run_hash() != ref.run_hash()


A_STEPS = [  # Session A as it ran (2026-12-11): its ColQwen2.5 page step failed, the last never ran
    {"step": "docrag embed-all --texts", "status": "ok"},
    {"step": "docrag vision-bench", "status": "ok"},
    {"step": "docrag embed-all --pages colsmol-256m", "status": "ok"},
    {"step": "docrag embed-validate", "status": "ok"},
    {"step": "docrag embed-all --pages colqwen2.5", "status": "failed"},
]
A2_STEPS = [
    {"step": "docrag embed-all --pages colqwen2.5", "status": "ok"},
    {"step": "docrag embed-validate --only colqwen2.5", "status": "ok"},
]
A3_STEPS = [
    {"step": "docrag vision-bench --only colqwen2.5 float32", "status": "ok"},
    *A2_STEPS,
]


def test_session_a_counts_as_complete_once_a2_ran_what_it_left_undone() -> None:
    from tests.test_embed_direct import A_BENCH

    inline = _ready()
    out = get_settings().data_dir / "kaggle" / "outputs"
    _session("A", pushed=True, started=True, summary={"complete": False, "steps": A_STEPS})
    _write(out / "A" / "results" / "tables" / "vision_bench.json", json.dumps({"runs": A_BENCH}))
    smol = {"pages colsmol-256m": {"passed": True, "min": 1.0}}
    texts = {
        f"text {e} (max_length 1024)": {"passed": True, "min": 1.0}
        for e in ("bge-m3", "bge-small", "e5-base")
    }
    _write(
        out / "A" / "results" / "tables" / "embed_validation.json",
        json.dumps({"checks": {**texts, **smol}}),
    )

    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    a = _by_name(res)["session A"]
    assert not a["ok"] and "embed-all --pages colqwen2.5" in a["detail"]
    assert "embed-validate --only colqwen2.5" in a["detail"] and "A2" in a["detail"]

    # A2 ran both: A is complete; the ColQwen2.5 check is read from A2's output. The vision arm
    # is one of the sweep's runs (D59), and even a float16 check that passes fails the sweep's
    # validation: page vectors in half precision stay out of every result (PROGRESS.md D56)
    _session("A2", pushed=True, started=True, summary={"complete": True, "steps": A2_STEPS})
    qwen = {"pages colqwen2.5 (float16 vs CPU float32)": {"passed": True, "min": 0.9991}}
    _write(
        out / "A2" / "results" / "tables" / "embed_validation.json",
        json.dumps({"checks": {**texts, **smol, **qwen}}),
    )
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    by = _by_name(res)
    assert by["session A"]["ok"] and "complete with session A2" in by["session A"]["detail"]
    assert [c["check"] for c in res["checks"] if not c["ok"]] == ["Session A validation"]
    assert "colqwen2.5: float16 on the GPU" in by["Session A validation"]["detail"]
    assert not res["sweep_ok"] and not res["vision_arm"]["ok"]

    # as A2 ran (D56): below the float16 threshold as well
    qwen_bad = {"pages colqwen2.5 (float16 vs CPU float32)": {"passed": False, "min": 0.9895}}
    _write(
        out / "A2" / "results" / "tables" / "embed_validation.json",
        json.dumps({"checks": {**texts, **smol, **qwen_bad}}),
    )
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    assert not res["sweep_ok"]
    assert "colqwen2.5 (min cosine 0.989500)" in _by_name(res)["Session A validation"]["detail"]

    # A3 re-ran both in float32 (D57): its float32-only benchmark and its check at 0.9999
    # supersede A2's float16 ones, so the sweep may run, the vision arm with it
    _session("A3", pushed=True, started=True, summary={"complete": True, "steps": A3_STEPS})
    a3 = out / "A3" / "results" / "tables"
    spread_ok = {**A_BENCH[1], "status": "ok", "seconds_per_page": 3.1, "nonfinite_pages": 0}
    _write(
        a3 / "vision_bench.json",
        json.dumps({"runs": [A_BENCH[0], spread_ok], "superseded": A_BENCH[1:]}),
    )
    qwen32 = {"pages colqwen2.5": {"passed": True, "min": 0.99996}}
    _write(a3 / "embed_validation.json", json.dumps({"checks": {**texts, **smol, **qwen32}}))
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    assert res["sweep_ok"], res["checks"]
    assert _by_name(res)["Session A validation"]["detail"] == "passed"
    assert res["vision_arm"]["in_sweep"] and res["vision_arm"]["ok"]

    # a float32 check below 0.9999 keeps it out
    qwen32_bad = {"pages colqwen2.5": {"passed": False, "min": 0.9995}}
    _write(a3 / "embed_validation.json", json.dumps({"checks": {**texts, **smol, **qwen32_bad}}))
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    assert not res["sweep_ok"]
    detail = _by_name(res)["Session A validation"]["detail"]
    assert "colqwen2.5 (min cosine 0.999500)" in detail and "float16" not in detail


def test_a_page_embedder_with_no_working_gpu_configuration_fails_validation() -> None:
    inline = _ready()
    bench = [
        {
            "embedder": "colsmol-256m",
            "cuda_dtype": "float32",
            "device_map": "single",
            "status": "ok",
        },
        {
            "embedder": "colqwen2.5",
            "cuda_dtype": "float32",
            "device_map": "auto",
            "status": "error",
        },
    ]
    out = get_settings().data_dir / "kaggle" / "outputs"
    _write(out / "A" / "results" / "tables" / "vision_bench.json", json.dumps({"runs": bench}))
    res = run_gate(DEFAULT_BASE_CONFIG, spend=SPEND, sweep=SWEEP, inline=inline)
    assert not res["sweep_ok"]  # the vision arm, one of the sweep's runs, uses ColQwen2.5
    detail = _by_name(res)["Session A validation"]["detail"]
    assert "colqwen2.5 benchmark: no working GPU configuration" in detail


def test_the_demo_session_is_costed_as_one_answer_and_gated_on_its_own_record() -> None:
    """Session D (D66): one answer with the base config at the sweep's per-call bounds, no judge
    call; `docrag gate --demo` writes gate_demo.json and leaves the sweep's gate.json alone."""
    from docrag.eval.quota_plan import (
        _answer_input_tokens,
        _sweep_prompts,
        cost_at_config_prices,
        demo_cost_by_family,
    )

    inline = _ready()
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    worst = demo_cost_by_family(cfg)
    model = cfg.answerer_model
    expected = cost_at_config_prices(
        model,
        _answer_input_tokens(cfg, _sweep_prompts(cfg)[0]),
        cfg.planning.output_tokens["answer"] + model.reasoning_reserve_tokens,
    )
    assert cfg.retrieval.query_transform == "none"  # base: the answer is the only call
    assert worst == {model.family: pytest.approx(expected)}
    assert cfg.models.llm(cfg.eval.judge).family not in worst or model.family == (
        cfg.models.llm(cfg.eval.judge).family
    )
    assert demo_cost_by_family(cfg, questions=10)[model.family] == pytest.approx(10 * expected)
    kaggle = get_settings().data_dir / "kaggle"
    res = run_gate(
        DEFAULT_BASE_CONFIG, spend=SPEND, sweep=worst, inline=inline, out_name="gate_demo.json"
    )
    assert res["sweep_ok"], res["checks"]
    assert (kaggle / "gate_demo.json").exists() and not (kaggle / "gate.json").exists()
    row = next(r for r in res["budget"] if r["family"] == model.family)
    assert row["sweep_usd"] == pytest.approx(expected, abs=1e-4) and row["fits"]

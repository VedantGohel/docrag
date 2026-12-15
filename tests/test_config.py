"""Config resolution, strict validation, hash stability and the one-factor ablation rule."""

from __future__ import annotations

import pytest

from docrag.config import (
    ABLATIONS_DIR,
    DEFAULT_BASE_CONFIG,
    ablation_factor,
    arm_factor,
    deep_merge,
    diff_factors,
    expand_dotted,
    list_ablation_files,
    load_config,
)


def test_base_config_loads() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    assert cfg.pipeline == "A"
    assert cfg.embedder.name in cfg.models.embedders
    assert len(cfg.run_hash()) == 16


def test_hash_is_stable_and_ignores_run_name() -> None:
    a = load_config(DEFAULT_BASE_CONFIG)
    b = load_config(DEFAULT_BASE_CONFIG, inline={"run.name": "something_else", "run.notes": "x"})
    assert a.run_hash() == b.run_hash()
    assert a.canonical_json() == b.canonical_json()


def test_hash_changes_when_any_factor_changes() -> None:
    a = load_config(DEFAULT_BASE_CONFIG)
    hashes = {a.run_hash()}
    for key, val in [
        ("retrieval.top_k", 3),
        ("chunking.strategy", "fixed"),
        ("embedder.name", "bge-small"),
        ("pipeline", "B"),
        ("ingest.table_repr", "html"),
        ("run.seed", 7),
    ]:
        h = load_config(DEFAULT_BASE_CONFIG, inline={key: val}).run_hash()
        assert h not in hashes, f"{key}={val} did not change the hash"
        hashes.add(h)


def test_unknown_key_fails_loudly() -> None:
    with pytest.raises(ValueError):
        load_config(DEFAULT_BASE_CONFIG, inline={"retrieval.topk": 3})
    with pytest.raises(ValueError):
        load_config(DEFAULT_BASE_CONFIG, inline={"chunkin": {"strategy": "fixed"}})


def test_invalid_enum_fails() -> None:
    with pytest.raises(ValueError):
        load_config(DEFAULT_BASE_CONFIG, inline={"chunking.strategy": "giant"})


def test_dangling_model_reference_fails() -> None:
    with pytest.raises(ValueError):
        load_config(DEFAULT_BASE_CONFIG, inline={"embedder.name": "nope"})
    with pytest.raises(ValueError):
        load_config(DEFAULT_BASE_CONFIG, inline={"generation.model": "nope"})


def test_overlap_must_be_smaller_than_chunk() -> None:
    with pytest.raises(ValueError):
        load_config(DEFAULT_BASE_CONFIG, inline={"chunking.overlap_tokens": 512})


def test_every_ablation_arm_varies_exactly_one_factor() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    files = list_ablation_files(ABLATIONS_DIR)
    assert files, "no ablation arms found"
    seen: dict[str, str] = {}
    for f in files:
        arm = load_config(DEFAULT_BASE_CONFIG, [f])
        if arm.run.arm_kind == "baseline":
            continue
        factor = arm_factor(DEFAULT_BASE_CONFIG, base, arm)  # against run.reference if set
        assert factor
        assert arm.run_hash() not in seen, f"{f.name} duplicates {seen[arm.run_hash()]}"
        seen[arm.run_hash()] = f.name


def test_two_factor_arm_is_rejected() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    arm = load_config(
        DEFAULT_BASE_CONFIG, inline={"retrieval.top_k": 3, "chunking.strategy": "fixed"}
    )
    with pytest.raises(ValueError, match="varies 2 factors"):
        ablation_factor(base, arm)


def test_non_factor_change_is_rejected() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    arm = load_config(DEFAULT_BASE_CONFIG, inline={"retrieval.rrf_k": 10})
    with pytest.raises(ValueError, match="non-factor"):
        ablation_factor(base, arm)


def test_identical_arm_is_rejected() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    with pytest.raises(ValueError, match="does not differ"):
        ablation_factor(base, load_config(DEFAULT_BASE_CONFIG))


def test_diff_factors_lists_dotted_paths() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    arm = load_config(DEFAULT_BASE_CONFIG, inline={"retrieval.top_k": 3})
    assert diff_factors(base, arm) == ["retrieval.top_k"]


def test_circular_eval_assertion() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    cfg.assert_generator_differs_from_answerer()  # base config must be non-circular
    bad = load_config(
        DEFAULT_BASE_CONFIG,
        inline={"eval.question_generator": "answerer"},
    )
    with pytest.raises(ValueError, match="Circular eval"):
        bad.assert_generator_differs_from_answerer()


def test_index_signature_ignores_retrieval_settings() -> None:
    a = load_config(DEFAULT_BASE_CONFIG)
    b = load_config(DEFAULT_BASE_CONFIG, inline={"retrieval.top_k": 12, "retrieval.rerank": False})
    c = load_config(DEFAULT_BASE_CONFIG, inline={"chunking.strategy": "fixed"})
    assert a.index_signature() == b.index_signature()
    assert a.index_signature() != c.index_signature()
    assert a.parse_signature() == c.parse_signature()


def test_deep_merge_and_expand_dotted() -> None:
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}) == {"a": {"b": 9, "c": 2}}
    assert expand_dotted({"a.b.c": 1, "a.d": 2}) == {"a": {"b": {"c": 1}, "d": 2}}

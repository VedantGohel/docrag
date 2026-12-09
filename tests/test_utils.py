"""Spend ceiling and content cache behaviour."""

from __future__ import annotations

from pathlib import Path

import pytest

from docrag.config import LLMModelConfig
from docrag.schemas import Usage
from docrag.utils.cache import ContentCache, content_key
from docrag.utils.cost import SpendCeilingExceeded, SpendTracker, price


def _cfg() -> LLMModelConfig:
    return LLMModelConfig(
        provider="stub", model="stub", family="stub", input_price_per_m=1.0, output_price_per_m=5.0
    )


def test_price_math() -> None:
    cfg = _cfg()
    assert price(cfg, 1_000_000, 0) == pytest.approx(1.0)
    assert price(cfg, 0, 1_000_000) == pytest.approx(5.0)
    assert price(cfg, 1_000_000, 0, cache_read_tokens=1_000_000) == pytest.approx(0.1)


def test_spend_tracker_aborts_over_ceiling(tmp_path: Path) -> None:
    tr = SpendTracker(ledger_dir=tmp_path, ceiling_usd=0.05)
    tr.record(Usage(cost_usd=0.02))
    tr.record(Usage(cost_usd=0.02))
    assert tr.total_usd == pytest.approx(0.04)
    assert tr.total_calls == 2
    with pytest.raises(SpendCeilingExceeded):
        tr.record(Usage(cost_usd=0.02))
    tr.close()


def test_spend_tracker_projection_check(tmp_path: Path) -> None:
    tr = SpendTracker(ledger_dir=tmp_path, ceiling_usd=1.0)
    tr.check_projection(0.5)
    with pytest.raises(SpendCeilingExceeded):
        tr.check_projection(1.5, what="ablation sweep")
    tr.close()


def test_spend_tracker_persists_across_instances(tmp_path: Path) -> None:
    a = SpendTracker(ledger_dir=tmp_path, ceiling_usd=10)
    a.record(Usage(cost_usd=0.5))
    a.close()
    b = SpendTracker(ledger_dir=tmp_path, ceiling_usd=10)
    assert b.total_usd == pytest.approx(0.5)
    b.close()


def test_content_key_is_stable_and_sensitive() -> None:
    k1 = content_key(b"image", "prompt", "v1")
    k2 = content_key(b"image", "prompt", "v1")
    k3 = content_key(b"image", "prompt", "v2")
    assert k1 == k2 and k1 != k3
    assert content_key({"a": 1, "b": 2}) == content_key({"b": 2, "a": 1})


def test_content_cache_hit_rate(tmp_path: Path) -> None:
    c = ContentCache(directory=tmp_path)
    calls = 0

    def fn() -> dict[str, int]:
        nonlocal calls
        calls += 1
        return {"x": 1}

    v1, cached1 = c.get_or_call("vlm", "k", fn)
    v2, cached2 = c.get_or_call("vlm", "k", fn)
    assert v1 == v2 == {"x": 1}
    assert (cached1, cached2) == (False, True)
    assert calls == 1
    assert c.stats.hits == 1 and c.stats.misses == 1
    assert c.stats.hit_rate == pytest.approx(0.5)
    c.close()


def test_st_embedder_never_exceeds_the_models_own_sequence_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """embedder.max_length (1024) is sized for BGE-M3; 512-position models must stay at 512."""
    import sys
    import types

    from docrag.config import EmbedderModelConfig, EmbedderSelection
    from docrag.index.embedders import STEmbedder

    class FakeST:
        native = 512

        def __init__(self, hf_id: str, **kwargs: object) -> None:
            self.max_seq_length = self.native

    monkeypatch.setitem(
        sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST)
    )
    sel = EmbedderSelection(name="bge-small", max_length=1024)
    small = STEmbedder(EmbedderModelConfig(hf_id="BAAI/bge-small-en-v1.5", dim=384), sel, "cpu")
    assert small._load().max_seq_length == 512
    FakeST.native = 8192
    m3 = STEmbedder(EmbedderModelConfig(hf_id="BAAI/bge-m3", dim=1024), sel, "cpu")
    assert m3._load().max_seq_length == 1024

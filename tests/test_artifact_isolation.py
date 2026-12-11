"""Stub and real artifacts never stand in for each other (found in the branch review).

* A text or vision index built with the offline stub embedders must never be reused by a real
  run, and an index built from one enrichment must not be reused after the enrichment models
  change.
* A stub evaluation run must never overwrite, or count as, the real run of the same config.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.eval import results_db
from docrag.eval.report import build_report
from docrag.eval.runner import run_ablations, run_eval, run_key
from docrag.index import store
from docrag.index import vision_index as vi
from docrag.index.embedders import HashEmbedder
from docrag.ingest.pipeline import ingest_corpus, load_parsed_corpus
from docrag.schemas import RunSummary
from tests.test_integration import GOLD, _cfg, corpus  # noqa: F401  (fixture re-export)

pytestmark = pytest.mark.integration


def test_index_signature_follows_the_enrichment_models() -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    other_vlm = load_config(
        DEFAULT_BASE_CONFIG,
        inline={  # Flash and Flash-Lite have their own limits: each gets its own new id
            "models.chart_vlm.model": "another-vlm",
            **{f"models.{r}.model": "another-lite" for r in ("question_generator", "judge")},
        },
    )
    assert other_vlm.parse_signature() != base.parse_signature()
    assert other_vlm.index_signature() != base.index_signature()  # chunks embed VLM readings
    repair = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.repair_mojibake": True})
    assert repair.vision_index_signature() != base.vision_index_signature()  # page texts
    # retrieval-only settings still share one index
    top_k = load_config(DEFAULT_BASE_CONFIG, inline={"retrieval.top_k": 3})
    assert top_k.index_signature() == base.index_signature()


def test_stub_and_real_indexes_live_apart() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    assert store.index_dir(cfg, stub=True) != store.index_dir(cfg, stub=False)
    assert store.collection_name(cfg, stub=True) != store.collection_name(cfg, stub=False)
    assert vi.vision_dir(cfg, stub=True) != vi.vision_dir(cfg, stub=False)
    assert vi.vision_collection(cfg, stub=True) != vi.vision_collection(cfg, stub=False)


def test_a_real_run_never_reuses_a_stub_index(
    corpus: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    parsed = load_parsed_corpus(cfg, stub=True)
    stub_meta = store.build_index(cfg, parsed, stub=True)
    assert stub_meta["stub"] is True and stub_meta["embedder"].startswith("hash:")

    # Stand-in for the real embedder (no model download): a different id, so reuse is visible.
    def fake_real(c: Any, stub: bool = False) -> HashEmbedder:
        return HashEmbedder(dim=c.embedder_model.dim, model_id="hash:stub" if stub else "real-st")

    monkeypatch.setattr(store, "get_embedder", fake_real)
    real_meta = store.build_index(cfg, parsed, stub=False)
    assert real_meta["stub"] is False and real_meta["embedder"] == "real-st"
    assert store.load_index(cfg, stub=False).meta["embedder"] == "real-st"
    assert store.load_index(cfg, stub=True).meta["embedder"].startswith("hash:")


def test_a_real_run_never_reuses_a_stub_vision_index(
    corpus: tuple[Path, Path],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold, pipeline="B")
    ingest_corpus(cfg, stub=True)
    parsed = load_parsed_corpus(cfg, stub=True)
    assert vi.build_vision_index(cfg, parsed, stub=True)["stub"] is True

    class FakeReal(vi.HashVisionEmbedder):
        model_id = "real-colpali"

        def __init__(self, dim: int = 128) -> None:
            super().__init__(dim)
            self.model_id = "real-colpali"

    monkeypatch.setattr(
        vi,
        "get_vision_embedder",
        lambda c, stub=False: (
            vi.HashVisionEmbedder(c.vision_embedder_model.dim)
            if stub
            else FakeReal(c.vision_embedder_model.dim)
        ),
    )
    real = vi.build_vision_index(cfg, parsed, stub=False)
    assert real["stub"] is False and real["embedder"] == "real-colpali" and real["n_new_pages"] > 0


def _real_row(cfg: Any, n: int = 99) -> None:
    results_db.upsert_run(
        RunSummary(
            run_hash=cfg.run_hash(),
            run_name="real",
            arm_factor="base",
            arm_kind="base",
            config={},
            n_questions=n,
            metrics={"accuracy": 0.77},
            per_category={},
            latency_p50_ms=1,
            latency_p95_ms=2,
            cost_usd=0,
            index_size_mb=0,
            ingest_seconds=0,
            started_at="",
            finished_at="",
        ),
        [],
        stub=False,
    )


def test_a_stub_run_never_overwrites_or_counts_as_the_real_run(
    corpus: tuple[Path, Path],  # noqa: F811
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    _real_row(cfg)
    summary = run_eval(cfg, stub=True)
    assert summary.run_hash == run_key(cfg, stub=True) != cfg.run_hash()
    rows = {r["run_hash"]: r for r in results_db.fetch_runs()}
    assert rows[cfg.run_hash()]["n_questions"] == 99  # the real run is intact
    assert rows[cfg.run_hash()]["stub"] is False and rows[summary.run_hash]["stub"] is True
    assert results_db.run_exists(cfg.run_hash())
    assert results_db.run_exists(run_key(cfg, stub=True))


def test_ablate_does_not_skip_a_real_arm_because_a_stub_run_exists(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    import yaml

    manifest, gold = corpus
    data = load_config(DEFAULT_BASE_CONFIG).model_dump(mode="json")
    data["corpus"]["manifest"] = manifest.as_posix()
    data["eval"]["goldset"] = gold.as_posix()
    data["ingest"].update(parser="pymupdf_text", dpi=72)
    data["chunking"].update(strategy="fixed", chunk_tokens=96, overlap_tokens=16)
    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(data), encoding="utf-8")
    base_cfg = load_config(base, inline={"run.arm_kind": "base"})
    ingest_corpus(base_cfg, stub=True)
    assert [s.run_name for s in run_ablations(base, only=["base"], stub=True)] == ["base"]
    # the stub run is done for stub sweeps ...
    assert run_ablations(base, only=["base"], stub=True) == []
    # ... but a real sweep still sees the real arm as pending
    assert not results_db.run_exists(base_cfg.run_hash())


def test_report_excludes_stub_runs_unless_asked(
    corpus: tuple[Path, Path],  # noqa: F811
    tmp_path: Path,
) -> None:
    manifest, gold = corpus
    cfg = _cfg(manifest, gold)
    ingest_corpus(cfg, stub=True)
    _real_row(cfg)
    run_eval(cfg, stub=True)
    out = tmp_path / "out"
    build_report(out_dir=out, with_figures=False)
    overview = (out / "tables" / "runs_overview.csv").read_text(encoding="utf-8")
    assert cfg.run_hash() in overview and run_key(cfg, stub=True) not in overview
    build_report(out_dir=out, with_figures=False, include_stub=True)
    overview = (out / "tables" / "runs_overview.csv").read_text(encoding="utf-8")
    assert run_key(cfg, stub=True) in overview
    assert len(GOLD) == 8

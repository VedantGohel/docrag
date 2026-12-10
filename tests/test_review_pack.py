"""The review pack (built in Kaggle Session E, installed on the laptop) and stored paths that
were written on another machine."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import DEFAULT_BASE_CONFIG, PipelineConfig, get_settings, load_config
from docrag.eval.review_pack import (
    MANIFEST,
    build_review_pack,
    install_review_pack,
    pack_dir,
)
from docrag.ingest.figures import resolve_crop
from docrag.ingest.pipeline import layout_dir, parsed_path
from docrag.ingest.render import page_image_path
from docrag.schemas import CandidateRecord, ElementType, ParsedDocument
from docrag.utils.paths import data_relative, resolve_stored_path

KAGGLE_DATA = "/kaggle/working/data"


def test_stored_paths_from_another_machine_resolve_here(tmp_path: Path) -> None:
    from docrag.config import REPO_ROOT

    data = get_settings().data_dir
    assert resolve_stored_path("data/processed/x.png") == REPO_ROOT / "data/processed/x.png"
    kaggle = f"{KAGGLE_DATA}/processed/layout/abc/crops/f.png"
    assert resolve_stored_path(kaggle) == data / "processed/layout/abc/crops/f.png"
    here = tmp_path / "exists.png"
    here.write_bytes(b"x")
    assert resolve_stored_path(str(here)) == here  # an existing absolute path is kept
    assert resolve_stored_path("/elsewhere/f.png") == Path("/elsewhere/f.png")
    assert data_relative(data / "eval" / "a.json") == "eval/a.json"
    assert data_relative(tmp_path / "outside.json") is None


def _session_e(parsed_doc: ParsedDocument) -> PipelineConfig:
    """What Session E leaves behind, with paths as Kaggle stores them (absolute, under
    /kaggle/working/data), mapped onto this test's data directory."""
    settings = get_settings()
    manifest = settings.raw_dir / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"documents": [parsed_doc.doc.model_dump()]}), encoding="utf-8")
    cfg = load_config(
        DEFAULT_BASE_CONFIG, inline={"corpus.manifest": manifest.as_posix(), "ingest.dpi": 72}
    )
    crop_rel = f"processed/layout/{cfg.layout_signature()}/crops/fig.png"
    (settings.data_dir / crop_rel).parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (300, 200), (10, 90, 160)).save(settings.data_dir / crop_rel)
    for el in parsed_doc.elements:
        if el.type == ElementType.FIGURE:
            el.image_path = f"{KAGGLE_DATA}/{crop_rel}"
    out = parsed_path(cfg, parsed_doc.doc.doc_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(parsed_doc.model_dump(mode="json")), encoding="utf-8")
    page = page_image_path(parsed_doc.doc.doc_id, 1, 72)
    page.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (612, 792), (255, 255, 255)).save(page)
    figure = next(e for e in parsed_doc.elements if e.type == ElementType.FIGURE)
    candidates = [
        CandidateRecord(
            qid="c0001",
            question="What was revenue in Q1?",
            answer="10",
            answer_type="numeric",
            category="chart_reading",
            gold_doc_id=parsed_doc.doc.doc_id,
            gold_pages=[1],
            gold_elements=[figure.element_id],
        ),
        CandidateRecord(
            qid="c0002",
            question="Who audits the moon?",
            answer="unanswerable",
            answer_type="unanswerable",
            category="text_lookup",
            gold_doc_id=parsed_doc.doc.doc_id,
            crop_path=f"{KAGGLE_DATA}/page_images/dpi72/{parsed_doc.doc.doc_id}/p0001.png",
        ),
    ]
    settings.eval_dir.mkdir(parents=True, exist_ok=True)
    (settings.eval_dir / "candidates.jsonl").write_text(
        "".join(c.model_dump_json() + "\n" for c in candidates), encoding="utf-8"
    )
    return cfg


def test_pack_holds_candidates_crops_parse_and_chart_crops(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = _session_e(parsed_doc)
    figure = next(e for e in parsed_doc.elements if e.type == ElementType.FIGURE)
    assert resolve_crop(figure) is not None  # the Kaggle path resolves to this data dir
    m = build_review_pack(cfg)
    assert m["candidates"] == 2 and m["review_crops"] == 2 and m["candidates_without_crop"] == []
    assert m["parsed_docs"] == 1 and m["chart_crops"] == 1 and m["charts_without_crop"] == []
    paths = {f["path"] for f in m["files"]}
    sig = cfg.parse_signature()
    assert paths == {
        "eval/candidates.jsonl",
        "eval/crops/c0001.png",
        "eval/crops/c0002.png",
        f"processed/parsed/{sig}/{parsed_doc.doc.doc_id}.json",
        f"processed/layout/{cfg.layout_signature()}/crops/fig.png",
    }
    assert m["bytes"] == sum(f["bytes"] for f in m["files"]) > 0
    assert json.loads((pack_dir() / MANIFEST).read_text(encoding="utf-8")) == m


def test_install_copies_skips_identical_and_keeps_different_files(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = _session_e(parsed_doc)
    build_review_pack(cfg)
    laptop = tmp_path / "laptop-data"
    first = install_review_pack(pack_dir(), laptop)
    assert (
        first["copied"] == 5 and first["conflicts"] == [] and first["missing_from_download"] == []
    )
    assert (laptop / "eval" / "crops" / "c0001.png").exists()
    again = install_review_pack(pack_dir(), laptop)
    assert again["copied"] == 0 and again["already_there"] == 5

    mine = laptop / "eval" / "candidates.jsonl"
    mine.write_text("my own edits\n", encoding="utf-8")
    layout_crop = laptop / "processed" / "layout" / cfg.layout_signature() / "crops" / "fig.png"
    layout_crop.write_bytes(b"different")
    kept = install_review_pack(pack_dir(), laptop)
    assert sorted(kept["conflicts"]) == sorted(
        ["eval/candidates.jsonl", f"processed/layout/{cfg.layout_signature()}/crops/fig.png"]
    )
    assert mine.read_text(encoding="utf-8") == "my own edits\n"
    forced = install_review_pack(pack_dir(), laptop, overwrite=True)
    assert forced["replaced"] == ["eval/candidates.jsonl"]  # a layout file is never replaced
    assert (laptop / "eval" / "candidates.jsonl.bak").read_text(
        encoding="utf-8"
    ) == "my own edits\n"
    assert layout_crop.read_bytes() == b"different"


def test_review_pack_command_and_missing_candidates(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = _session_e(parsed_doc)
    result = CliRunner().invoke(
        app,
        [
            "review-pack",
            "--set",
            f"corpus.manifest={cfg.corpus.manifest}",
            "--set",
            "ingest.dpi=72",
        ],
    )
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())  # rich wraps long lines
    assert "2 candidates (2 review crops), 1 enriched filings, 1 chart crops" in out
    (get_settings().eval_dir / "candidates.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="eval-candidates"):
        build_review_pack(cfg)
    assert layout_dir(cfg).name == cfg.layout_signature()

"""The review pack: what ``docrag eval-review`` and ``docrag chart-label`` need on the laptop.

Built where the candidates and the enrichment are made (Kaggle Session E), so the laptop
downloads tens of MB instead of the session's page images and caches:

* ``eval/candidates.jsonl`` and one pre-rendered review crop per candidate
  (``eval/crops/<qid>.png``: the gold page with the gold elements outlined, as eval-review
  would draw it);
* the enriched parse of every filing (``processed/parsed/<parse signature>/<doc>.json``), which
  chart-label samples its charts from;
* the figure crop of every chart that has a VLM data table (chart-label shows it).

Paths inside the pack mirror ``DOCRAG_DATA_DIR``; ``review_pack.json`` lists every file with
its size. ``install_review_pack`` copies them into the laptop's data directory and never
replaces a different file without ``overwrite`` (and never inside a layout directory).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

from docrag.config import PipelineConfig, get_settings
from docrag.eval.chart_labels import CHART_TYPES
from docrag.eval.review_cli import load_candidates, render_review_crop
from docrag.ingest.pipeline import corpus_documents, parsed_path
from docrag.schemas import ElementType, ParsedDocument
from docrag.utils.paths import data_relative, resolve_stored_path

FORMAT = "docrag-review-pack/1"
PACK_DIR = "review_pack"  # under DOCRAG_DATA_DIR
MANIFEST = "review_pack.json"
CANDIDATES = "eval/candidates.jsonl"
CROPS = "eval/crops"


def pack_dir() -> Path:
    return get_settings().data_dir / PACK_DIR


def _copy(src: Path, out: Path, rel: str) -> None:
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_review_pack(
    cfg: PipelineConfig, out: Path | None = None, dpi: int | None = None
) -> dict[str, Any]:
    """Assemble the pack from this machine's candidates, page images and enriched parse."""
    settings = get_settings()
    out = out or pack_dir()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    dpi = dpi or cfg.ingest.dpi

    candidates_file = settings.eval_dir / "candidates.jsonl"
    if not candidates_file.exists():
        raise FileNotFoundError(f"{candidates_file} is missing: run `docrag eval-candidates` first")
    _copy(candidates_file, out, CANDIDATES)
    candidates = load_candidates(candidates_file)
    no_crop = [c.qid for c in candidates if render_review_crop(c, out / CROPS, dpi) is None]

    parsed: list[str] = []
    missing_parse: list[str] = []
    charts = 0
    missing_crops: list[str] = []
    for doc in corpus_documents(cfg):
        src = parsed_path(cfg, doc.doc_id)
        if not src.exists():
            missing_parse.append(doc.doc_id)
            continue
        rel = data_relative(src)
        assert rel is not None, f"{src} is outside DOCRAG_DATA_DIR"
        _copy(src, out, rel)
        parsed.append(doc.doc_id)
        pd = ParsedDocument.model_validate_json(src.read_text(encoding="utf-8"))
        for el in pd.elements:
            if not (
                el.type == ElementType.FIGURE
                and el.figure
                and el.figure.data_table
                and el.figure.chart_type in CHART_TYPES
            ):
                continue
            crop = resolve_stored_path(el.image_path) if el.image_path else None
            crop_rel = data_relative(crop) if crop is not None and crop.exists() else None
            if crop is None or crop_rel is None:
                missing_crops.append(el.element_id)
                continue
            _copy(crop, out, crop_rel)
            charts += 1

    files = sorted(
        (
            {"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size}
            for p in out.rglob("*")
            if p.is_file()
        ),
        key=lambda f: str(f["path"]),
    )
    manifest = {
        "format": FORMAT,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parse_signature": cfg.parse_signature(),
        "candidates": len(candidates),
        "review_crops": len(candidates) - len(no_crop),
        "candidates_without_crop": no_crop,
        "parsed_docs": len(parsed),
        "docs_without_parse": missing_parse,
        "chart_crops": charts,
        "charts_without_crop": missing_crops,
        "files": files,
        "bytes": sum(f["bytes"] for f in files),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def _same(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    return hashlib.sha256(a.read_bytes()).digest() == hashlib.sha256(b.read_bytes()).digest()


def install_review_pack(
    pack: Path, data_dir: Path | None = None, overwrite: bool = False
) -> dict[str, Any]:
    """Copy a downloaded pack into ``data_dir`` (default ``DOCRAG_DATA_DIR``).

    Identical files are skipped. A different existing file is kept and reported as a conflict,
    unless ``overwrite`` (then it is replaced and its old content kept as ``<name>.bak``). Files
    under ``processed/layout/`` are never replaced: a layout parse is immutable per signature.
    """
    data_dir = data_dir or get_settings().data_dir
    manifest = json.loads((pack / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise ValueError(f"{pack / MANIFEST}: not a {FORMAT} manifest")
    copied, same, replaced, conflicts, missing = 0, 0, [], [], []
    for f in manifest["files"]:
        rel = f["path"]
        src = pack / rel
        if not src.exists() or src.stat().st_size != f["bytes"]:
            missing.append(rel)
            continue
        dst = data_dir / rel
        if dst.exists():
            if _same(src, dst):
                same += 1
                continue
            if not overwrite or rel.startswith("processed/layout/"):
                conflicts.append(rel)
                continue
            shutil.copy2(dst, dst.with_name(dst.name + ".bak"))
            replaced.append(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied += 1
    return {
        "copied": copied,
        "already_there": same,
        "replaced": replaced,
        "conflicts": conflicts,
        "missing_from_download": missing,
        "candidates": manifest["candidates"],
        "review_crops": manifest["review_crops"],
        "parsed_docs": manifest["parsed_docs"],
        "chart_crops": manifest["chart_crops"],
        "parse_signature": manifest["parse_signature"],
        "bytes": manifest["bytes"],
    }

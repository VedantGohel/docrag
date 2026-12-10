"""Shared helpers for the GPU offload tests: a tiny 'enriched' corpus and deterministic fake
vectors standing in for the GPU (no model is downloaded, no Kaggle call is made)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.ingest.layout import parse_with_pymupdf
from docrag.ingest.pipeline import _save, corpus_documents, parsed_path
from docrag.ingest.render import page_image_path


def enriched_corpus(manifest: Path, stub: bool = False, vision_docs: int = 0) -> dict[str, Any]:
    """Save the integration corpus as if it were enriched (real or stub) for the base parse and
    parsed for the naive baseline; render tiny page images for the first ``vision_docs``."""
    inline: dict[str, Any] = {"corpus.manifest": manifest.as_posix()}
    cfg = load_config(DEFAULT_BASE_CONFIG, inline=inline)
    naive = load_config(
        DEFAULT_BASE_CONFIG, [Path("configs/ablations/naive_baseline.yaml")], inline
    )
    docs = corpus_documents(cfg)
    for d in docs:
        pd = parse_with_pymupdf(d, cfg)
        _save(parsed_path(cfg, d.doc_id, stub=stub), pd)
        _save(parsed_path(naive, d.doc_id, stub=stub), pd)
    if vision_docs:
        inline["vision.doc_ids"] = [d.doc_id for d in docs[:vision_docs]]
        for d in docs[:vision_docs]:
            for page in range(1, d.n_pages + 1):
                path = page_image_path(d.doc_id, page, cfg.ingest.dpi)
                path.parent.mkdir(parents=True, exist_ok=True)
                shade = int(hashlib.sha1(f"{d.doc_id}{page}".encode()).hexdigest()[:2], 16)
                Image.new("RGB", (64, 80), (shade, 255 - shade, 128)).save(path)
    return inline


def fake_vector(encode_input: str, dim: int) -> np.ndarray:
    """What the 'GPU' returns for a text: deterministic, unit length."""
    seed = int.from_bytes(hashlib.sha256(encode_input.encode()).digest()[:8], "little")
    v = np.random.default_rng(seed).normal(size=dim).astype(np.float32)
    return v / np.linalg.norm(v)


def fake_page(png: bytes, dim: int, n_tokens: int = 6) -> np.ndarray:
    seed = int.from_bytes(hashlib.sha256(png).digest()[:8], "little")
    return np.random.default_rng(seed).normal(size=(n_tokens, dim)).astype(np.float32)

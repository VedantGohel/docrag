"""DocRAG - multimodal RAG over documents with tables and charts."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"


def _bootstrap_env() -> None:
    """Process-wide environment defaults that must be set before any HF/torch import.

    * ``HF_HOME`` defaults to ``<repo>/models/hf`` so model weights live next to the project
      (gitignored, mounted as a volume in Docker).
    * Symlinks are disabled in the Hugging Face cache: on Windows without Developer Mode the
      hub cannot create them and some download paths fail instead of falling back to copies.
    """
    repo_root = Path(__file__).resolve().parents[2]
    models_dir = os.environ.get("DOCRAG_MODELS_DIR", "models")
    hf_home = Path(models_dir)
    hf_home = hf_home if hf_home.is_absolute() else repo_root / hf_home
    os.environ.setdefault("HF_HOME", str(hf_home / "hf"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS", "1")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


_bootstrap_env()

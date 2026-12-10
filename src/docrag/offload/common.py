"""Shared pieces of the GPU offload: run directories, the manifest format, model revisions and
library versions, and the small state file ``docrag next`` reads."""

from __future__ import annotations

import json
import re
import time
from importlib import metadata
from pathlib import Path
from typing import Any

from docrag.config import PipelineConfig, get_settings

FORMAT = "docrag-embed-offload/1"
MANIFEST = "manifest.json"
REPORT = "report.json"  # written by the notebook next to its outputs
STATE = "state.json"  # per run: exported / pushed / fetched / imported timestamps
DTYPE = "float32"

# Libraries whose versions decide the vectors; the notebook installs exactly these.
TEXT_LIBRARIES = (
    "torch",
    "transformers",
    "sentence-transformers",
    "tokenizers",
    "huggingface-hub",
    "safetensors",
    "numpy",
)
VISION_LIBRARIES = ("colpali-engine", "peft", "accelerate", "pillow")


def offload_root(cfg: PipelineConfig) -> Path:
    """Run directories; a relative ``offload.dir`` is under DOCRAG_DATA_DIR."""
    p = Path(cfg.offload.dir)
    return p if p.is_absolute() else get_settings().data_dir / p


def new_run_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def library_versions(names: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            continue
    return out


def base_version(v: str) -> str:
    """'2.13.0+cpu' -> '2.13.0' (the local build tag differs between CPU and GPU wheels)."""
    return v.split("+", 1)[0]


def _model_dir(hf_id: str) -> Path:
    return get_settings().models_dir / "hf" / ("models--" + hf_id.replace("/", "--"))


def model_revision(hf_id: str) -> str | None:
    """Commit hash of the snapshot the local code loads (``refs/main`` of the model cache)."""
    ref = _model_dir(hf_id) / "refs" / "main"
    try:
        rev = ref.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return rev if re.fullmatch(r"[0-9a-f]{40}", rev) else None


def native_max_seq_length(hf_id: str) -> int | None:
    """``max_seq_length`` from the snapshot's sentence_bert_config.json (what SentenceTransformer
    starts from before the embedder caps it at ``embedder.max_length``)."""
    rev = model_revision(hf_id)
    if rev is None:
        return None
    path = _model_dir(hf_id) / "snapshots" / rev / "sentence_bert_config.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("max_seq_length")
    except (OSError, json.JSONDecodeError):
        return None
    return int(value) if value else None


def effective_max_length(max_length: int, native: int | None) -> int | None:
    """The truncation STEmbedder applies: min(embedder.max_length, the model's own maximum)."""
    return None if native is None else min(max_length, native)


def adapter_base_model(hf_id: str) -> str | None:
    """Base model of a PEFT adapter (ColSmol is an adapter on ColSmolVLM)."""
    rev = model_revision(hf_id)
    if rev is None:
        return None
    path = _model_dir(hf_id) / "snapshots" / rev / "adapter_config.json"
    try:
        return str(json.loads(path.read_text(encoding="utf-8"))["base_model_name_or_path"])
    except (OSError, json.JSONDecodeError, KeyError):
        return None


def read_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def update_state(run_dir: Path, **fields: Any) -> dict[str, Any]:
    state = read_json(run_dir / STATE) or {}
    state.update(fields)
    write_json(run_dir / STATE, state)
    return state


def runs(cfg: PipelineConfig) -> list[tuple[Path, dict[str, Any]]]:
    """Offload runs, oldest first, with their state."""
    root = offload_root(cfg)
    if not root.exists():
        return []
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        state = read_json(d / STATE)
        if state is not None:
            out.append((d, state))
    return out

"""Paths stored in records (figure crops, candidate crops) that were written on another machine.

A layout parse or candidate file stores image paths relative to the repo when the data
directory is inside it (the laptop: ``data/processed/...``), else absolute: a Kaggle session
keeps its data in ``/kaggle/working/data``. Records travel between the two, so readers resolve
them here instead of trusting the stored form.
"""

from __future__ import annotations

from pathlib import Path

from docrag.config import REPO_ROOT, get_settings


def resolve_stored_path(stored: str | Path) -> Path:
    """The file a stored path names, on this machine.

    Relative paths are relative to the repo. An absolute path that does not exist here (written
    on another machine) is mapped onto this machine's ``DOCRAG_DATA_DIR`` by the part after its
    first ``/data/`` (``/kaggle/working/data/processed/x.png`` -> ``<data dir>/processed/x.png``).
    """
    text = str(stored).replace("\\", "/")
    path = Path(stored)
    if not (path.is_absolute() or text.startswith("/")):
        return REPO_ROOT / path
    if path.exists():
        return path
    if "/data/" in text:
        return get_settings().data_dir / text.split("/data/", 1)[1]
    return path


def data_relative(path: Path) -> str | None:
    """``path`` relative to ``DOCRAG_DATA_DIR`` (posix), or ``None`` when it is outside it."""
    data_dir = get_settings().data_dir.resolve()
    try:
        return path.resolve().relative_to(data_dir).as_posix()
    except ValueError:
        return None

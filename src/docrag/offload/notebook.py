"""``kaggle/embed.ipynb`` is generated from its twin ``kaggle/embed.py`` (cells separated by
``# %%`` lines; ``# %% [markdown]`` cells are comments without the leading ``# ``), so the
notebook Kaggle runs and the script the tests exercise are the same code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docrag.config import REPO_ROOT

SCRIPT = REPO_ROOT / "kaggle" / "embed.py"
NOTEBOOK = REPO_ROOT / "kaggle" / "embed.ipynb"


def split_cells(source: str) -> list[tuple[str, str]]:
    """``[(cell_type, text)]`` from a ``# %%``-delimited script."""
    cells: list[tuple[str, list[str]]] = []
    for line in source.splitlines():
        if line.startswith("# %%"):
            cells.append(("markdown" if "[markdown]" in line else "code", []))
            continue
        if not cells:
            cells.append(("code", []))
        cells[-1][1].append(line)
    out = []
    for kind, lines in cells:
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
        text = "\n".join(lines).strip("\n")
        if text:
            out.append((kind, text))
    return out


def build_notebook(source: str) -> dict[str, Any]:
    cells = []
    for i, (kind, text) in enumerate(split_cells(source)):
        lines = text.splitlines(keepends=True)
        # stable ids: nbformat 4.5 requires them (missing ids will become an error)
        cell: dict[str, Any] = {
            "cell_type": kind,
            "id": f"cell-{i}",
            "metadata": {},
            "source": lines,
        }
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render_notebook(script: Path = SCRIPT) -> str:
    return json.dumps(build_notebook(script.read_text(encoding="utf-8")), indent=1) + "\n"


def write_notebook(script: Path = SCRIPT, notebook: Path = NOTEBOOK) -> Path:
    notebook.write_text(render_notebook(script), encoding="utf-8", newline="\n")
    return notebook

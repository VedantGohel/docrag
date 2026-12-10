"""The notebook pushed for a session: ``kaggle/session.py`` with its first code cell replaced by
the session's parameters (session, pinned commit, GPU, versions, secret NAMES)."""

from __future__ import annotations

import pprint
from pathlib import Path
from typing import Any

from docrag.config import REPO_ROOT
from docrag.offload.notebook import build_notebook
from docrag.remote.sessions import RemoteConfig

SESSION_SCRIPT = REPO_ROOT / "kaggle" / "session.py"


def session_params(cfg: RemoteConfig, session: str, commit: str) -> dict[str, Any]:
    s = cfg.session(session)
    return {
        "session": session,
        "repo": cfg.repo,
        "commit": commit,
        "gpu": s.gpu,
        "uv_version": cfg.uv_version,
        "python": cfg.python,
        "torch": cfg.torch.model_dump(),
        "secrets": list(cfg.secrets),
        "required_secrets": list(s.required_secrets),
    }


def render_session_notebook(
    cfg: RemoteConfig, session: str, commit: str, script: Path = SESSION_SCRIPT
) -> dict[str, Any]:
    nb = build_notebook(script.read_text(encoding="utf-8"))
    params = pprint.pformat(session_params(cfg, session, commit), sort_dicts=False, width=96)
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "".join(cell["source"]).startswith("PARAMS"):
            cell["source"] = f"PARAMS: dict = {params}\n".splitlines(keepends=True)
            break
    else:
        raise ValueError(f"{script} has no PARAMS cell")
    return nb


def kernel_metadata(
    cfg: RemoteConfig,
    session: str,
    user: str,
    code_file: str,
    extra_datasets: tuple[str, ...] = (),
    skip_datasets: tuple[str, ...] = (),
) -> dict[str, Any]:
    s = cfg.session(session)
    return {
        "id": f"{user}/{s.slug}",
        "title": s.title,
        "code_file": code_file,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": s.gpu,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [
            f"{user}/{cfg.datasets[d].slug}"
            for d in [*s.datasets, *extra_datasets]
            if d not in skip_datasets
        ],
        "competition_sources": [],
        "kernel_sources": [f"{user}/{cfg.sessions[src].slug}" for src in s.sources],
        "model_sources": [],
    }

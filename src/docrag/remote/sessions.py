"""Session definitions (``configs/kaggle.yaml``), validated strictly like the pipeline config."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import Field

from docrag.config import REPO_ROOT, StrictModel

REMOTE_CONFIG = REPO_ROOT / "configs" / "kaggle.yaml"


class TorchConfig(StrictModel):
    version: str
    torchvision: str
    # null = the default PyPI index
    index_urls: list[str | None] = Field(default_factory=lambda: list[str | None]([None]))


class DatasetConfig(StrictModel):
    slug: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{2,49}$")
    title: str


class SessionConfig(StrictModel):
    slug: str = Field(..., pattern=r"^[a-z0-9][a-z0-9-]{2,49}$")
    title: str
    what: str
    gpu: bool
    datasets: list[str]
    sources: list[str] = Field(default_factory=list)  # earlier sessions mounted as inputs
    required_secrets: list[str] = Field(default_factory=list)
    steps: list[list[str]]  # `docrag` arguments, run in order; the first failure stops
    summary_files: list[str] = Field(default_factory=list)  # fetched by default
    expected_hours: float = Field(..., gt=0)
    # Steps stop cleanly (exit 4) once this many hours have passed since the session started,
    # before Kaggle's 12-hour limit ends the session and its output with it
    time_budget_hours: float | None = Field(None, gt=0, le=11.5)
    # Data, indexes and the content cache on the session's scratch disk instead of the output:
    # only results/, the summary and the ledgers are kept (Session B's indexes would not fit
    # in Kaggle's 20 GB output)
    scratch: bool = False
    # The dataset `docrag kaggle push <session> --resume` attaches, so a rerun continues where
    # an earlier run stopped: B's finished runs (resume), E's content cache and enriched
    # filings (e_resume)
    resume_dataset: str | None = None
    # The earlier session whose unfinished steps this one runs (A2 for A): the gate counts
    # that session complete once this one ran every step it left undone
    completes: str | None = None
    # Page embedder -> the earlier session (in ``sources``) whose output holds its page vectors
    # (D63): the runner reads that session's own report (results/tables/embed_pages_<e>.json),
    # refuses anything but float32 without a CPU fallback, and the page-index build then takes
    # every vector from the cache, checked against that report, and computes none itself
    page_sources: dict[str, str] = Field(default_factory=dict)
    # The run IDs a `--resume` rerun must restore, no more and no fewer (D63: run 4 resumes
    # from run 3's 11 runs); any other set stops the session before its first step
    resume_runs: list[str] = Field(default_factory=list)


class RemoteConfig(StrictModel):
    repo: str
    uv_version: str
    python: str
    torch: TorchConfig
    accelerator: str
    fallback_accelerators: list[str] = Field(default_factory=list)
    secrets: list[str]
    datasets: dict[str, DatasetConfig]
    sessions: dict[str, SessionConfig]

    def session(self, name: str) -> SessionConfig:
        if name not in self.sessions:
            raise KeyError(
                f"unknown session {name!r} (configs/kaggle.yaml has {sorted(self.sessions)})"
            )
        return self.sessions[name]


def load_remote_config(path: Path = REMOTE_CONFIG) -> RemoteConfig:
    cfg = RemoteConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    for name, s in cfg.sessions.items():
        for d in s.datasets:
            if d not in cfg.datasets:
                raise ValueError(f"session {name}: unknown dataset {d!r}")
        for src in s.sources:
            if src not in cfg.sessions or src == name:
                raise ValueError(f"session {name}: unknown source session {src!r}")
        if s.completes is not None and (s.completes not in cfg.sessions or s.completes == name):
            raise ValueError(f"session {name}: completes an unknown session {s.completes!r}")
        if s.resume_dataset is not None and s.resume_dataset not in cfg.datasets:
            raise ValueError(f"session {name}: unknown resume dataset {s.resume_dataset!r}")
        for emb, src in s.page_sources.items():
            if src not in s.sources:
                raise ValueError(
                    f"session {name}: page vectors of {emb} from {src!r}, not one of its sources"
                )
        if s.resume_runs and s.resume_dataset is None:
            raise ValueError(f"session {name}: resume_runs without a resume dataset")
        for sec in s.required_secrets:
            if sec not in cfg.secrets:
                raise ValueError(f"session {name}: secret {sec!r} is not in `secrets`")
    return cfg

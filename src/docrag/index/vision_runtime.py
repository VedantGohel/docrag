"""How a page embedder runs on the GPU: the dtype and placement ``docrag vision-bench`` selected.

Session A benchmarks every page embedder's GPU candidates (dtype, one GPU or spread over all)
and records which ones work (``results/tables/vision_bench.json``). Every later GPU use of that
embedder (its page embeddings in Session A/A2, the vision index and its queries in Session B)
runs with the selected candidate, never with a configured guess the benchmark saw fail:
ColQwen2.5 in float32 spread over two T4s failed ("Expected all tensors to be on the same
device"), float16 on one T4 worked (PROGRESS.md D51).

Selection: among the candidates that ran with no NaN/inf page, float32 first (its vectors match
the CPU reference exactly), then the fastest. An embedder the benchmark never ran keeps its
configured values; one it ran with no working candidate is refused (``NoWorkingRuntime``). On
the CPU every model runs in float32 and nothing here applies.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from docrag.config import PipelineConfig, VisionEmbedderModelConfig, get_settings

BENCH_FILE = "vision_bench.json"


class NoWorkingRuntime(RuntimeError):
    """vision-bench ran this embedder and none of its GPU candidates worked."""


def bench_path() -> Path:
    return get_settings().results_dir / "tables" / BENCH_FILE


def read_bench(path: Path | None = None) -> dict[str, Any] | None:
    try:
        data = json.loads((path or bench_path()).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def usable(run: dict[str, Any]) -> bool:
    return run.get("status") == "ok" and not run.get("nonfinite_pages")


def select(runs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per embedder name: the candidate to run with (float32 first, then the fastest)."""
    best: dict[str, tuple[tuple[bool, float], dict[str, Any]]] = {}
    for r in runs:
        if not usable(r):
            continue
        rank = (r.get("cuda_dtype") != "float32", float(r.get("seconds_per_page") or math.inf))
        name = str(r.get("embedder"))
        if name not in best or rank < best[name][0]:
            best[name] = (rank, r)
    return {
        name: {
            "candidate": r.get("candidate"),
            "hf_id": r.get("hf_id"),
            "cuda_dtype": r["cuda_dtype"],
            "device_map": r["device_map"],
            "seconds_per_page": r.get("seconds_per_page"),
        }
        for name, (_, r) in best.items()
    }


def gpu_runtime(
    name: str, vm: VisionEmbedderModelConfig, report: dict[str, Any] | None
) -> VisionEmbedderModelConfig:
    """``vm`` with the dtype and placement the benchmark selected for embedder ``name``."""
    runs = [
        r
        for r in (report or {}).get("runs") or []
        if r.get("embedder") == name and r.get("hf_id") in (None, vm.hf_id)
    ]
    if not runs:
        return vm  # not benchmarked: the configured values
    chosen = select(runs).get(name)
    if chosen is None:
        tried = "; ".join(f"{r.get('candidate')}: {r.get('status')}" for r in runs)
        raise NoWorkingRuntime(
            f"vision-bench found no working GPU configuration for {name} ({tried})"
        )
    return vm.model_copy(
        update={"cuda_dtype": chosen["cuda_dtype"], "device_map": chosen["device_map"]}
    )


def vision_runtime(
    cfg: PipelineConfig, device: str, report: dict[str, Any] | None = None
) -> VisionEmbedderModelConfig:
    """The page embedder of ``cfg`` as it runs on ``device``: on a GPU, what vision-bench
    selected (read from ``results/tables/vision_bench.json`` unless ``report`` is given)."""
    vm = cfg.vision_embedder_model
    if device != "cuda" or vm.backend != "colpali":
        return vm
    return gpu_runtime(cfg.vision.embedder, vm, report if report is not None else read_bench())


def effective_dtype(vm: VisionEmbedderModelConfig, device: str) -> str:
    """The dtype the vectors are computed in (the CPU always runs float32)."""
    return vm.cuda_dtype if device == "cuda" else "float32"

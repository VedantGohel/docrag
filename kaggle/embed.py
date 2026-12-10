# %% [markdown]
# # DocRAG embedding offload (Kaggle GPU)
#
# Computes the embeddings `docrag embed-export` listed, on the GPU, in **fp32**, with the same
# models, revisions, library versions, prefixes, truncation and normalisation as the local
# indexer. Input: the dataset made by `docrag gpu-push` (a `manifest.json` plus parquet shards).
# Output: parquet shards of `(key, vector)` in `/kaggle/working`, fetched by `docrag gpu-fetch`
# and loaded with `docrag embed-import`, which recomputes a sample on the CPU and refuses the
# import unless every sampled cosine is >= 0.9999.
#
# Resumable: a shard whose output exists is skipped, and no new shard starts after the time
# budget in the manifest, so a session ends cleanly before Kaggle's 12-hour limit. Import what
# finished, export again (only the missing texts are exported), push again.
#
# This file and `embed.ipynb` are twins: the notebook is generated from this file
# (`docrag.offload.notebook`); edit this file.

# %%
from __future__ import annotations

import glob
import hashlib
import importlib.metadata as md
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

OUT = Path(os.environ.get("DOCRAG_OUT", "/kaggle/working"))
INPUT_GLOB = os.environ.get("DOCRAG_INPUT_GLOB", "/kaggle/input/**/manifest.json")
FORMAT = "docrag-embed-offload/1"
VISION_ARCH = {
    "idefics3": ("ColIdefics3", "ColIdefics3Processor"),
    "qwen2": ("ColQwen2", "ColQwen2Processor"),
    "qwen2_5": ("ColQwen2_5", "ColQwen2_5_Processor"),
    "paligemma": ("ColPali", "ColPaliProcessor"),
}


def find_manifest() -> Path:
    found = sorted(glob.glob(INPUT_GLOB, recursive=True))
    if not found:
        raise FileNotFoundError(f"no manifest.json under {INPUT_GLOB}")
    return Path(found[0])


def base_version(v: str) -> str:
    return v.split("+", 1)[0]


def pip(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


def gpu_ok() -> bool:
    code = "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"
    return subprocess.run([sys.executable, "-c", code]).returncode == 0


def install(manifest: dict[str, Any]) -> dict[str, str]:
    """Install the library versions pinned in the manifest (from the project's uv.lock)."""
    libs = dict(manifest["libraries"])
    torch_v = base_version(libs.pop("torch"))
    pip(f"torch=={torch_v}")
    if not gpu_ok():  # the default wheel may target a newer CUDA than this machine's driver
        for url in manifest["settings"]["torch_index_urls"]:
            pip("--force-reinstall", "--index-url", url, f"torch=={torch_v}")
            if gpu_ok():
                break
        else:
            raise RuntimeError(f"torch {torch_v} sees no GPU on this machine")
    pip(*[f"{name}=={base_version(v)}" for name, v in libs.items()])
    return {n: md.version(n) for n in [*manifest["libraries"]]}


def pin_hf_revision(repo: str, revision: str) -> None:
    """Download a repo at an exact commit and make it the cache's 'main', so a loader that
    resolves it by name (a PEFT adapter's base model) gets the same weights as the local run."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    snapshot_download(repo, revision=revision)
    ref = Path(HF_HUB_CACHE) / ("models--" + repo.replace("/", "--")) / "refs" / "main"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(revision)


# %%
def read_rows(path: Path, columns: list[str]) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path, columns=columns).to_pylist()


def write_rows(path: Path, columns: dict[str, list[Any]]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.table(columns), tmp, compression="zstd")
    tmp.replace(path)  # a shard exists only once it is complete


def out_name(shard_file: str) -> str:
    """Output shard for an input shard (flat files: `kernels output` downloads /kaggle/working)."""
    return f"out__{shard_file}"


def embed_texts(
    job: dict[str, Any],
    root: Path,
    settings: dict[str, Any],
    t0: float,
    device: str = "cuda",
    model: Any = None,
) -> dict[str, Any]:
    import numpy as np

    if model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            job["hf_id"],
            revision=job["revision"],
            device=device,
            model_kwargs={"torch_dtype": torch.float32},
        )
    native = int(model.max_seq_length or job["max_length"])
    effective = min(job["max_length"], native)
    if job["effective_max_seq_length"] is not None and effective != job["effective_max_seq_length"]:
        raise RuntimeError(
            f"{job['job']}: max_seq_length {effective} != {job['effective_max_seq_length']}"
        )
    model.max_seq_length = effective
    done = {"texts": 0, "tokens": 0, "seconds": 0.0, "shards_done": [], "shards_left": []}
    for shard in job["shards"]:
        target = OUT / out_name(shard["file"])
        if target.exists():
            done["shards_done"].append(shard["file"])
            continue
        if time.time() - t0 > settings["time_budget_s"]:
            done["shards_left"].append(shard["file"])
            continue
        rows = read_rows(root / shard["file"], ["key", "text"])
        texts = [r["text"] for r in rows]
        start = time.time()
        vecs = model.encode(
            texts,
            batch_size=settings["gpu_batch_size"],
            normalize_embeddings=job["normalize"],
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        done["seconds"] += time.time() - start
        done["texts"] += len(texts)
        done["tokens"] += sum(
            len(ids)
            for ids in model.tokenizer(texts, truncation=True, max_length=effective)["input_ids"]
        )
        write_rows(target, {"key": [r["key"] for r in rows], "vec": [v.tobytes() for v in vecs]})
        done["shards_done"].append(shard["file"])
        print(f"{job['job']}: {shard['file']} ({len(texts)} texts)", flush=True)
    done["effective_max_seq_length"] = effective
    return done


def embed_pages(
    v: dict[str, Any],
    root: Path,
    settings: dict[str, Any],
    t0: float,
    device: str = "cuda",
    model: Any = None,
    processor: Any = None,
) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    if model is None:
        import torch
        from colpali_engine import models as cm

        if v.get("base_model"):
            pin_hf_revision(v["base_model"]["hf_id"], v["base_model"]["revision"])
        mcls, pcls = (getattr(cm, n) for n in VISION_ARCH[v["arch"]])
        model = mcls.from_pretrained(
            v["hf_id"], revision=v["revision"], torch_dtype=torch.float32, device_map=device
        ).eval()
        processor = pcls.from_pretrained(v["hf_id"], revision=v["revision"])
    done = {"pages": 0, "seconds": 0.0, "shards_done": [], "shards_left": []}
    bs = settings["gpu_vision_batch_size"]
    for shard in v["shards"]:
        target = OUT / out_name(shard["file"])
        if target.exists():
            done["shards_done"].append(shard["file"])
            continue
        if time.time() - t0 > settings["time_budget_s"]:
            done["shards_left"].append(shard["file"])
            continue
        rows = read_rows(root / shard["file"], ["key", "png"])
        start = time.time()
        keys, shapes, vecs = [], [], []
        for i in range(0, len(rows), bs):
            batch = rows[i : i + bs]
            images = [Image.open(io.BytesIO(r["png"])).convert("RGB") for r in batch]
            embs = embed_image_batch(model, processor, images)
            for r, e in zip(batch, embs, strict=True):
                a = np.ascontiguousarray(e, dtype=np.float32)
                keys.append(r["key"])
                shapes.append(list(a.shape))
                vecs.append(a.tobytes())
        done["seconds"] += time.time() - start
        done["pages"] += len(rows)
        write_rows(target, {"key": keys, "shape": shapes, "vec": vecs})
        done["shards_done"].append(shard["file"])
        print(f"pages: {shard['file']} ({len(rows)} pages)", flush=True)
    return done


def embed_image_batch(model: Any, processor: Any, images: list[Any]) -> list[Any]:
    """Same calls as ColPaliEmbedder.embed_images in the local code."""
    import torch

    batch = processor.process_images(images).to(model.device)
    with torch.no_grad():
        embs = model(**batch)
    return [e.float().cpu().numpy() for e in embs]


# %%
def main(install_libraries: bool = True, device: str = "cuda") -> dict[str, Any]:
    t0 = time.time()
    manifest_path = find_manifest()
    root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("format") != FORMAT:
        raise RuntimeError(f"unknown manifest format {manifest.get('format')!r}")
    versions = install(manifest) if install_libraries else {}
    if device == "cuda":
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False  # fp32 means fp32 (T4 has no TF32 anyway)
        torch.backends.cudnn.allow_tf32 = False
        gpu = torch.cuda.get_device_name(0)
    else:
        gpu = "none"
    OUT.mkdir(parents=True, exist_ok=True)
    settings = manifest["settings"]
    report: dict[str, Any] = {
        "format": FORMAT,
        "run_id": manifest["run_id"],
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "dtype": "float32",
        "device": device,
        "gpu": gpu,
        "libraries": versions,
        "text": {},
        "vision": None,
    }
    for job in manifest["text"]:
        report["text"][job["job"]] = embed_texts(job, root, settings, t0, device)
    if manifest.get("vision"):
        report["vision"] = embed_pages(manifest["vision"], root, settings, t0, device)
    report["seconds_total"] = round(time.time() - t0, 1)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "libraries"}, indent=1))
    return report


if __name__ == "__main__":
    main()

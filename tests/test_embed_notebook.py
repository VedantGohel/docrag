"""The Kaggle notebook (kaggle/embed.py and its generated twin embed.ipynb), run on the CPU with
tiny fake models: no GPU, no downloads, no Kaggle calls."""

from __future__ import annotations

import importlib.util
import io
import json
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from docrag.offload.notebook import NOTEBOOK, SCRIPT, build_notebook, render_notebook, split_cells
from tests.offload_helpers import fake_page, fake_vector


def load_notebook(out: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("docrag_kaggle_embed", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.OUT = out  # type: ignore[attr-defined]
    return mod


class FakeST:
    """Stands in for SentenceTransformer: the vectors the 'GPU' computes."""

    def __init__(self, dim: int, native: int = 512) -> None:
        self.dim, self.max_seq_length = dim, native
        self.calls: list[int] = []

    def tokenizer(self, texts: list[str], truncation: bool, max_length: int) -> dict[str, Any]:
        return {"input_ids": [t.split()[:max_length] for t in texts]}

    def encode(self, texts: list[str], **kw: Any) -> np.ndarray:
        self.calls.append(len(texts))
        assert kw["normalize_embeddings"] is True and kw["convert_to_numpy"] is True
        return np.stack([fake_vector(t, self.dim) for t in texts])


def _shard(path: Path, columns: dict[str, list[Any]]) -> dict[str, Any]:
    pq.write_table(pa.table(columns), path)
    return {"file": path.name, "n": len(next(iter(columns.values())))}


def test_notebook_is_generated_from_the_script() -> None:
    assert NOTEBOOK.read_text(encoding="utf-8") == render_notebook(), (
        "kaggle/embed.ipynb is out of date: run docrag.offload.notebook.write_notebook()"
    )
    cells = split_cells(SCRIPT.read_text(encoding="utf-8"))
    assert cells[0][0] == "markdown" and "fp32" in cells[0][1]
    nb = build_notebook(SCRIPT.read_text(encoding="utf-8"))
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    compile(code, "embed.ipynb", "exec")  # the notebook's code is valid Python


def test_text_shards_are_embedded_resumably_within_the_budget(tmp_path: Path) -> None:
    out = tmp_path / "working"
    out.mkdir()
    nb = load_notebook(out)
    texts = [f"passage: text number {i}" for i in range(7)]
    keys = [f"k{i}" for i in range(7)]
    job = {
        "job": "e5-base",
        "hf_id": "x/e5",
        "revision": "a" * 40,
        "dim": 8,
        "normalize": True,
        "max_length": 1024,
        "effective_max_seq_length": 512,
        "shards": [
            _shard(tmp_path / "text__e5-base__00000.parquet", {"key": keys[:4], "text": texts[:4]}),
            _shard(tmp_path / "text__e5-base__00001.parquet", {"key": keys[4:], "text": texts[4:]}),
        ],
    }
    settings = {"gpu_batch_size": 32, "time_budget_s": 3600}
    model = FakeST(dim=8)
    done = nb.embed_texts(job, tmp_path, settings, time.time(), device="cpu", model=model)
    assert done["texts"] == 7 and done["shards_left"] == [] and model.max_seq_length == 512
    rows = pq.read_table(out / "out__text__e5-base__00000.parquet").to_pylist()
    assert [r["key"] for r in rows] == keys[:4]
    for r, t in zip(rows, texts[:4], strict=True):
        assert np.array_equal(np.frombuffer(r["vec"], dtype=np.float32), fake_vector(t, 8))

    # resumable: finished shards are skipped
    model2 = FakeST(dim=8)
    again = nb.embed_texts(job, tmp_path, settings, time.time(), device="cpu", model=model2)
    assert model2.calls == [] and len(again["shards_done"]) == 2

    # past the time budget no new shard starts
    (out / "out__text__e5-base__00001.parquet").unlink()
    late = nb.embed_texts(
        job, tmp_path, settings, time.time() - 7200, device="cpu", model=FakeST(8)
    )
    assert late["shards_left"] == ["text__e5-base__00001.parquet"]

    # a model whose truncation differs from the local embedder's is refused
    with pytest.raises(RuntimeError, match="max_seq_length"):
        nb.embed_texts(
            job, tmp_path, settings, time.time(), device="cpu", model=FakeST(8, native=256)
        )


def test_page_shards_store_multivectors_with_their_shape(tmp_path: Path) -> None:
    out = tmp_path / "working"
    out.mkdir()
    nb = load_notebook(out)
    pngs = []
    for shade in (10, 200, 90):
        buf = io.BytesIO()
        Image.new("RGB", (32, 40), (shade, shade, shade)).save(buf, format="PNG")
        pngs.append(buf.getvalue())
    v = {
        "shards": [
            _shard(tmp_path / "vision__00000.parquet", {"key": ["p0", "p1", "p2"], "png": pngs})
        ]
    }
    seen: list[tuple[int, int]] = []

    def fake_batch(model: Any, processor: Any, images: list[Image.Image]) -> list[np.ndarray]:
        seen.extend(im.size for im in images)
        out_ = []
        for im in images:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            out_.append(fake_page(buf.getvalue(), 4))
        return out_

    nb.embed_image_batch = fake_batch  # type: ignore[attr-defined]
    settings = {"gpu_vision_batch_size": 2, "time_budget_s": 3600}
    done = nb.embed_pages(
        v, tmp_path, settings, time.time(), device="cpu", model=object(), processor=object()
    )
    assert done["pages"] == 3 and seen == [(32, 40)] * 3
    rows = pq.read_table(out / "out__vision__00000.parquet").to_pylist()
    assert [r["key"] for r in rows] == ["p0", "p1", "p2"]
    assert all(r["shape"] == [6, 4] for r in rows)
    assert np.frombuffer(rows[0]["vec"], dtype=np.float32).size == 24


def test_main_refuses_an_unknown_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "manifest.json").write_text(json.dumps({"format": "other/9"}))
    monkeypatch.setenv("DOCRAG_INPUT_GLOB", str(tmp_path / "in" / "manifest.json"))
    nb = load_notebook(tmp_path)
    nb.INPUT_GLOB = str(tmp_path / "in" / "manifest.json")  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="unknown manifest format"):
        nb.main(install_libraries=False, device="cpu")

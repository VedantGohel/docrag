"""Index workload of the full sweep: CPU time and disk for every text index and the vision index.

``docrag index-plan`` answers "how long will the local (CPU) indexing take, and where should it
go": it enumerates the distinct text indexes the sweep's runs need (one per index signature), chunks
every filing in memory under each, and counts the embedding work that is really left after the
content cache: embeddings are keyed by (model, text), so a chunk that several indexes share is
embedded once. Semantic chunking also embeds every sentence. With ``--measure`` it times each
embedder on this CPU on a sample of real chunks; the measurement is stored and reused.

Writes ``results/tables/index_plan.json`` and ``index_plan.md``. Builds no index: the only things
written besides the two reports are throwaway probes in a temporary directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
import shutil
import statistics
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from docrag.config import (
    EmbedderSelection,
    PipelineConfig,
    get_settings,
    list_ablation_files,
    load_config,
)
from docrag.index.chunking import Tokenizer, chunk_document, embeddable
from docrag.index.embedders import HashEmbedder
from docrag.ingest.layout import parse_with_pymupdf
from docrag.ingest.pipeline import corpus_documents, load_parsed
from docrag.schemas import ParsedDocument
from docrag.utils.logging import get_logger

log = get_logger(__name__)

SAMPLE_SEED = 7


@dataclass
class EmbedderWork:
    name: str
    hf_id: str
    dim: int
    distinct_chunks: int = 0
    chunk_tokens: int = 0
    distinct_sentences: int = 0
    sentence_tokens: int = 0
    exact_tokenizer: bool = True  # False: token counts are a cl100k_base proxy


@dataclass
class IndexWork:
    arms: list[str]
    signature: str
    embedder: str
    dim: int
    points: int = 0
    jsonl_bytes: int = 0
    bm25_bytes: int = 0


@dataclass
class IndexPlan:
    indexes: list[IndexWork]
    embedders: dict[str, EmbedderWork]
    vision: dict[str, Any] = field(default_factory=dict)
    speed: dict[str, Any] = field(default_factory=dict)
    disk: dict[str, Any] = field(default_factory=dict)
    parse_signature: str = ""


# ---------------------------------------------------------------------------------------
# Which indexes the sweep needs
# ---------------------------------------------------------------------------------------


def sweep_configs(
    base: Path, inline: dict[str, Any] | None = None
) -> list[tuple[str, PipelineConfig]]:
    """The runs of the full sweep (26: base plus every arm file, the vision arm included since
    D59), as ``docrag ablate`` runs them."""
    base_cfg = load_config(base, inline={"run.arm_kind": "base", **(inline or {})})
    return [("base", base_cfg)] + [
        (f.stem, load_config(base, [f], inline)) for f in list_ablation_files()
    ]


def text_indexes(
    base: Path, inline: dict[str, Any] | None = None
) -> dict[str, tuple[list[str], PipelineConfig]]:
    """Distinct text indexes (pipelines A and C), keyed by index signature, with their arms."""
    out: dict[str, tuple[list[str], PipelineConfig]] = {}
    for name, cfg in sweep_configs(base, inline):
        if cfg.pipeline in ("A", "C"):
            sig = cfg.index_signature()
            out.setdefault(sig, ([], cfg))[0].append(name)
    return out


# ---------------------------------------------------------------------------------------
# Workload (in memory)
# ---------------------------------------------------------------------------------------


def _tokenizer_for(hf_id: str) -> Any | None:
    """The embedder's own tokenizer if it is already in the local model cache, else None."""
    try:
        from transformers import AutoTokenizer

        cache = str(get_settings().models_dir / "hf")
        return AutoTokenizer.from_pretrained(hf_id, cache_dir=cache, local_files_only=True)
    except Exception:
        return None


def count_workload(base: Path, inline: dict[str, Any] | None = None) -> IndexPlan:
    indexes = text_indexes(base, inline)
    base_cfg = load_config(base, inline=inline)
    tok = Tokenizer(base_cfg.chunking.tokenizer)
    work = {
        name: EmbedderWork(name, m.hf_id, m.dim) for name, m in base_cfg.models.embedders.items()
    }
    tokenizers = {name: _tokenizer_for(m.hf_id) for name, m in base_cfg.models.embedders.items()}
    for name, t in tokenizers.items():
        work[name].exact_tokenizer = t is not None
    seen_chunks: dict[str, set[str]] = defaultdict(set)
    seen_sentences: dict[str, set[str]] = defaultdict(set)
    idx_work = {
        sig: IndexWork(arms, sig, cfg.embedder.name, cfg.embedder_model.dim)
        for sig, (arms, cfg) in indexes.items()
    }
    bm25_sample: list[str] = []

    def ntok(embedder: str, text: str, max_length: int) -> int:
        t = tokenizers[embedder]
        if t is None:
            return min(max_length, tok.count(text))
        limit = min(max_length, int(getattr(t, "model_max_length", max_length) or max_length))
        return len(t(text, truncation=True, max_length=limit)["input_ids"])

    docs = corpus_documents(base_cfg)
    for i, d in enumerate(docs, start=1):
        stub: ParsedDocument | None = None
        for sig, (arms, cfg) in indexes.items():
            if cfg.ingest.parser == "pymupdf_text":
                pd = parse_with_pymupdf(d, cfg)
            else:
                stub = stub or load_parsed(cfg, d.doc_id, stub=True)
                pd = stub
            sentences: list[str] = []

            def record(texts: Any, sink: list[str] = sentences) -> np.ndarray:
                sink.extend(texts)
                return HashEmbedder(dim=8).embed_docs(texts)

            chunks = chunk_document(pd, cfg.chunking, cfg.ingest, tok, embed_fn=record)
            emb = embeddable(chunks)
            iw = idx_work[sig]
            iw.points += len(emb)
            iw.jsonl_bytes += sum(len(c.model_dump_json()) + 1 for c in chunks)
            iw.jsonl_bytes += sum(len(e.model_dump_json()) + 1 for e in pd.elements)
            if "base" in arms:
                bm25_sample.extend(c.text for c in emb)
            name, mcfg = cfg.embedder.name, cfg.embedder_model
            w = work[name]
            for c in emb:
                text = mcfg.doc_prefix + c.text
                key = hashlib.sha1(text.encode()).hexdigest()
                if key not in seen_chunks[name]:
                    seen_chunks[name].add(key)
                    w.distinct_chunks += 1
                    w.chunk_tokens += ntok(name, text, cfg.embedder.max_length)
            for s in sentences:
                text = mcfg.doc_prefix + s
                key = hashlib.sha1(text.encode()).hexdigest()
                if key not in seen_sentences[name]:
                    seen_sentences[name].add(key)
                    w.distinct_sentences += 1
                    w.sentence_tokens += ntok(name, text, cfg.embedder.max_length)
        if i % 10 == 0 or i == len(docs):
            log.info("index plan: %d/%d filings chunked", i, len(docs))
    from rank_bm25 import BM25Okapi

    from docrag.index.store import bm25_tokenize

    per_point = len(pickle.dumps(BM25Okapi([bm25_tokenize(t) for t in bm25_sample]))) / max(
        1, len(bm25_sample)
    )
    for iw in idx_work.values():
        iw.bm25_bytes = round(iw.points * per_point)
    vision_cfg = next(c for _, c in sweep_configs(base, inline) if c.pipeline in ("B", "C"))
    total_pages = sum(d.n_pages for d in docs)
    share = base_cfg.planning.vision_subset_share
    return IndexPlan(
        indexes=sorted(idx_work.values(), key=lambda w: (w.embedder, w.arms)),
        embedders=work,
        vision={
            "signature": vision_cfg.vision_index_signature(),
            "doc_ids": vision_cfg.vision.doc_ids,
            "corpus_pages": total_pages,
            "planned_pages": round(total_pages * share)
            if not vision_cfg.vision.doc_ids
            else sum(d.n_pages for d in docs if d.doc_id in set(vision_cfg.vision.doc_ids)),
            "subset_basis": "vision.doc_ids"
            if vision_cfg.vision.doc_ids
            else f"planning.vision_subset_share ({share:.0%} of the corpus pages)",
        },
        parse_signature=base_cfg.parse_signature(),
    )


# ---------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------


def _sample(
    base: Path, n: int, inline: dict[str, Any] | None = None
) -> tuple[list[str], list[str]]:
    cfg = load_config(base, inline=inline)
    sem = load_config(base, inline={**(inline or {}), "chunking.strategy": "semantic"})
    tok = Tokenizer(cfg.chunking.tokenizer)
    rng = random.Random(SAMPLE_SEED)
    docs = corpus_documents(cfg)
    chunks: list[str] = []
    sentences: list[str] = []
    for d in rng.sample(docs, min(12, len(docs))):
        pd = load_parsed(cfg, d.doc_id, stub=True)
        chunks += [c.text for c in embeddable(chunk_document(pd, cfg.chunking, cfg.ingest, tok))]
        rec: list[str] = []

        def record(texts: Any, sink: list[str] = rec) -> np.ndarray:
            sink.extend(texts)
            return HashEmbedder(dim=8).embed_docs(texts)

        chunk_document(pd, sem.chunking, sem.ingest, tok, embed_fn=record)
        sentences += rec
    return rng.sample(chunks, min(n, len(chunks))), rng.sample(sentences, min(n, len(sentences)))


def _cpu_busy(seconds: float = 3.0) -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return float(psutil.cpu_percent(interval=seconds))


def measure_embedders(
    base: Path,
    n: int = 300,
    inline: dict[str, Any] | None = None,
    on_result: Any = None,
) -> dict[str, Any]:
    """Time every configured embedder on ``n`` real chunks (and the base embedder on ``n``
    sentences) on this machine. Uses a throwaway content cache; loads (downloads once) models."""
    from docrag.index.embedders import STEmbedder
    from docrag.utils.cache import ContentCache

    cfg = load_config(base, inline=inline)
    chunks, sentences = _sample(base, n, inline)
    out: dict[str, Any] = {
        "measured_at": time.strftime("%Y-%m-%d %H:%M"),
        "cpu_threads": os.cpu_count(),
        "sample": len(chunks),
        # other programs' CPU use just before timing; a busy machine understates the speed
        "background_cpu_percent": _cpu_busy(),
    }
    log.info("embedder timing: %s", out)
    # ignore_cleanup_errors: on Windows a just-closed SQLite file can still be locked briefly
    with tempfile.TemporaryDirectory(prefix="docrag-measure-", ignore_cleanup_errors=True) as tmp:
        for name, mcfg in cfg.models.embedders.items():
            sel = EmbedderSelection(
                name=name, batch_size=cfg.embedder.batch_size, max_length=cfg.embedder.max_length
            )
            cache = ContentCache(Path(tmp) / name)
            emb = STEmbedder(mcfg, sel, device="cpu", cache=cache)
            t0 = time.perf_counter()
            model = emb._load()
            res: dict[str, Any] = {
                "hf_id": mcfg.hf_id,
                "load_s": round(time.perf_counter() - t0, 1),
                "max_seq_length": int(model.max_seq_length),
            }
            kinds = [("chunks", chunks)] + (
                [("sentences", sentences)] if name == cfg.embedder.name else []
            )
            for kind, texts in kinds:
                emb.embed_docs(texts[:8])  # warm-up; these are then cached and excluded
                body = texts[8:]
                ids = [
                    model.tokenizer(
                        mcfg.doc_prefix + t, truncation=True, max_length=int(model.max_seq_length)
                    )["input_ids"]
                    for t in body
                ]
                t0 = time.perf_counter()
                emb.embed_docs(body)
                dt = time.perf_counter() - t0
                ntok = [len(x) for x in ids]
                res[kind] = {
                    "texts": len(body),
                    "seconds": round(dt, 1),
                    "tokens": sum(ntok),
                    "mean_tokens": round(statistics.mean(ntok), 1),
                    "tokens_per_s": round(sum(ntok) / dt, 1),
                    "texts_per_s": round(len(body) / dt, 2),
                }
                log.info("measured %s on %s: %s", name, kind, res[kind])
            out[name] = res
            log.info("measured %s: %s", name, res)
            if on_result is not None:
                on_result(out)  # saved per embedder, so a later failure loses nothing
            cache.close()
            del emb, model
    return out


def probe_disk(n_points: int = 40) -> dict[str, Any]:
    """Bytes per stored point (embedded Qdrant) per vector size, bytes per vision page, and the
    write time per point where the indexes are configured to live vs. the system temp folder."""
    from qdrant_client import QdrantClient, models

    rng = np.random.default_rng(0)
    out: dict[str, Any] = {}

    def text_probe(root: Path, dim: int) -> tuple[float, float]:
        path = root / f"probe_{dim}_{time.time_ns()}"
        client = QdrantClient(path=str(path))
        try:
            client.create_collection(
                "t", vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE)
            )
            pts = [
                models.PointStruct(
                    id=i,
                    vector=rng.normal(size=dim).tolist(),
                    payload={
                        "chunk_id": f"AAPL_2023:layout:{i:05d}",
                        "doc_id": "AAPL_2023",
                        "kind": "text",
                        "pages": [12, 13],
                        "element_ids": [f"AAPL_2023:p12:text{j}" for j in range(4)],
                    },
                )
                for i in range(n_points)
            ]
            t0 = time.perf_counter()
            client.upsert("t", points=pts, wait=True)
            ms = (time.perf_counter() - t0) * 1000 / n_points
        finally:
            client.close()
        size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / n_points
        shutil.rmtree(path, ignore_errors=True)
        return size, ms

    with tempfile.TemporaryDirectory(prefix="docrag-probe-", ignore_cleanup_errors=True) as tmp:
        for dim in sorted({m.dim for m in load_config().models.embedders.values()}):
            size, ms = text_probe(Path(tmp), dim)
            out[f"bytes_per_point_dim{dim}"] = round(size)
            out.setdefault("write_ms_per_point_temp", round(ms, 1))
        vpath = Path(tmp) / "vision"
        client = QdrantClient(path=str(vpath))
        try:
            client.create_collection(
                "v",
                vectors_config=models.VectorParams(
                    size=128,
                    distance=models.Distance.COSINE,
                    multivector_config=models.MultiVectorConfig(
                        comparator=models.MultiVectorComparator.MAX_SIM
                    ),
                ),
            )
            for i in range(3):
                client.upsert(
                    "v",
                    points=[
                        models.PointStruct(
                            id=i,
                            vector=rng.normal(size=(1139, 128)).astype(np.float32).tolist(),
                            payload={"chunk_id": f"X:page:{i}", "doc_id": "X", "page": i},
                        )
                    ],
                    wait=True,
                )
        finally:
            client.close()
        out["bytes_per_vision_page"] = round(
            sum(p.stat().st_size for p in vpath.rglob("*") if p.is_file()) / 3
        )
        out["cache_write_ms_per_entry_temp"] = round(_cache_probe(Path(tmp)), 2)
    root = get_settings().index_root
    root.mkdir(parents=True, exist_ok=True)
    _, ms = text_probe(root, 1024)
    out["index_root"] = str(root)
    out["write_ms_per_point_index_root"] = round(ms, 1)
    cache_dir = get_settings().cache_dir
    out["cache_dir"] = str(cache_dir)
    out["cache_write_ms_per_entry_cache_dir"] = round(_cache_probe(cache_dir), 2)
    return out


def _cache_probe(root: Path, n: int = 200) -> float:
    """Milliseconds per embedding written to a content cache (diskcache) under ``root``; the
    real cache is never touched (a throwaway directory next to it is removed afterwards)."""
    from docrag.utils.cache import ContentCache

    path = root / f"_probe_{time.time_ns()}"
    cache = ContentCache(path)
    vec = np.zeros(1024, dtype=np.float32).tobytes()
    try:
        t0 = time.perf_counter()
        for i in range(n):
            cache.set("emb:probe", str(i), vec)
        return (time.perf_counter() - t0) * 1000 / n
    finally:
        cache.close()
        shutil.rmtree(path, ignore_errors=True)


# ---------------------------------------------------------------------------------------
# Projection and report
# ---------------------------------------------------------------------------------------


def projection(plan: IndexPlan, colsmol_s_per_page: float) -> dict[str, Any]:
    """CPU hours per embedder and in total, and disk use, from the workload and measurements."""
    rows: dict[str, Any] = {}
    total_s = 0.0
    for name, w in plan.embedders.items():
        sp = plan.speed.get(name, {})
        chunk_rate = (sp.get("chunks") or {}).get("tokens_per_s")
        sent_rate = (sp.get("sentences") or {}).get("tokens_per_s") or chunk_rate
        if not chunk_rate:
            rows[name] = {"seconds": None}
            continue
        seconds = w.chunk_tokens / chunk_rate + (w.sentence_tokens / sent_rate if sent_rate else 0)
        rows[name] = {"seconds": round(seconds)}
        total_s += seconds
    points = sum(iw.points for iw in plan.indexes)
    write_root = plan.disk.get("write_ms_per_point_index_root")
    write_ssd = plan.disk.get("write_ms_per_point_temp")
    disk_bytes = sum(
        iw.points * plan.disk.get(f"bytes_per_point_dim{iw.dim}", 0)
        + iw.jsonl_bytes
        + iw.bm25_bytes
        for iw in plan.indexes
    )
    vision_pages = int(plan.vision.get("planned_pages", 0))
    entries = sum(w.distinct_chunks + w.distinct_sentences for w in plan.embedders.values())
    cache_ms = plan.disk.get("cache_write_ms_per_entry_cache_dir")
    return {
        "embedders": rows,
        "embedding_seconds": round(total_s) if total_s else None,
        "points": points,
        "qdrant_write_seconds_index_root": round(points * write_root / 1000)
        if write_root
        else None,
        "qdrant_write_seconds_temp": round(points * write_ssd / 1000) if write_ssd else None,
        "text_disk_bytes": round(disk_bytes),
        "vision_pages": vision_pages,
        "vision_seconds": round(vision_pages * colsmol_s_per_page),
        "vision_disk_bytes": round(vision_pages * plan.disk.get("bytes_per_vision_page", 0)),
        "cache_write_seconds": round(entries * cache_ms / 1000) if cache_ms else None,
    }


def plan_to_dict(plan: IndexPlan, colsmol_s_per_page: float) -> dict[str, Any]:
    return {
        "parse_signature": plan.parse_signature,
        "indexes": [iw.__dict__ for iw in plan.indexes],
        "embedders": {k: v.__dict__ for k, v in plan.embedders.items()},
        "vision": plan.vision,
        "speed": plan.speed,
        "disk": plan.disk,
        "projection": projection(plan, colsmol_s_per_page),
    }


def _h(seconds: float | None) -> str:
    if seconds is None:
        return "not measured"
    return f"{seconds / 3600:.1f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min"


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB" if n >= 1e8 else f"{n / 1e6:.0f} MB"


def render_markdown(d: dict[str, Any]) -> str:
    p = d["projection"]
    lines = [
        "# Index plan (CPU and disk, no API)",
        "",
        "Generated by `docrag index-plan` from the parsed corpus (parse signature "
        f"`{d['parse_signature']}`) and every arm file. Embeddings are content-cached by (model, "
        "text), so a chunk shared by several indexes is embedded once; the counts below are the "
        "distinct texts. Semantic chunking also embeds every sentence.",
        "",
        f"**Total embedding CPU time: {_h(p['embedding_seconds'])}** for "
        f"{len(d['indexes'])} text indexes ({p['points']:,} points), plus Qdrant writes "
        f"({_h(p['qdrant_write_seconds_index_root'])} at the configured index location, "
        f"{_h(p['qdrant_write_seconds_temp'])} on the system SSD) and the vision index "
        f"({_h(p['vision_seconds'])} for {p['vision_pages']:,} pages). Disk: "
        f"{_gb(p['text_disk_bytes'])} for the text indexes, {_gb(p['vision_disk_bytes'])} for the "
        "vision index.",
        "",
        "## Embedders",
        "",
        "| embedder | distinct chunks | chunk tokens | distinct sentences | sentence tokens | "
        "measured speed (tokens/s) | CPU time |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, w in d["embedders"].items():
        sp = d["speed"].get(name, {})
        rate = (sp.get("chunks") or {}).get("tokens_per_s")
        srate = (sp.get("sentences") or {}).get("tokens_per_s")
        speed = (
            f"{rate:,.0f} (chunks)" + (f", {srate:,.0f} (sentences)" if srate else "")
            if rate
            else "not measured"
        )
        proxy = "" if w["exact_tokenizer"] else " (cl100k proxy)"
        lines.append(
            f"| {name} | {w['distinct_chunks']:,} | {w['chunk_tokens']:,}{proxy} | "
            f"{w['distinct_sentences']:,} | {w['sentence_tokens']:,} | {speed} | "
            f"{_h(p['embedders'][name]['seconds'])} |"
        )
    lines += [
        "",
        "## Text indexes",
        "",
        "| index signature | arms | embedder | points | files + BM25 |",
        "|---|---|---|---|---|",
    ]
    for iw in d["indexes"]:
        lines.append(
            f"| `{iw['signature']}` | {', '.join(iw['arms'])} | {iw['embedder']} | "
            f"{iw['points']:,} | {_gb(iw['jsonl_bytes'] + iw['bm25_bytes'])} |"
        )
    disk = d["disk"]
    lines += [
        "",
        "## Measurements",
        "",
        f"* Embedders timed on {d['speed'].get('sample', '?')} random chunks of the corpus on "
        f"{d['speed'].get('cpu_threads', '?')} CPU threads ({d['speed'].get('measured_at', 'never')}; "
        + (
            f"other programs used {bg}% of the CPU just before"
            if (bg := d["speed"].get("background_cpu_percent")) is not None
            else "background CPU load not recorded"
        )
        + "; on an idle machine expect it somewhat faster). Texts in the sweep are longer on "
        "average than the sample (parent, fixed and HTML-table chunks), and attention cost grows "
        "with length, so the projection is more likely low than high."
        + (f" Source: {d['speed']['source']}" if d["speed"].get("source") else ""),
        f"* Embedded Qdrant: {disk.get('write_ms_per_point_index_root', '?')} ms per point at "
        f"`{disk.get('index_root', '?')}`, {disk.get('write_ms_per_point_temp', '?')} ms per point "
        "in the system temp folder; "
        + ", ".join(
            f"{v:,} bytes per {k.removeprefix('bytes_per_point_')} point"
            for k, v in disk.items()
            if k.startswith("bytes_per_point_")
        )
        + f"; {disk.get('bytes_per_vision_page', 0):,} bytes per vision page.",
        f"* Embedding cache (diskcache): {disk.get('cache_write_ms_per_entry_cache_dir', '?')} ms "
        f"per stored embedding at `{disk.get('cache_dir', '?')}`, "
        f"{disk.get('cache_write_ms_per_entry_temp', '?')} ms in the system temp folder; "
        f"{_h(p.get('cache_write_seconds'))} for all distinct texts.",
        f"* Vision index: {d['vision']['planned_pages']:,} pages ({d['vision']['subset_basis']}) at "
        "the configured `planning.colsmol_seconds_per_page`.",
        "",
    ]
    return "\n".join(lines)


def write_index_plan(d: dict[str, Any], out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or (get_settings().results_dir / "tables")
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath, mpath = out_dir / "index_plan.json", out_dir / "index_plan.md"
    jpath.write_text(json.dumps(d, indent=1), encoding="utf-8")
    mpath.write_text(render_markdown(d), encoding="utf-8", newline="\n")
    return [jpath, mpath]


def save_speed(speed: dict[str, Any], path: Path | None = None) -> Path:
    """Store embedder timings in ``index_plan.json`` right away (kept by later runs without
    ``--measure``), before the rest of the plan is computed."""
    path = path or (get_settings().results_dir / "tables" / "index_plan.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    d = load_index_plan(path) or {}
    d["speed"] = speed
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return path


def load_index_plan(path: Path | None = None) -> dict[str, Any] | None:
    path = path or (get_settings().results_dir / "tables" / "index_plan.json")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

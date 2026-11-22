"""Key-free smoke test of pipeline A on real filings (no real models, no API keys).

Usage:
    uv run python scripts/smoke_pipeline_a.py [--docs AAPL_2023 ABBV_2023 COST_2023] [--keep]

Needs the stub-enriched parse of the current config (``docrag ingest --stub``). For each of the
four chunking strategies it

1. chunks the selected filings and audits the chunks (sizes, tables, empty chunks, provenance,
   headings),
2. builds a text index with the offline hash embedder in an isolated scratch directory
   (``data/processed/_smoke`` or ``--scratch``, via ``DOCRAG_INDEX_DIR``) that no real command
   ever reads,
3. runs a handful of questions through pipeline A with the stub LLM and checks that every
   citation resolves to a real element id on a real page of the right filing.

The scratch directory is deleted at the end (``--keep`` leaves it for inspection). A report is
written to ``results/tables/smoke_pipeline_a.md``.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

from docrag.config import DEFAULT_BASE_CONFIG, PipelineConfig, get_settings, load_config

STRATEGIES = ["fixed", "layout", "parent", "semantic"]
DEFAULT_DOCS = ["AAPL_2023", "ABBV_2023", "COST_2023"]
SCRATCH_NAME = "_smoke"
MARKER = "SMOKE_SCRATCH.txt"
QUESTIONS = [
    "What were Apple's total net sales in fiscal 2023?",
    "Who is Apple's independent registered public accounting firm?",
    "How many warehouses did Costco operate at the end of fiscal 2023?",
    "What was Costco's membership fee revenue in 2023?",
    "What were AbbVie's net revenues from Humira in 2023?",
    "What does AbbVie say about biosimilar competition for Humira?",
]
ID_PAGE = re.compile(r"^(?P<doc>[A-Z0-9]+_[0-9]{4}):p(?P<page>[0-9]+):")

REPORT_FIELDS = [
    ("chunks", "chunks"),
    ("embeddable", "embeddable"),
    ("tokens_p50", "tokens p50"),
    ("tokens_p95", "tokens p95"),
    ("tokens_max", "tokens max"),
    ("text_tokens_max", "text chunk max"),
    ("text_chunks_over_limit", "text > chunk_tokens"),
    ("tables", "tables"),
    ("tables_split", "tables split"),
    ("table_chunks_over_chunk_tokens", "tables > chunk_tokens"),
    ("table_chunks_over_embedder_max_length", "tables > embedder max"),
    ("table_gen_text_over_context_budget", "table gen text > context"),
    ("empty_chunks", "empty"),
    ("near_empty_chunks", "near-empty"),
    ("chunks_without_element_ids", "no element ids"),
    ("chunks_without_pages", "no pages"),
    ("headings", "headings"),
    ("heading_only_chunks", "heading-only chunks"),
    ("headings_separated_from_body", "headings apart from body"),
    ("text_elements_not_in_any_chunk", "text elements lost"),
]


def scratch_dir() -> Path:
    return get_settings().processed_dir / SCRATCH_NAME


def remove_scratch(path: Path) -> None:
    """Delete the scratch directory, and only it: it must be ours (name + marker file)."""
    if not path.exists():
        return
    if path.name != SCRATCH_NAME or not (path / MARKER).exists():
        raise RuntimeError(f"refusing to delete {path}: not a smoke scratch directory")
    shutil.rmtree(path)


def check_citations(
    index: Any, answer: Any, used: list[Any], doc_pages: dict[str, int]
) -> list[str]:
    """Problems with an answer's citations (empty list = all resolve)."""
    shown = {eid for it in used for eid in it.element_ids}
    problems = []
    if not answer.citations:
        problems.append("no citations")
    for cid in answer.citations:
        m = ID_PAGE.match(cid)
        el = index.elements.get(cid)
        if el is None:
            problems.append(f"{cid}: not an element of the index")
        elif m is None:
            problems.append(f"{cid}: malformed id")
        elif el.doc_id != m["doc"] or el.page != int(m["page"]):
            problems.append(
                f"{cid}: id says {m['doc']} p{m['page']}, element is {el.doc_id} p{el.page}"
            )
        elif not 1 <= el.page <= doc_pages.get(el.doc_id, 0):
            problems.append(f"{cid}: page {el.page} is outside the filing")
        if cid not in shown:
            problems.append(f"{cid}: cited but not in the shown context")
    return problems


def run_strategy(strategy: str, base: Path, doc_ids: list[str]) -> dict[str, Any]:
    from docrag.generate.answerer import Answerer
    from docrag.index.chunk_audit import audit_chunks
    from docrag.index.chunking import Tokenizer, chunk_document
    from docrag.index.embedders import get_embedder
    from docrag.index.store import build_index, load_index
    from docrag.ingest.pipeline import load_parsed
    from docrag.retrieve.router import build_retriever

    cfg: PipelineConfig = load_config(base, inline={"chunking.strategy": strategy})
    parsed = [load_parsed(cfg, d, stub=True) for d in doc_ids]
    tok = Tokenizer(cfg.chunking.tokenizer)
    embedder = get_embedder(cfg, stub=True)
    audits = [
        audit_chunks(
            pd,
            chunk_document(pd, cfg.chunking, cfg.ingest, tok, embed_fn=embedder.embed_docs),
            cfg,
            tok,
        )
        for pd in parsed
    ]
    meta = build_index(cfg, parsed, stub=True, force=True)
    index = load_index(cfg, stub=True)
    retriever = build_retriever(cfg, stub=True)
    answerer = Answerer(cfg, retriever, stub=True)
    doc_pages = {pd.doc.doc_id: len(pd.pages) for pd in parsed}
    answers = []
    for q in QUESTIONS:
        ro = retriever.retrieve(q)
        answer, used = answerer.answer(q, ro.items)
        answers.append(
            {
                "question": q,
                "retrieved": len(ro.items),
                "used": len(used),
                "citations": list(answer.citations),
                "pages": sorted({p for it in used for p in it.pages}),
                "problems": check_citations(index, answer, used, doc_pages),
            }
        )
    return {
        "strategy": strategy,
        "audits": audits,
        "index": {k: meta[k] for k in ("n_chunks", "n_embedded", "embedder", "stub")},
        "index_location": str(Path(meta["index_signature"])),
        "answers": answers,
    }


def render(results: list[dict[str, Any]], doc_ids: list[str], cfg: PipelineConfig) -> str:
    lines = [
        "# Smoke test: pipeline A on real filings (stub models)",
        "",
        "Generated by `scripts/smoke_pipeline_a.py`. Filings: "
        + ", ".join(doc_ids)
        + ". Offline hash embedder, token-overlap reranker and stub LLM: this checks structure "
        "and plumbing, not retrieval or answer quality. `semantic` boundaries come from the "
        "hash embedder here and will differ with BGE-M3.",
        "",
        f"Config: chunk_tokens {cfg.chunking.chunk_tokens}, overlap {cfg.chunking.overlap_tokens}, "
        f"parent_tokens {cfg.chunking.parent_tokens}, embedder max_length "
        f"{cfg.embedder.max_length}, generation context budget "
        f"{cfg.generation.max_context_tokens} tokens ({cfg.chunking.tokenizer}).",
        "",
    ]
    for res in results:
        lines += [f"## {res['strategy']}", ""]
        header = ["measure", *[a["doc_id"] for a in res["audits"]]]
        lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        for key, label in REPORT_FIELDS:
            lines.append("| " + " | ".join([label, *[f"{a[key]:,}" for a in res["audits"]]]) + " |")
        kinds = sorted({k for a in res["audits"] for k in a["by_kind"]})
        for k in kinds:
            lines.append(
                "| "
                + " | ".join(
                    [f"kind: {k}", *[f"{a['by_kind'].get(k, 0):,}" for a in res["audits"]]]
                )
                + " |"
            )
        ok = sum(1 for a in res["answers"] if not a["problems"])
        lines += [
            "",
            f"Index: {res['index']['n_chunks']:,} chunks ({res['index']['n_embedded']:,} embedded), "
            f"embedder `{res['index']['embedder']}`. Questions with fully resolving citations: "
            f"{ok}/{len(res['answers'])}.",
            "",
        ]
        for a in res["answers"]:
            status = "ok" if not a["problems"] else "; ".join(a["problems"])
            lines.append(
                f"* {a['question']} -> {len(a['citations'])} citations "
                f"({', '.join(a['citations']) or '-'}): {status}"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--base", type=Path, default=DEFAULT_BASE_CONFIG)
    p.add_argument("--docs", nargs="+", default=DEFAULT_DOCS, help="doc ids to chunk and index")
    p.add_argument("--keep", action="store_true", help="keep the scratch index for inspection")
    p.add_argument(
        "--scratch",
        type=Path,
        default=None,
        help="scratch directory for the throwaway index (default: data/processed/_smoke). "
        "The embedded vector store commits every point, which is very slow on a hard disk: "
        "point this at an SSD to finish in a minute instead of half an hour. The directory "
        f"must be named {SCRATCH_NAME!r}.",
    )
    p.add_argument("--out", type=Path, default=None, help="report path")
    args = p.parse_args(argv)

    scratch = (args.scratch or scratch_dir()).resolve()
    if scratch.name != SCRATCH_NAME:
        p.error(f"--scratch must be a directory named {SCRATCH_NAME!r}, got {scratch}")
    remove_scratch(scratch)  # a leftover from an interrupted smoke run
    scratch.mkdir(parents=True)
    (scratch / MARKER).write_text(
        "Throwaway index written by scripts/smoke_pipeline_a.py (hash embedder, stub models).\n"
        "Never a real index; safe to delete.\n",
        encoding="utf-8",
    )
    os.environ["DOCRAG_INDEX_DIR"] = str(scratch)
    get_settings.cache_clear()
    from docrag.index.store import index_dir, qdrant_local_path, reset_qdrant
    from docrag.utils.logging import configure_logging

    configure_logging(get_settings().docrag_log_level)
    cfg = load_config(args.base)
    assert scratch in index_dir(cfg, stub=True).parents and scratch in qdrant_local_path().parents
    failures = 0
    try:
        results = [run_strategy(s, args.base, args.docs) for s in STRATEGIES]
        report = render(results, args.docs, cfg)
        out = args.out or (get_settings().results_dir / "tables" / "smoke_pipeline_a.md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report, encoding="utf-8", newline="\n")
        for res in results:
            bad = [a for a in res["answers"] if a["problems"]]
            failures += len(bad)
            totals = {k: sum(a[k] for a in res["audits"]) for k, _ in REPORT_FIELDS}
            print(
                f"{res['strategy']:9s} chunks={totals['chunks']:5d} "
                f"tables_split={totals['tables_split']} empty={totals['empty_chunks']} "
                f"near_empty={totals['near_empty_chunks']} "
                f"no_ids={totals['chunks_without_element_ids']} "
                f"heading_only={totals['heading_only_chunks']} "
                f"lost_text={totals['text_elements_not_in_any_chunk']} "
                f"citations_ok={len(res['answers']) - len(bad)}/{len(res['answers'])}"
            )
        print(f"wrote {out}")
    finally:
        reset_qdrant()
        if args.keep:
            print(f"kept scratch index at {scratch}")
        else:
            remove_scratch(scratch)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

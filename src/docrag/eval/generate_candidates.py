"""Candidate Q/A generation for the evaluation set.

1. Stratified page sampling over the parsed corpus: ``figure`` pages (a figure crop above the
   size floor), ``table`` pages (>= 1 table, no qualifying figure), ``text`` pages (>= 800 chars,
   no tables/figures). Sampling is seeded.
2. A VLM from a *different model family than the answerer* (asserted at runtime) proposes
   Q/A pairs per page with answer_type, tolerance, category, difficulty and the element ids it
   used (chosen from the element list we show it).
3. Candidates are written to ``data/eval/candidates.jsonl`` for human review.

Target category mix: text_lookup 20%, table_lookup 25%, chart_reading 25%, multi_hop 15%,
numeric_computation 10%, unanswerable 5%.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from docrag.config import REPO_ROOT, PipelineConfig, get_settings
from docrag.generate.llm import ImagePart, Message, get_llm
from docrag.generate.prompts import get_prompt
from docrag.ingest.figures import load_png
from docrag.ingest.pipeline import load_parsed_corpus
from docrag.ingest.render import page_image_path
from docrag.schemas import CandidateRecord, Element, ElementType, ParsedDocument
from docrag.utils.logging import get_logger
from docrag.utils.usage import QuotaStop

log = get_logger(__name__)

TARGET_MIX: dict[str, float] = {
    "text_lookup": 0.20,
    "table_lookup": 0.25,
    "chart_reading": 0.25,
    "multi_hop": 0.15,
    "numeric_computation": 0.10,
    "unanswerable": 0.05,
}
# Which page stratum each category is sampled from.
CATEGORY_STRATUM: dict[str, list[str]] = {
    "text_lookup": ["text"],
    "table_lookup": ["table"],
    "chart_reading": ["figure"],
    "multi_hop": ["table", "figure"],
    "numeric_computation": ["table"],
    "unanswerable": ["text", "table", "figure"],
}
QUESTIONS_PER_PAGE = 2
MIN_TEXT_CHARS = 800


class ProposedItem(BaseModel):
    question: str
    answer: str
    answer_type: str = "string"
    tolerance: float = 0.01
    gold_element_ids: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    notes: str = ""


class Proposals(BaseModel):
    items: list[ProposedItem] = Field(default_factory=list)


@dataclass
class PageRef:
    parsed: ParsedDocument
    page: int
    kind: str  # text | table | figure

    @property
    def doc_id(self) -> str:
        return self.parsed.doc.doc_id


def classify_pages(parsed_docs: list[ParsedDocument], min_figure_area_px: int) -> list[PageRef]:
    """Assign every page to exactly one stratum (or none)."""
    out: list[PageRef] = []
    for pd in parsed_docs:
        by_page: dict[int, list[Element]] = {}
        for e in pd.elements:
            by_page.setdefault(e.page, []).append(e)
        for pg in pd.pages:
            els = by_page.get(pg.page, [])
            figs = [
                e for e in els if e.type == ElementType.FIGURE and _figure_ok(e, min_figure_area_px)
            ]
            tables = [e for e in els if e.type == ElementType.TABLE and (e.n_rows or 0) >= 2]
            chars = sum(
                len(e.text) for e in els if e.type not in (ElementType.TABLE, ElementType.FIGURE)
            )
            if figs:
                out.append(PageRef(pd, pg.page, "figure"))
            elif tables:
                out.append(PageRef(pd, pg.page, "table"))
            elif chars >= MIN_TEXT_CHARS:
                out.append(PageRef(pd, pg.page, "text"))
    return out


def _figure_ok(e: Element, min_area: int) -> bool:
    # Prefer the VLM's judgement when present; otherwise fall back to bbox size on a letter page.
    if e.figure is not None:
        return e.figure.chart_type not in ("not_a_chart", "diagram") and bool(e.figure.data_table)
    return e.bbox.area * (1700 * 2200) >= min_area


def plan_counts(n_candidates: int) -> dict[str, int]:
    counts = {c: round(n_candidates * f) for c, f in TARGET_MIX.items()}
    diff = n_candidates - sum(counts.values())
    counts["table_lookup"] += diff
    return counts


def sample_pages(
    pages: list[PageRef], counts: dict[str, int], seed: int
) -> list[tuple[str, PageRef]]:
    """Return (category, page) assignments, spreading pages across documents."""
    rng = random.Random(seed)
    by_kind: dict[str, list[PageRef]] = {}
    for p in pages:
        by_kind.setdefault(p.kind, []).append(p)
    for lst in by_kind.values():
        rng.shuffle(lst)
    used: set[tuple[str, int]] = set()
    plan: list[tuple[str, PageRef]] = []
    for category, n in counts.items():
        need = -(-n // QUESTIONS_PER_PAGE)  # ceil
        pool = [p for k in CATEGORY_STRATUM[category] for p in by_kind.get(k, [])]
        # round-robin over documents so no single filing dominates a category
        by_doc: dict[str, list[PageRef]] = {}
        for p in pool:
            by_doc.setdefault(p.doc_id, []).append(p)
        docs = sorted(by_doc)
        rng.shuffle(docs)
        picked = 0
        i = 0
        while picked < need and any(by_doc.values()):
            d = docs[i % len(docs)]
            i += 1
            while by_doc[d]:
                p = by_doc[d].pop()
                if (p.doc_id, p.page) in used:
                    continue
                used.add((p.doc_id, p.page))
                plan.append((category, p))
                picked += 1
                break
            if i > 10 * need + len(docs):
                break
        if picked < need:
            log.warning("category %s: only %d of %d pages available", category, picked, need)
    return plan


def element_menu(parsed: ParsedDocument, page: int) -> str:
    lines = []
    for e in parsed.elements_on_page(page):
        if e.type in (ElementType.PAGE_HEADER, ElementType.PAGE_FOOTER):
            continue
        desc = e.caption_text or e.text
        if e.type == ElementType.TABLE and e.table_markdown:
            desc = (e.caption_text or "") + " " + e.table_markdown.splitlines()[0][:100]
        lines.append(f"- {e.element_id} [{e.type.value}] {desc.strip()[:110]}")
    return "\n".join(lines)


_NORM = re.compile(r"[^a-z0-9 ]+")


def _norm_q(q: str) -> str:
    return _NORM.sub("", q.lower()).strip()


def generate_candidates(
    cfg: PipelineConfig,
    n_candidates: int = 260,
    out_path: Path | None = None,
    stub: bool = False,
    parsed_docs: list[ParsedDocument] | None = None,
) -> list[CandidateRecord]:
    cfg.assert_eval_families()
    settings = get_settings()
    out_path = out_path or (settings.eval_dir / "candidates.jsonl")
    parsed_docs = parsed_docs if parsed_docs is not None else load_parsed_corpus(cfg, stub=stub)
    pages = classify_pages(parsed_docs, cfg.ingest.min_figure_area_px)
    strata = Counter(p.kind for p in pages)
    log.info("page strata: %s (%d pages over %d docs)", dict(strata), len(pages), len(parsed_docs))
    counts = plan_counts(n_candidates)
    plan = sample_pages(pages, counts, cfg.run.seed)
    gen_cfg = cfg.models.llm(cfg.eval.question_generator)
    llm = get_llm(gen_cfg, cfg.generation.prompt_version, stub=stub)
    records: list[CandidateRecord] = []
    seen_q: set[str] = set()
    qid = 0
    cost = 0.0
    n_pages_done = 0
    for category, ref in plan:
        pd = ref.parsed
        n = min(
            QUESTIONS_PER_PAGE, counts[category] - sum(1 for r in records if r.category == category)
        )
        if n <= 0:
            continue
        img_path = page_image_path(pd.doc.doc_id, ref.page, cfg.ingest.dpi)
        if not img_path.exists():
            log.warning("missing page image %s", img_path)
            continue
        prompt = get_prompt(cfg.generation.prompt_version, "qgen_user").format(
            page=ref.page,
            company=pd.doc.company,
            year=pd.doc.fiscal_year,
            page_kind=ref.kind,
            n=n,
            category=category,
        )
        prompt += (
            "\n\nElements on this page (cite gold_element_ids from this list):\n"
            + element_menu(pd, ref.page)
        )
        parts: list[Any] = [
            TextPartOrImage(img_path, cfg.vision.image_max_side, gen_cfg.supports_images),
            prompt,
        ]
        try:
            resp = llm.complete(
                [Message.user(*[p for p in parts if p is not None])],
                system=get_prompt(cfg.generation.prompt_version, "qgen_system"),
                schema=Proposals,
                namespace="qgen",
                temperature=0.3,
            )
        except QuotaStop:
            # candidates.jsonl is only written once every page is done; finished pages are in
            # the content cache, so the rerun replays them and continues here.
            log.warning(
                "candidate generation stopped after %d of %d pages (%d candidates so far); "
                "nothing written yet, rerun to continue",
                n_pages_done,
                len(plan),
                len(records),
            )
            raise
        n_pages_done += 1
        cost += resp.usage.cost_usd
        proposals: Proposals = resp.parsed
        valid_ids = {e.element_id for e in pd.elements_on_page(ref.page)}
        for item in proposals.items[:n]:
            nq = _norm_q(item.question)
            if not nq or nq in seen_q:
                continue
            seen_q.add(nq)
            qid += 1
            atype = (
                item.answer_type
                if item.answer_type in ("numeric", "string", "boolean", "unanswerable")
                else "string"
            )
            if category == "unanswerable":
                atype = "unanswerable"
            gold_ids = [g for g in item.gold_element_ids if g in valid_ids]
            records.append(
                CandidateRecord(
                    qid=f"c{qid:04d}",
                    question=item.question.strip(),
                    answer=item.answer.strip() if atype != "unanswerable" else "unanswerable",
                    answer_type=atype,
                    tolerance=item.tolerance if atype == "numeric" else None,
                    category=category,
                    gold_doc_id=pd.doc.doc_id,
                    gold_pages=[] if atype == "unanswerable" else [ref.page],
                    gold_elements=[] if atype == "unanswerable" else gold_ids,
                    difficulty=item.difficulty
                    if item.difficulty in ("easy", "medium", "hard")
                    else "medium",
                    notes=item.notes.strip(),
                    status="proposed",
                    proposed_by=f"{gen_cfg.family}:{gen_cfg.model}",
                    page_kind=ref.kind,
                    crop_path=_rel(img_path),
                )
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    summary = {
        "n_candidates": len(records),
        "by_category": dict(Counter(r.category for r in records)),
        "by_answer_type": dict(Counter(r.answer_type for r in records)),
        "n_docs": len({r.gold_doc_id for r in records}),
        "page_strata": dict(strata),
        "generator": f"{gen_cfg.family}:{gen_cfg.model}",
        "cost_usd": round(cost, 4),
        "seed": cfg.run.seed,
    }
    (out_path.with_suffix(".summary.json")).write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log.info("wrote %d candidates to %s: %s", len(records), out_path, summary["by_category"])
    return records


def TextPartOrImage(img_path: Path, max_side: int, supports_images: bool) -> ImagePart | None:  # noqa: N802
    if not supports_images:
        return None
    return ImagePart(load_png(img_path, max_side))


def _rel(path: Path) -> str:
    return (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else path.as_posix()
    )

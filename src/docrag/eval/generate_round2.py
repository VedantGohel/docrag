"""Candidate generation, round 2: more multi_hop and unanswerable candidates (PROGRESS D55).

Round 1 (``generate_candidates``, Session E, seed 42) left multi_hop and unanswerable short of
their quotas after review: most multi_hop candidates were single lookups, and 9 of the 13
unanswerable ones are answered in the filing. Round 2 uses the same seeded page sampling
(``sample_pages`` over the same strata, pages round 1 used left out), the same generator and the
same prompts, plus one rule per category, checked in code before a candidate is kept:

* ``multi_hop``: two facts from the same filing, in two different elements of the page (a table
  value and the sentence that explains it, a chart and its text, a footnote and its table, two
  tables). A proposal citing fewer than two distinct elements of the page is dropped.
* ``unanswerable``: plausible for that filing but absent from it. The generator names the key
  term and at least two synonyms (``absent_terms``); every term is searched in the whole
  filing's PDF text, and a proposal is dropped if any term occurs.

Dropped proposals go to ``<out>.dropped.jsonl`` with the reason (and the pages a term was found
on). Pages are planned at twice the target (four times for unanswerable), and generation stops for a category once its target
is kept, or for the round once ``max_usd`` is spent. New qids continue after round 1's.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from docrag.config import REPO_ROOT, PipelineConfig, get_settings
from docrag.eval.generate_candidates import (
    QUESTIONS_PER_PAGE,
    TextPartOrImage,
    _norm_q,
    _rel,
    classify_pages,
    element_menu,
    sample_pages,
)
from docrag.generate.llm import Message, get_llm
from docrag.generate.prompts import get_prompt
from docrag.ingest.pipeline import load_parsed_corpus
from docrag.ingest.render import page_image_path
from docrag.schemas import CandidateRecord, ParsedDocument
from docrag.utils.logging import get_logger

log = get_logger(__name__)

ROUND = 2
DEFAULT_SEED = 43  # round 1 used run.seed = 42
DEFAULT_TARGETS = {"multi_hop": 30, "unanswerable": 15}
# pages planned per page needed: the rules drop some proposals, the PDF search most
OVERSAMPLE = {"multi_hop": 2, "unanswerable": 4}

RULES: dict[str, str] = {
    "multi_hop": (
        "Additional rule for multi_hop: each question must need TWO facts from this filing that "
        "sit in two DIFFERENT elements of the list below (for example a table value and the "
        "sentence that explains it, a chart and the text about it, a footnote and the table it "
        "qualifies, or two different tables). A question answerable from one element alone is not "
        "multi_hop. Put both element ids in gold_element_ids. Never combine facts from another "
        "company's or another year's filing; never ask about page numbers or layout; never ask "
        "for the $100 starting investment of a performance graph."
    ),
    "unanswerable": (
        "Additional rule for unanswerable: ask something a reader of {company}'s fiscal {year} "
        "10-K could plausibly expect it to disclose, specific enough to have a single answer if "
        "it were disclosed, but which this filing does not disclose anywhere (not only on this "
        "page). Give absent_terms: the question's key term and at least two synonyms or other "
        "phrasings a 10-K would use for it (for example 'research and development', 'R&D', "
        "'product development costs'). Every term is searched in the whole filing and the "
        "question is dropped if any of them occurs, so choose the terms an answer would have to "
        "contain. The answer must be 'unanswerable'."
    ),
}


class ProposedItem2(BaseModel):
    question: str
    answer: str
    answer_type: str = "string"
    tolerance: float = 0.01
    gold_element_ids: list[str] = Field(default_factory=list)
    difficulty: str = "medium"
    notes: str = ""
    absent_terms: list[str] = Field(default_factory=list)  # unanswerable only


class Proposals2(BaseModel):
    items: list[ProposedItem2] = Field(default_factory=list)


_NON_WORD = re.compile(r"[^a-z0-9&%$]+")


def _norm_text(s: str) -> str:
    """Lower case, every run of other characters one space (hyphens, line breaks, quotes)."""
    return " " + _NON_WORD.sub(" ", s.lower()).strip() + " "


def term_hits(terms: list[str], page_texts: list[str]) -> dict[str, list[int]]:
    """For each term, the 1-based pages of the filing it occurs on: any case, hyphens, line
    breaks and spaces alike, starting at a word. A term of 4+ characters also matches when its
    last word goes on ('dividend' finds 'dividends', 'dividend-paying'), and a plural term finds
    the singular ('revenues' finds 'revenue', 'subsidiaries' 'subsidiary'): erring towards a hit
    keeps a question out rather than letting an answerable one through as 'unanswerable'."""
    pages = [_norm_text(t) for t in page_texts]
    out: dict[str, list[int]] = {}
    for term in terms:
        t = _norm_text(term).strip()
        if not t:
            continue
        if len(t) >= 6 and t.endswith("ies"):  # subsidiaries: subsidiary too
            t = t[:-3]
        elif len(t) >= 5 and t.endswith("s") and not t.endswith("ss"):  # revenues: revenue too
            t = t[:-1]
        tail = "" if len(t) >= 4 else r"(?![a-z0-9])"
        rx = re.compile(r"(?<![a-z0-9])" + re.escape(t) + tail)
        out[term] = [i + 1 for i, p in enumerate(pages) if rx.search(p)]
    return out


def filing_pdf(pd: ParsedDocument) -> Path:
    stored = Path(pd.doc.pdf_path) if pd.doc.pdf_path else None
    p = stored or Path("data/raw") / pd.doc.doc_id / f"{pd.doc.doc_id}.pdf"
    return p if p.is_absolute() else REPO_ROOT / p


def pdf_page_texts(pd: ParsedDocument) -> list[str]:
    import fitz

    with fitz.open(filing_pdf(pd)) as d:
        return [page.get_text() for page in d]


_PAGE_RE = re.compile(r"p(\d+)\.png$")


def round1_pages(prior: list[CandidateRecord]) -> set[tuple[str, int]]:
    """Every (filing, page) a round-1 candidate was generated from (its gold page, or for an
    unanswerable one the page its crop shows)."""
    used = {(c.gold_doc_id, p) for c in prior for p in c.gold_pages}
    for c in prior:
        m = _PAGE_RE.search(c.crop_path or "")
        if m:
            used.add((c.gold_doc_id, int(m.group(1))))
    return used


def _next_qid(prior: list[CandidateRecord]) -> int:
    nums = [int(c.qid[1:]) for c in prior if c.qid[:1] == "c" and c.qid[1:].isdigit()]
    return max(nums, default=0)


def generate_round2(
    cfg: PipelineConfig,
    targets: dict[str, int] | None = None,
    seed: int = DEFAULT_SEED,
    out_path: Path | None = None,
    round1_path: Path | None = None,
    max_usd: float = 0.45,
    stub: bool = False,
    parsed_docs: list[ParsedDocument] | None = None,
    llm: Any = None,
    page_texts: Callable[[ParsedDocument], list[str]] | None = None,
) -> dict[str, Any]:
    """Generate round 2 into ``out_path`` (default ``data/eval/candidates_round2.jsonl``);
    round 1's file is only read. Returns the summary (also written next to the output)."""
    cfg.assert_eval_families()
    settings = get_settings()
    targets = dict(targets or DEFAULT_TARGETS)
    unknown = set(targets) - set(RULES)
    if unknown:
        raise ValueError(f"round 2 generates only {sorted(RULES)}, not {sorted(unknown)}")
    round1_path = round1_path or settings.eval_dir / "candidates.jsonl"
    out_path = out_path or settings.eval_dir / "candidates_round2.jsonl"
    prior = [
        CandidateRecord.model_validate_json(x)
        for x in round1_path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]
    used = round1_pages(prior)
    seen_q = {_norm_q(c.question) for c in prior}
    parsed_docs = parsed_docs if parsed_docs is not None else load_parsed_corpus(cfg)
    pages = [
        p
        for p in classify_pages(parsed_docs, cfg.ingest.min_figure_area_px)
        if (p.doc_id, p.page) not in used
    ]
    plan = sample_pages(pages, {c: n * OVERSAMPLE[c] for c, n in targets.items()}, seed)
    gen_cfg = cfg.models.llm(cfg.eval.question_generator)
    llm = llm or get_llm(gen_cfg, cfg.generation.prompt_version, stub=stub)
    texts = page_texts or pdf_page_texts
    text_cache: dict[str, list[str]] = {}
    kept: list[CandidateRecord] = []
    dropped: list[dict[str, Any]] = []
    qid = _next_qid(prior)
    cost = new_spend = 0.0
    requests = 0
    stopped = ""
    for category, ref in plan:
        have = sum(1 for r in kept if r.category == category)
        n = min(QUESTIONS_PER_PAGE, targets[category] - have)
        if n <= 0:
            continue
        if new_spend >= max_usd:
            stopped = f"budget: ${new_spend:.4f} spent of ${max_usd:.2f}"
            break
        pd = ref.parsed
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
        prompt += "\n\n" + RULES[category].format(company=pd.doc.company, year=pd.doc.fiscal_year)
        prompt += (
            "\n\nElements on this page (cite gold_element_ids from this list):\n"
            + element_menu(pd, ref.page)
        )
        parts: list[Any] = [
            TextPartOrImage(img_path, cfg.vision.image_max_side, gen_cfg.supports_images),
            prompt,
        ]
        resp = llm.complete(
            [Message.user(*[p for p in parts if p is not None])],
            system=get_prompt(cfg.generation.prompt_version, "qgen_system"),
            schema=Proposals2,
            namespace="qgen",
            temperature=0.3,
        )
        requests += 1
        cost += resp.usage.cost_usd
        if not resp.cached:
            new_spend += resp.usage.cost_usd
        valid_ids = {e.element_id for e in pd.elements_on_page(ref.page)}
        taken = 0  # a page keeps at most n; a later proposal may replace a dropped one
        for item in resp.parsed.items:
            if taken >= n:
                break
            base = {
                "doc_id": pd.doc.doc_id,
                "page": ref.page,
                "category": category,
                "question": item.question.strip(),
            }
            nq = _norm_q(item.question)
            if not nq or nq in seen_q:
                dropped.append({**base, "reason": "duplicate question"})
                continue
            gold_ids = list(dict.fromkeys(g for g in item.gold_element_ids if g in valid_ids))
            notes = item.notes.strip()
            if category == "multi_hop" and len(gold_ids) < 2:
                dropped.append(
                    {
                        **base,
                        "reason": "fewer than two distinct elements cited",
                        "gold_element_ids": item.gold_element_ids,
                    }
                )
                continue
            if category == "unanswerable":
                terms = list(dict.fromkeys(t.strip() for t in item.absent_terms if t.strip()))
                if len(terms) < 3:
                    dropped.append(
                        {
                            **base,
                            "reason": "fewer than a key term and two synonyms",
                            "absent_terms": terms,
                        }
                    )
                    continue
                if pd.doc.doc_id not in text_cache:
                    text_cache[pd.doc.doc_id] = texts(pd)
                filing = text_cache[pd.doc.doc_id]
                hits = {t: p for t, p in term_hits(terms, filing).items() if p}
                if hits:
                    dropped.append({**base, "reason": "a term occurs in the filing", "hits": hits})
                    continue
                notes = (
                    f"{notes} PDF search of all {len(filing)} pages: no occurrence of "
                    + "; ".join(repr(t) for t in terms)
                ).strip()
            seen_q.add(nq)
            taken += 1
            qid += 1
            atype = (
                item.answer_type
                if item.answer_type in ("numeric", "string", "boolean", "unanswerable")
                else "string"
            )
            if category == "unanswerable":
                atype = "unanswerable"
            kept.append(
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
                    notes=notes,
                    status="proposed",
                    proposed_by=f"{gen_cfg.family}:{gen_cfg.model}",
                    page_kind=ref.kind,
                    crop_path=_rel(img_path),
                    rationale=f"round {ROUND}",
                )
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(r.model_dump_json() + "\n")
    with open(out_path.with_suffix(".dropped.jsonl"), "w", encoding="utf-8") as f:
        for d in dropped:
            f.write(json.dumps(d) + "\n")
    by_cat: Counter[str] = Counter(str(r.category) for r in kept)
    summary = {
        "round": ROUND,
        "seed": seed,
        "targets": targets,
        "kept": dict(by_cat),
        "short": {c: n - by_cat[c] for c, n in targets.items() if by_cat[c] < n},
        "dropped": dict(Counter(d["reason"] for d in dropped)),
        "requests": requests,
        "pages_planned": len(plan),
        "round1_pages_excluded": len(used),
        "first_qid": f"c{_next_qid(prior) + 1:04d}",
        "last_qid": kept[-1].qid if kept else None,
        "generator": f"{gen_cfg.family}:{gen_cfg.model}",
        "cost_usd": round(cost, 4),
        "new_spend_usd": round(new_spend, 4),
        "max_usd": max_usd,
        "stopped": stopped or None,
    }
    out_path.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2), "utf-8")
    log.info("round 2: kept %s, dropped %s, $%.4f", dict(by_cat), summary["dropped"], cost)
    return summary

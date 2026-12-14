"""Candidate generation round 2 (multi_hop and unanswerable): a fake generator and fake PDF text,
no API call and no Kaggle call."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.eval.generate_round2 import Proposals2, ProposedItem2, generate_round2, term_hits
from docrag.generate.llm import LLMResponse, Message, TextPart
from docrag.ingest.render import page_image_path
from docrag.schemas import CandidateRecord, ParsedDocument, Usage

# what the fake filings' PDFs say: "revenue" occurs, "spaceflight" never does
FILING_TEXT = ["Revenue by segment. Operating expenses were flat.", "Quarterly revenue rose."]


def _clone(parsed: ParsedDocument, doc_id: str) -> ParsedDocument:
    text = json.dumps(parsed.model_dump(mode="json")).replace(parsed.doc.doc_id, doc_id)
    return ParsedDocument.model_validate_json(text)


class FakeGenerator:
    """Answers each page request by category: multi_hop citing two elements (kept), one element
    (dropped) or a round-1 question (dropped); unanswerable with absent terms (kept), a term the
    filing contains (dropped) or too few terms (dropped)."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {"multi_hop": 0, "unanswerable": 0}

    def complete(self, messages: Sequence[Message], **kw: Any) -> LLMResponse:
        prompt = " ".join(p.text for p in messages[0].parts if isinstance(p, TextPart))
        assert kw["schema"] is Proposals2 and kw["namespace"] == "qgen"
        where = re.search(r"This is page (\d+) of the (.+?) fiscal", prompt)
        assert where is not None
        tag = f"p{where.group(1)} {where.group(2)}"
        ids = re.findall(r"^- (\S+) \[", prompt, re.M)
        cat = "multi_hop" if "category 'multi_hop'" in prompt else "unanswerable"
        k = self.calls[cat] = self.calls[cat] + 1
        if cat == "multi_hop":
            assert "two DIFFERENT elements" in prompt
            items = [
                ProposedItem2(
                    question=f"Two facts {tag} {k}?", answer="1", gold_element_ids=ids[:2]
                ),
                ProposedItem2(
                    question=f"One fact {tag} {k}?", answer="2", gold_element_ids=ids[:1]
                ),
                ProposedItem2(
                    question="What was round one about?", answer="3", gold_element_ids=ids[:2]
                ),
            ]
            items = [items[2], items[1], items[0]] if k == 1 else items[:1]
        else:
            assert "absent_terms" in prompt and "fiscal 2024" in prompt
            absent = ["spaceflight revenue", "orbital launches", "space services"]
            items = [
                ProposedItem2(question=f"Space {tag}?", answer="x", absent_terms=absent),
                ProposedItem2(
                    question=f"Revenue {tag}?",
                    answer="x",
                    absent_terms=["turnover", "Revenues", "sales"],
                ),
                ProposedItem2(
                    question=f"Few {tag}?", answer="x", absent_terms=["spaceflight", "orbit"]
                ),
            ]
            items = [items[1], items[2], items[0]] if k == 1 else items[1:2]
        return LLMResponse(text="", usage=Usage(cost_usd=0.002), parsed=Proposals2(items=items))


def _setup(parsed_doc: ParsedDocument, tmp_path: Path) -> tuple[Any, list[ParsedDocument], Path]:
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.dpi": 72})
    docs = [parsed_doc, _clone(parsed_doc, "TESTB_2024"), _clone(parsed_doc, "TESTC_2024")]
    for d in docs:
        for pg in d.pages:
            p = page_image_path(d.doc.doc_id, pg.page, 72)
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (340, 440), (255, 255, 255)).save(p)
    round1 = tmp_path / "candidates.jsonl"
    prior = [
        CandidateRecord(
            qid="c0259",
            question="What was round one about?",
            answer="1",
            answer_type="numeric",
            category="table_lookup",
            gold_doc_id="TEST_2024",
            gold_pages=[1],
        ),
        CandidateRecord(
            qid="c0007",
            question="Unanswerable in round one?",
            answer="unanswerable",
            answer_type="unanswerable",
            category="unanswerable",
            gold_doc_id="TESTB_2024",
            crop_path="/kaggle/working/data/page_images/dpi72/TESTB_2024/p0002.png",
        ),
    ]
    round1.write_text("".join(c.model_dump_json() + "\n" for c in prior), encoding="utf-8")
    return cfg, docs, round1


def test_round2_keeps_only_what_its_rules_allow(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg, docs, round1 = _setup(parsed_doc, tmp_path)
    before = round1.read_bytes()
    out = tmp_path / "candidates_round2.jsonl"
    gen = FakeGenerator()
    s = generate_round2(
        cfg,
        {"multi_hop": 2, "unanswerable": 2},
        seed=43,
        out_path=out,
        round1_path=round1,
        parsed_docs=docs,
        llm=gen,
        page_texts=lambda pd: FILING_TEXT,
    )
    kept = [CandidateRecord.model_validate_json(x) for x in out.read_text("utf-8").splitlines()]
    dropped = [
        json.loads(x) for x in out.with_suffix(".dropped.jsonl").read_text("utf-8").splitlines()
    ]
    assert round1.read_bytes() == before  # round 1 is only read
    assert [c.qid for c in kept] == [f"c{n:04d}" for n in range(260, 260 + len(kept))]
    assert s["first_qid"] == "c0260" and s["seed"] == 43 and s["round1_pages_excluded"] == 2
    # pages round 1 used are never sampled again
    assert not {(c.gold_doc_id, int(c.crop_path[-8:-4])) for c in kept} & {
        ("TEST_2024", 1),
        ("TESTB_2024", 2),
    }
    mh = [c for c in kept if c.category == "multi_hop"]
    assert len(mh) == 2 and all(len(set(c.gold_elements)) >= 2 for c in mh)
    un = [c for c in kept if c.category == "unanswerable"]
    assert len(un) == 1 and un[0].answer == "unanswerable" and un[0].gold_pages == []
    assert "no occurrence of 'spaceflight revenue'" in un[0].notes and "all 2 pages" in un[0].notes
    assert all(c.rationale == "round 2" and c.status == "proposed" for c in kept)
    reasons = {d["reason"] for d in dropped}
    assert reasons == {
        "fewer than two distinct elements cited",
        "duplicate question",
        "a term occurs in the filing",
        "fewer than a key term and two synonyms",
    }
    hit = next(d for d in dropped if d["reason"] == "a term occurs in the filing")
    assert hit["hits"] == {"Revenues": [1, 2]}  # 'Revenue' and 'revenue' on both pages
    assert s["kept"] == {"multi_hop": 2, "unanswerable": 1} and s["short"] == {"unanswerable": 1}
    assert s["requests"] == sum(gen.calls.values()) and s["new_spend_usd"] == round(
        0.002 * s["requests"], 4
    )
    assert json.loads(out.with_suffix(".summary.json").read_text("utf-8"))["round"] == 2

    # the budget: nothing is asked once it is spent
    s0 = generate_round2(
        cfg,
        {"multi_hop": 2},
        out_path=tmp_path / "r0.jsonl",
        round1_path=round1,
        parsed_docs=docs,
        llm=FakeGenerator(),
        max_usd=0.0,
        page_texts=lambda pd: FILING_TEXT,
    )
    assert (
        s0["requests"] == 0
        and s0["stopped"].startswith("budget")
        and s0["short"] == {"multi_hop": 2}
    )


def test_term_hits_errs_towards_a_hit() -> None:
    pages = ["Asia-Pacific sales rose; dividends paid.", "R&D was flat.\nresearch and\ndevelopment"]
    hits = term_hits(
        ["Asia Pacific", "dividend", "R&D", "research and development", "rent", "AI", "orbit"],
        pages,
    )
    assert hits["Asia Pacific"] == [1]  # hyphen and space alike
    assert hits["dividend"] == [1]  # a 4+ character term goes on: dividends
    assert hits["R&D"] == [2] and hits["research and development"] == [2]  # line breaks
    assert hits["rent"] == [] and hits["AI"] == [] and hits["orbit"] == []  # 'paid' is not 'AI'
    more = term_hits(["subsidiaries", "dividends", "sales"], ["one subsidiary", "a sale"])
    assert more == {"subsidiaries": [1], "dividends": [], "sales": [2]}

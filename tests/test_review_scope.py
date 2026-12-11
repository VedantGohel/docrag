"""eval-review: filing-scoped questions, the key legend, and the absence check shown for
unanswerable candidates (key-free; files under the isolated tmp data dir)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import docrag.eval.review_cli as review_cli
from docrag.config import get_settings
from docrag.eval.review_cli import run_review, write_goldset
from docrag.eval.scope import filing_prefix, keyword_hits, keywords, scope_question
from docrag.schemas import CandidateRecord, GoldRecord


def test_filing_prefix_and_scope_question() -> None:
    assert filing_prefix("GOOGL_2024") == "In Alphabet's fiscal 2024 Form 10-K: "
    assert filing_prefix("MCD_2023") == "In McDonald's fiscal 2023 Form 10-K: "
    assert filing_prefix("JNJ_2025") == "In Johnson & Johnson's fiscal 2025 Form 10-K: "
    assert filing_prefix("ZZZ_2024") == "In ZZZ's fiscal 2024 Form 10-K: "
    q = scope_question("What state law governs the anti-takeover provisions? ", "GOOGL_2024")
    assert q == (
        "In Alphabet's fiscal 2024 Form 10-K: What state law governs the anti-takeover provisions?"
    )
    assert scope_question(q, "GOOGL_2024") == q  # added once


def _cands(path: Path) -> list[CandidateRecord]:
    out = [
        CandidateRecord(
            qid="c0001",
            question="What state law governs the corporation [per the charter]?",
            answer="Delaware",
            answer_type="string",
            category="text_lookup",
            gold_doc_id="GOOGL_2024",
            gold_pages=[25],
        ),
        CandidateRecord(
            qid="c0002",
            question="How many shares?",
            answer="5",
            answer_type="numeric",
            category="table_lookup",
            gold_doc_id="AAPL_2023",
        ),
        CandidateRecord(
            qid="c0003",
            question="What was the research and development expense for Widgets in 2024?",
            answer="unanswerable",
            answer_type="unanswerable",
            category="unanswerable",
            gold_doc_id="DOC_2024",
        ),
    ]
    path.write_text("".join(c.model_dump_json() + "\n" for c in out), encoding="utf-8")
    return out


def test_goldset_questions_carry_the_filing_prefix(tmp_path: Path) -> None:
    cands = _cands(tmp_path / "candidates.jsonl")
    before = (tmp_path / "candidates.jsonl").read_bytes()
    progress = {
        "c0001": {"status": "accepted", "record": {"verified_by": "v"}},
        # the reviewer typed the prefix in an edit: it is not doubled
        "c0002": {
            "status": "edited",
            "record": {
                "question": "In Apple's fiscal 2023 Form 10-K: How many shares were outstanding?",
                "verified_by": "v",
            },
        },
        "c0003": {"status": "rejected"},
    }
    n = write_goldset(tmp_path / "goldset.jsonl", cands, progress)
    rows = [
        GoldRecord.model_validate_json(x)
        for x in (tmp_path / "goldset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert n == 2
    assert [r.question for r in rows] == [
        "In Alphabet's fiscal 2024 Form 10-K: What state law governs the corporation "
        "[per the charter]?",
        "In Apple's fiscal 2023 Form 10-K: How many shares were outstanding?",
    ]
    assert (tmp_path / "candidates.jsonl").read_bytes() == before  # candidates untouched


def _parsed(doc_id: str, elements: list[dict[str, object]], sub: str = "abc123") -> Path:
    d = get_settings().processed_dir / "parsed" / sub
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{doc_id}.json"
    doc = {"doc_id": doc_id, "pdf_path": f"data/raw/{doc_id}/{doc_id}.pdf"}
    p.write_text(json.dumps({"doc": doc, "elements": elements}), encoding="utf-8")
    return p


def _el(page: int, i: int, text: str) -> dict[str, object]:
    return {"element_id": f"DOC_2024:p{page}:text{i}", "page": page, "type": "text", "text": text}


def test_keyword_hits_rank_elements_and_skip_stub_parses() -> None:
    _parsed(
        "DOC_2024",
        [
            _el(3, 0, "Our research and development expense rose."),
            _el(9, 0, "Widgets research and development expense was $5 million in 2024."),
            _el(12, 0, "Nothing relevant here."),
        ],
    )
    _parsed("DOC_2024", [_el(1, 0, "widgets widgets widgets")], sub="zzz-stub")
    q = scope_question("What was the research and development expense for Widgets?", "DOC_2024")
    assert keywords(q, "DOC_2024") == ["research", "development", "expense", "widgets"]
    kws, hits = keyword_hits(q, "DOC_2024")
    assert [h["page"] for h in hits] == [9, 3]  # 4/4 keywords, then 3/4; the stub is ignored
    assert hits[0]["matched"] == kws


def _run(tmp_path: Path, decisions: list[str]) -> str:
    script = iter(decisions)

    def ask(prompt: str, **kw: object) -> str:
        return next(script, "q") if prompt == "decision" else str(kw.get("default", ""))

    with review_cli.console.capture() as cap:
        run_review(
            tmp_path / "candidates.jsonl",
            tmp_path / "goldset.jsonl",
            reviewer="v",
            ask=ask,
            opener=lambda p: None,
        )
    text = cap.get().translate({ord(ch): " " for ch in "│┌┐└┘─"})  # panel borders
    return " ".join(text.split())


def test_review_shows_keys_scoped_question_and_absence_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(review_cli, "render_review_crop", lambda *a: None)
    _cands(tmp_path / "candidates.jsonl")
    _parsed("DOC_2024", [_el(9, 0, "Widgets research and development expense was $5 million.")])
    out = _run(tmp_path, ["s", "s", "s"])
    assert "Keys: [a]ccept [e]dit [r]eject [s]kip [q]uit" in out
    assert (
        "In Alphabet's fiscal 2024 Form 10-K: What state law governs the corporation "
        "[per the charter]?" in out
    )
    pdf = str(Path("data/raw/DOC_2024/DOC_2024.pdf"))
    assert "filing PDF: " in out and pdf in out
    assert "keywords: research, development, expense, widgets" in out
    assert "p9 text [4/4: research, development, expense, widgets]" in out
    # the absence check is shown for unanswerable candidates only
    assert out.count("filing PDF:") == 1

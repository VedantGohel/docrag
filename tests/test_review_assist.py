"""eval-review --assist: the pre-screen's recommendation, evidence and proposed edit are shown,
the reviewer's typed key decides (Enter alone does nothing), and the goldset records the reviewer
and no recommendation or evidence (key-free; files under the isolated tmp data dir)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import docrag.eval.review_cli as review_cli
from docrag.eval.prescreen import PrescreenRecord, load_prescreen, summary_lines
from docrag.eval.review_cli import load_candidates, run_review
from docrag.schemas import CandidateRecord, GoldRecord

CANDS = [
    CandidateRecord(
        qid="c0001",
        question="What was net revenue in 2024 according to the table?",
        answer="91,854",
        answer_type="numeric",
        category="table_lookup",
        gold_doc_id="PEP_2024",
        gold_pages=[77],
    ),
    CandidateRecord(
        qid="c0002",
        question="On which page is the stock performance graph?",
        answer="22",
        answer_type="numeric",
        category="text_lookup",
        gold_doc_id="AAPL_2023",
        gold_pages=[22],
    ),
    CandidateRecord(
        qid="c0003",
        question="How many employees did the company have?",
        answer="unanswerable",
        answer_type="unanswerable",
        category="unanswerable",
        gold_doc_id="NVDA_2024",
        gold_pages=[],
    ),
]
PRESCREEN = [
    {
        "qid": "c0001",
        "recommendation": "edit",
        "reasons": ["'the table' is not specific; the value matches the 2024 column"],
        "flags": ["generic_reference"],
        "proposed_edit": {
            "question": "What was PepsiCo's total net revenue in 2024, in millions of dollars?"
        },
        "evidence": [{"page": 77, "quote": "Net Revenue $ 91,854", "where": "table, 2024 column"}],
        "checks": {"crop_viewed": True},
    },
    {
        "qid": "c0002",
        "recommendation": "reject",
        "reasons": ["asks for a page number"],
        "flags": ["page_number"],
    },
    {
        "qid": "c0003",
        "recommendation": "reject",
        "reasons": ["the answer is in the filing: 'approximately 29,600 employees'"],
        "evidence": [{"page": 12, "quote": "approximately 29,600 employees"}],
        "checks": {"pdf_search": ["employees", "headcount", "workforce"]},
    },
]


def _files(tmp_path: Path) -> tuple[Path, Path]:
    cands = tmp_path / "candidates.jsonl"
    cands.write_text("".join(c.model_dump_json() + "\n" for c in CANDS), encoding="utf-8")
    pre = tmp_path / "prescreen.jsonl"
    pre.write_text("".join(json.dumps(r) + "\n" for r in PRESCREEN), encoding="utf-8")
    return cands, pre


def _run(
    tmp_path: Path, decisions: list[str], edits: dict[str, str] | None = None
) -> tuple[str, dict[str, Any], list[GoldRecord]]:
    cands, pre = _files(tmp_path)
    script = iter(decisions)
    asked: list[tuple[str, dict[str, Any]]] = []

    def ask(prompt: str, **kw: Any) -> str:
        asked.append((prompt, kw))
        if prompt == "decision":
            assert "default" not in kw  # assist mode: no key is pre-selected
            return next(script, "q")
        return (edits or {}).get(prompt, str(kw.get("default", "")))

    with review_cli.console.capture() as cap:
        progress = run_review(
            cands,
            tmp_path / "goldset.jsonl",
            reviewer="vedant",
            ask=ask,
            opener=lambda p: None,
            assist=True,
            prescreen_path=pre,
        )
    gold = [
        GoldRecord.model_validate_json(x)
        for x in (tmp_path / "goldset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    text = cap.get().translate({ord(ch): " " for ch in "│┌┐└┘─"})
    return " ".join(text.split()), {"progress": progress, "asked": asked}, gold


@pytest.fixture(autouse=True)
def _no_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(review_cli, "render_review_crop", lambda *a: Path("crops/c.png"))


def test_assist_shows_the_recommendation_evidence_and_proposed_edit(tmp_path: Path) -> None:
    out, _, _ = _run(tmp_path, ["s", "s", "s"])
    assert "assist mode: pre-screen of 3 candidates" in out
    assert "pre-screen table_lookup: accept 0, edit 1, reject 0" in out
    assert "pre-screen recommends: EDIT" in out and "pre-screen recommends: REJECT" in out
    assert "evidence p77 (table, 2024 column): Net Revenue $ 91,854" in out
    assert (
        "proposed question: 'What was net revenue in 2024 according to the table?' -> "
        '"What was PepsiCo\'s total net revenue in 2024, in millions of dollars?"' in out
    )
    assert "flags: page_number" in out and "crop: crops" in out
    assert "filing PDF:" in out  # the absence check stays for unanswerable candidates


def test_enter_alone_does_nothing_and_the_typed_key_decides(tmp_path: Path) -> None:
    # Enter (""), then an unknown key, then "a": only "a" decides c0001
    out, res, gold = _run(tmp_path, ["", "x", "a", "r", "r"])
    assert out.count("type one of a, e, r, s, q, p (Enter alone does nothing)") == 2
    assert sum(1 for p, _ in res["asked"] if p == "decision") == 5
    statuses = {q: v["status"] for q, v in res["progress"].items()}
    assert statuses == {"c0001": "accepted", "c0002": "rejected", "c0003": "rejected"}
    (g,) = gold
    assert g.verified_by == "vedant" and g.question.endswith("according to the table?")
    # the reviewer's decision stands, not the recommendation; the progress file notes both
    entry = res["progress"]["c0001"]
    assert entry["prescreen"] == "edit" and entry["took_proposal"] is False
    assert res["progress"]["c0002"]["prescreen"] == "reject"


def test_p_takes_the_proposed_edit_and_the_goldset_has_nothing_from_the_prescreen(
    tmp_path: Path,
) -> None:
    order = [c.qid for c in load_candidates(_files(tmp_path)[0])]
    assert order == ["c0001", "c0002", "c0003"]  # no target: file order
    _, res, gold = _run(tmp_path, ["p", "r", "r"])
    (g,) = gold
    assert g.question == (
        "In PepsiCo's fiscal 2024 Form 10-K: What was PepsiCo's total net revenue in 2024, "
        "in millions of dollars?"
    )
    assert g.answer == "91,854" and g.verified_by == "vedant"
    raw = (tmp_path / "goldset.jsonl").read_text(encoding="utf-8")
    assert "prescreen" not in raw and "recommend" not in raw and "evidence" not in raw
    entry = res["progress"]["c0001"]
    assert entry["status"] == "edited" and entry["took_proposal"] is True
    # "p" is offered only where there is a proposed edit
    keys = [kw["choices"] for p, kw in res["asked"] if p == "decision"]
    assert "p" in keys[0] and "p" not in keys[1]


def test_e_starts_from_the_proposal_and_enter_keeps_each_field(tmp_path: Path) -> None:
    _, res, gold = _run(tmp_path, ["e", "r", "r"], edits={"answer": "91854"})
    (g,) = gold
    assert g.question.endswith(
        "What was PepsiCo's total net revenue in 2024, in millions of dollars?"
    )
    assert g.answer == "91854" and g.verified_by == "vedant"
    q_prompt = next(kw for p, kw in res["asked"] if p == "question")
    assert q_prompt["default"].startswith("What was PepsiCo's")


def test_assist_needs_the_prescreen_and_validates_it(tmp_path: Path) -> None:
    cands, pre = _files(tmp_path)
    with pytest.raises(FileNotFoundError, match="--assist needs the pre-screen"):
        run_review(
            cands, tmp_path / "g.jsonl", assist=True, prescreen_path=tmp_path / "missing.jsonl"
        )
    recs = load_prescreen(pre)
    assert set(recs) == {"c0001", "c0002", "c0003"}
    assert summary_lines(CANDS, recs)[1] == "table_lookup: accept 0, edit 1, reject 0"
    with pytest.raises(ValueError, match="needs a proposed_edit"):
        PrescreenRecord(qid="x", recommendation="edit")
    with pytest.raises(ValueError, match="unknown fields"):
        PrescreenRecord(qid="x", recommendation="edit", proposed_edit={"verified_by": "me"})
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"qid": "x", "recommendation": "maybe"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl line 1"):
        load_prescreen(bad)

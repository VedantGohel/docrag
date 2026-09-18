"""Candidate generation (stub generator) and the review CLI (scripted decisions)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from docrag.config import DEFAULT_BASE_CONFIG, get_settings, load_config
from docrag.eval.generate_candidates import (
    classify_pages,
    generate_candidates,
    plan_counts,
    sample_pages,
)
from docrag.eval.review_cli import load_candidates, run_review
from docrag.ingest.render import page_image_path
from docrag.schemas import GoldRecord, ParsedDocument


def _fake_page_images(parsed: ParsedDocument, dpi: int) -> None:
    for pg in parsed.pages:
        p = page_image_path(parsed.doc.doc_id, pg.page, dpi)
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (340, 440), (255, 255, 255)).save(p)


def test_plan_counts_matches_target_mix() -> None:
    counts = plan_counts(260)
    assert sum(counts.values()) == 260
    assert (
        counts["table_lookup"] == 65
        and counts["chart_reading"] == 65
        and counts["unanswerable"] == 13
    )


def test_classify_and_sample_pages(parsed_doc: ParsedDocument) -> None:
    pages = classify_pages([parsed_doc], min_figure_area_px=1000)
    kinds = {(p.page, p.kind) for p in pages}
    assert (1, "table") in kinds and (2, "figure") in kinds
    plan = sample_pages(pages, {"table_lookup": 2, "chart_reading": 2}, seed=1)
    assert [c for c, _ in plan] == ["table_lookup", "chart_reading"]
    assert plan[0][1].page == 1 and plan[1][1].page == 2


def test_generate_candidates_with_stub_generator(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.dpi": 72})
    _fake_page_images(parsed_doc, 72)
    out = tmp_path / "candidates.jsonl"
    recs = generate_candidates(
        cfg, n_candidates=6, out_path=out, stub=True, parsed_docs=[parsed_doc]
    )
    assert recs, "stub generator produced no candidates"
    assert out.exists() and out.with_suffix(".summary.json").exists()
    loaded = load_candidates(out)
    assert [r.qid for r in loaded] == [r.qid for r in recs]
    assert all(r.status == "proposed" and r.gold_doc_id == "TEST_2024" for r in loaded)
    assert all(r.crop_path for r in loaded)


def test_circular_eval_rejected(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"eval.question_generator": "answerer"})
    with pytest.raises(ValueError, match="Circular eval"):
        generate_candidates(
            cfg, n_candidates=2, out_path=tmp_path / "c.jsonl", stub=True, parsed_docs=[parsed_doc]
        )


def _clone_doc(parsed: ParsedDocument, doc_id: str) -> ParsedDocument:
    data = parsed.model_dump(mode="json")
    text = json.dumps(data).replace(parsed.doc.doc_id, doc_id)
    return ParsedDocument.model_validate_json(text)


def test_review_cli_scripted_and_resumable(parsed_doc: ParsedDocument, tmp_path: Path) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.dpi": 72})
    docs = [parsed_doc, _clone_doc(parsed_doc, "TESTB_2024")]
    for d in docs:
        _fake_page_images(d, 72)
    cand = tmp_path / "candidates.jsonl"
    recs = generate_candidates(cfg, n_candidates=8, out_path=cand, stub=True, parsed_docs=docs)
    assert len(recs) >= 3
    gold = tmp_path / "goldset.jsonl"
    opened: list[Path] = []

    # First session: accept, edit (answer -> 42), reject, then quit.
    script = iter(["a", "e", "q"])
    edit_answers = {"answer": "42", "answer_type": "numeric", "tolerance": "0.05"}

    def ask(prompt: str, **kw: object) -> str:
        if prompt == "decision":
            return next(script)
        for key in sorted(edit_answers, key=len, reverse=True):
            if prompt.startswith(key):
                return edit_answers[key]
        return str(kw.get("default", ""))

    progress = run_review(cand, gold, reviewer="tester", ask=ask, opener=opened.append, dpi=72)
    assert len(opened) == 3
    assert progress[recs[0].qid]["status"] == "accepted"
    assert progress[recs[1].qid]["status"] == "edited"
    assert recs[2].qid not in progress  # quit before deciding
    rows = [
        GoldRecord.model_validate_json(line)
        for line in gold.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r.qid for r in rows] == [recs[0].qid, recs[1].qid]
    assert rows[1].answer == "42" and rows[1].answer_type == "numeric" and rows[1].tolerance == 0.05
    assert all(r.verified_by == "tester" for r in rows)
    progress_file = get_settings().eval_dir / "review_progress.json"
    assert progress_file.exists()

    # Second session resumes at the third candidate.
    script2 = iter(["r"] + ["s"] * 10)
    progress2 = run_review(
        cand,
        gold,
        reviewer="tester",
        ask=lambda p, **kw: next(script2) if p == "decision" else "",
        opener=opened.append,
        dpi=72,
    )
    assert progress2[recs[2].qid]["status"] == "rejected"
    rows2 = gold.read_text(encoding="utf-8").splitlines()
    assert len([r for r in rows2 if r.strip()]) == 2
    assert (
        json.loads(progress_file.read_text(encoding="utf-8"))[recs[0].qid]["status"] == "accepted"
    )

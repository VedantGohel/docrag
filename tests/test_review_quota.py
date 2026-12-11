"""eval-review --target: the review fills per-category quotas (the target split by the planned
mix) instead of walking candidates.jsonl, which is grouped by category, in file order."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

import docrag.eval.review_cli as review_cli
from docrag.eval.generate_candidates import TARGET_MIX, plan_counts
from docrag.eval.review_cli import next_for_quota, run_review, verified_by_category
from docrag.schemas import CandidateRecord, GoldRecord


def _candidates(path: Path, per_category: dict[str, int]) -> list[CandidateRecord]:
    """Candidates grouped by category, as eval-candidates writes them."""
    out: list[CandidateRecord] = []
    for cat, n in per_category.items():
        for _ in range(n):
            out.append(
                CandidateRecord(
                    qid=f"c{len(out) + 1:04d}",
                    question=f"question {len(out) + 1} ({cat})?",
                    answer="unanswerable" if cat == "unanswerable" else "1",
                    answer_type="unanswerable" if cat == "unanswerable" else "string",
                    category=cat,  # type: ignore[arg-type]
                    gold_doc_id="DOC_2024",
                )
            )
    path.write_text("".join(c.model_dump_json() + "\n" for c in out), encoding="utf-8")
    return out


def _review(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    decisions: list[str],
    target: int,
    edit_category: str | None = None,
) -> tuple[dict, list[CandidateRecord]]:
    shown: list[CandidateRecord] = []
    monkeypatch.setattr(review_cli, "_show", lambda c, *a: shown.append(c))
    script = iter(decisions)

    def ask(prompt: str, **kw: object) -> str:
        if prompt == "decision":
            return next(script, "q")
        if prompt == "category" and edit_category:
            return edit_category
        return str(kw.get("default", ""))

    progress = run_review(
        tmp_path / "candidates.jsonl",
        tmp_path / "goldset.jsonl",
        reviewer="vedant",
        ask=ask,
        opener=lambda p: None,
        target=target,
    )
    return progress, shown


FULL = {"text_lookup": 52, "table_lookup": 64, "chart_reading": 65, "multi_hop": 39,
        "numeric_computation": 26, "unanswerable": 13}  # fmt: skip


def test_quotas_split_the_target_by_the_planned_mix() -> None:
    q = plan_counts(150)
    assert sum(q.values()) == 150 and list(q) == list(TARGET_MIX)
    assert q == {"text_lookup": 30, "table_lookup": 37, "chart_reading": 38, "multi_hop": 22,
                 "numeric_computation": 15, "unanswerable": 8}  # fmt: skip


def test_accepting_everything_gives_the_planned_mix_and_stops_at_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", FULL)
    progress, shown = _review(tmp_path, monkeypatch, ["a"] * 400, target=150)
    assert len(shown) == 150  # stopped at the target, 109 candidates never shown
    assert verified_by_category(cands, progress) == Counter(plan_counts(150))
    # interleaved: the first six shown cover every category, not 52 text questions in a row
    assert {c.category for c in shown[:6]} == set(TARGET_MIX)
    gold = [
        GoldRecord.model_validate_json(line)
        for line in (tmp_path / "goldset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(gold) == 150 and {g.verified_by for g in gold} == {"vedant"}


def test_rejected_and_skipped_do_not_count_and_a_session_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", FULL)
    # session 1: reject the first, skip the second, accept eight, quit
    progress, shown = _review(tmp_path, monkeypatch, ["r", "s"] + ["a"] * 8 + ["q"], target=20)
    assert progress[shown[0].qid]["status"] == "rejected"
    assert progress[shown[1].qid]["status"] == "skipped"
    assert len({c.qid for c in shown}) == len(shown)  # nothing shown twice in a session
    assert sum(verified_by_category(cands, progress).values()) == 8
    # session 2 continues the same quotas; the skipped one is offered again
    progress, shown2 = _review(tmp_path, monkeypatch, ["a"] * 40, target=20)
    assert verified_by_category(cands, progress) == Counter(plan_counts(20))
    assert shown[1].qid in {c.qid for c in shown2}
    assert shown[0].qid not in {c.qid for c in shown2}  # rejected stays rejected


def test_an_edit_counts_for_the_category_it_was_edited_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", FULL)
    progress, shown = _review(
        tmp_path, monkeypatch, ["e", "q"], target=20, edit_category="multi_hop"
    )
    assert shown[0].category == "text_lookup"
    assert verified_by_category(cands, progress) == Counter({"multi_hop": 1})


def test_a_category_that_runs_out_is_filled_by_the_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    few = {**FULL, "unanswerable": 1, "numeric_computation": 2}
    cands = _candidates(tmp_path / "candidates.jsonl", few)
    progress, _ = _review(tmp_path, monkeypatch, ["a"] * 200, target=150)
    v = verified_by_category(cands, progress)
    assert sum(v.values()) == 150
    assert v["unanswerable"] == 1 and v["numeric_computation"] == 2
    assert next_for_quota(cands, progress, plan_counts(150), set()) is None


def test_without_a_target_the_order_is_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", {"text_lookup": 3, "multi_hop": 2})
    shown: list[CandidateRecord] = []
    monkeypatch.setattr(review_cli, "_show", lambda c, *a: shown.append(c))
    script = iter(["a"] * 5)
    run_review(
        tmp_path / "candidates.jsonl",
        tmp_path / "goldset.jsonl",
        ask=lambda p, **kw: next(script),
        opener=lambda p: None,
    )
    assert [c.qid for c in shown] == [c.qid for c in cands]

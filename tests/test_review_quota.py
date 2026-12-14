"""eval-review --target: the review fills per-category quotas (the target split by the planned
mix) instead of walking candidates.jsonl, which is grouped by category, in file order."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

import docrag.eval.review_cli as review_cli
from docrag.config import get_settings
from docrag.eval.generate_candidates import TARGET_MIX, plan_counts
from docrag.eval.review_cli import (
    effective_quotas,
    next_for_quota,
    run_review,
    verified_by_category,
)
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
    seed: int = 42,
) -> tuple[dict, list[CandidateRecord], str]:
    shown: list[CandidateRecord] = []
    monkeypatch.setattr(review_cli, "_show", lambda c, *a: shown.append(c))
    script = iter(decisions)

    def ask(prompt: str, **kw: object) -> str:
        if prompt == "decision":
            return next(script, "q")
        if prompt == "category" and edit_category:
            return edit_category
        return str(kw.get("default", ""))

    with review_cli.console.capture() as cap:
        progress = run_review(
            tmp_path / "candidates.jsonl",
            tmp_path / "goldset.jsonl",
            reviewer="vedant",
            ask=ask,
            opener=lambda p: None,
            target=target,
            seed=seed,
        )
    return progress, shown, " ".join(cap.get().split())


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
    progress, shown, out = _review(tmp_path, monkeypatch, ["a"] * 400, target=150)
    assert len(shown) == 150  # never more than the target; 109 candidates never shown
    assert verified_by_category(cands, progress) == Counter(plan_counts(150))
    assert "shortfall" not in out
    # per-category progress after every decision
    assert out.count("verified ") >= 150
    assert "verified 150/150: text_lookup 30/30, table_lookup 37/37, chart_reading 38/38" in out
    gold = [
        GoldRecord.model_validate_json(line)
        for line in (tmp_path / "goldset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(gold) == 150 and {g.verified_by for g in gold} == {"vedant"}


def test_categories_are_interleaved_at_random_seeded_never_in_file_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", FULL)
    file_pos = {c.qid: i for i, c in enumerate(cands)}

    def order(seed: int, sub: str) -> list[str]:
        d = tmp_path / sub
        d.mkdir()
        monkeypatch.setenv("DOCRAG_DATA_DIR", str(d))  # fresh progress file per run
        get_settings.cache_clear()
        (d / "candidates.jsonl").write_bytes((tmp_path / "candidates.jsonl").read_bytes())
        _, shown, _ = _review(d, monkeypatch, ["a"] * 60, target=150, seed=seed)
        return [c.qid for c in shown]

    a, b, c = order(42, "a"), order(42, "b"), order(7, "c")
    assert a == b  # reproducible
    assert a != c  # the seed matters
    first = [next(x for x in cands if x.qid == q).category for q in a[:20]]
    assert len(set(first)) >= 4  # interleaved, not 20 text questions in a row
    assert len({first[i] for i in range(1, 20) if first[i] != first[i - 1]}) >= 3
    # within a category, not file order
    text = [q for q in a if next(x for x in cands if x.qid == q).category == "text_lookup"]
    assert [file_pos[q] for q in text] != sorted(file_pos[q] for q in text)


def test_a_resumed_review_continues_as_an_uninterrupted_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def run(sub: str, sessions: list[int]) -> list[str]:
        d = tmp_path / sub
        d.mkdir()
        monkeypatch.setenv("DOCRAG_DATA_DIR", str(d))
        get_settings.cache_clear()
        _candidates(d / "candidates.jsonl", FULL)
        seen: list[str] = []
        for n in sessions:
            _, shown, _ = _review(d, monkeypatch, ["a"] * n + ["q"], target=150)
            seen += [c.qid for c in shown[:n]]
        return seen

    assert run("whole", [60]) == run("split", [25, 10, 25])


def test_rejected_and_skipped_do_not_count_and_a_session_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", FULL)
    # session 1: reject the first, skip the second, accept eight, quit
    progress, shown, _ = _review(tmp_path, monkeypatch, ["r", "s"] + ["a"] * 8 + ["q"], target=20)
    assert progress[shown[0].qid]["status"] == "rejected"
    assert progress[shown[1].qid]["status"] == "skipped"
    assert len({c.qid for c in shown}) == len(shown)  # nothing shown twice in a session
    assert sum(verified_by_category(cands, progress).values()) == 8
    # session 2 continues the same quotas; the skipped one can come back, the rejected never
    progress, shown2, _ = _review(tmp_path, monkeypatch, ["a"] * 40, target=20)
    assert verified_by_category(cands, progress) == Counter(plan_counts(20))
    assert shown[0].qid not in {c.qid for c in shown2}


def test_an_edit_counts_for_the_category_it_was_edited_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cands = _candidates(tmp_path / "candidates.jsonl", FULL)
    progress, shown, _ = _review(
        tmp_path, monkeypatch, ["e", "q"], target=20, edit_category="multi_hop"
    )
    assert verified_by_category(cands, progress) == Counter({"multi_hop": 1})
    assert shown[0].qid in progress and progress[shown[0].qid]["status"] == "edited"


def test_shortfall_slots_go_to_the_others_in_proportion_to_their_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    few = {**FULL, "unanswerable": 1, "numeric_computation": 2}
    cands = _candidates(tmp_path / "candidates.jsonl", few)
    progress, shown, out = _review(tmp_path, monkeypatch, ["a"] * 300, target=150)
    v = verified_by_category(cands, progress)
    assert len(shown) == 150 and sum(v.values()) == 150  # never more than the target
    # 13 + 7 = 20 slots over text/table/chart/multi-hop by 30/37/38/22 (largest remainder)
    assert v == Counter({"text_lookup": 35, "table_lookup": 43, "chart_reading": 44,
                         "multi_hop": 25, "numeric_computation": 2, "unanswerable": 1})  # fmt: skip
    assert "shortfall: numeric_computation ran out at 2/15" in out
    assert "unanswerable ran out at 1/8" in out
    assert "text_lookup +5, table_lookup +6, chart_reading +6, multi_hop +3" in out
    assert next_for_quota(cands, progress, plan_counts(150), set()) is None


def test_the_shortfall_rule_alone() -> None:
    cands = [
        CandidateRecord(qid=f"c{i}", question="q?", answer="1", answer_type="string",
                        category=cat, gold_doc_id="D")  # type: ignore[arg-type]
        for i, cat in enumerate(["text_lookup"] * 40 + ["table_lookup"] * 40 + ["unanswerable"])
    ]  # fmt: skip
    quotas = {"text_lookup": 10, "table_lookup": 10, "unanswerable": 4}
    progress = {"c80": {"status": "rejected"}}  # the only unanswerable candidate
    eff, short = effective_quotas(cands, progress, quotas)
    assert short == {"unanswerable": 4} and eff == {
        "text_lookup": 12, "table_lookup": 12, "unanswerable": 0}  # fmt: skip
    assert sum(eff.values()) == 24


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


def test_assist_draws_a_candidate_for_the_category_its_proposal_lands_in(tmp_path: Path) -> None:
    """--assist: a chart candidate the pre-screen moves to table_lookup counts there once
    verified, so it is not offered while table_lookup is at its quota; without the pre-screen
    the category it was generated in decides."""
    cands = _candidates(tmp_path / "c.jsonl", {"table_lookup": 2, "chart_reading": 3})
    quotas = {"table_lookup": 1, "chart_reading": 2}
    expected = {"c0003": "table_lookup"}  # proposed edit: chart_reading -> table_lookup

    def offered(exp: dict[str, str] | None) -> list[str]:
        progress: dict = {"c0001": {"status": "accepted", "record": {}}}  # table_lookup full
        seen: set[str] = set()
        out: list[str] = []
        while (c := next_for_quota(cands, progress, quotas, seen, 42, exp)) is not None:
            seen.add(c.qid)
            out.append(c.qid)
            progress[c.qid] = {"status": "accepted", "record": {}}
        return out

    assert sorted(offered(expected)) == ["c0004", "c0005"]  # c0003 would overfill table_lookup
    assert set(offered(None)) <= {"c0003", "c0004", "c0005"} and len(offered(None)) == 2
    # its undecided count belongs to table_lookup: chart_reading runs out without it
    _, short = effective_quotas(cands, {}, {"table_lookup": 1, "chart_reading": 3}, expected)
    assert short == {}
    eff2, short2 = effective_quotas(
        cands,
        {"c0004": {"status": "rejected"}, "c0005": {"status": "rejected"}},
        {"table_lookup": 1, "chart_reading": 3},
        expected,
    )
    assert short2 == {"chart_reading": 3} and eff2["table_lookup"] == 4  # c0003 counts as table

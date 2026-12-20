"""Citation verification and the stub LLM client (caching + spend accounting)."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from docrag.config import LLMModelConfig
from docrag.generate.citations import extract_inline_citations, verify_citations
from docrag.generate.llm import LLMClient, Message, get_llm, parse_json_response
from docrag.schemas import Answer, RetrievedItem
from docrag.utils.cache import ContentCache
from docrag.utils.cost import SpendTracker


def _item(cid: str, els: list[str]) -> RetrievedItem:
    return RetrievedItem(
        chunk_id=cid,
        doc_id="AAPL_2024",
        score=1.0,
        rank=1,
        source="dense",
        element_ids=els,
        pages=[1],
    )


def test_verify_citations_flags_ungrounded_without_dropping() -> None:
    shown = [
        _item("c1", ["AAPL_2024:p1:table0", "AAPL_2024:p1:text1"]),
        _item("c2", ["AAPL_2024:p2:figure0"]),
    ]
    ans = Answer(
        answer="x", citations=["AAPL_2024:p1:table0", "AAPL_2024:p9:text3", "AAPL_2024:p1:table0"]
    )
    rep = verify_citations(ans, shown, gold_elements=["AAPL_2024:p1:table0"])
    assert rep.cited == ["AAPL_2024:p1:table0", "AAPL_2024:p9:text3"]  # deduped, order kept
    assert rep.grounded == ["AAPL_2024:p1:table0"]
    assert rep.ungrounded == ["AAPL_2024:p9:text3"]
    assert rep.gold_hit == ["AAPL_2024:p1:table0"]
    assert rep.precision == pytest.approx(0.5)
    assert ans.citations[1] == "AAPL_2024:p9:text3"  # never silently dropped


def test_verify_citations_falls_back_to_inline_ids() -> None:
    shown = [_item("c1", ["MSFT_2023:p4:text2"])]
    ans = Answer(answer="Revenue grew 7% [MSFT_2023:p4:text2] as noted.", citations=[])
    rep = verify_citations(ans, shown)
    assert rep.grounded == ["MSFT_2023:p4:text2"] and rep.precision == 1.0
    assert verify_citations(Answer(answer="no ids", citations=[]), shown).precision is None


def test_verify_citations_reads_ids_out_of_copied_tags() -> None:
    # D69: Session D's demo answer cited "element_id=AAPL_2024:p38:table0" (the whole context
    # tag) and the page showed it as ungrounded
    shown = [
        _item("c1", ["AAPL_2024:p38:table0"]),
        _item("c2", ["AAPL_2024:p40:text1", "AAPL_2024:p40:text2"]),
    ]
    ans = Answer(
        answer="$391,035",
        citations=[
            "element_id=AAPL_2024:p38:table0",
            "[element_ids=AAPL_2024:p40:text1; AAPL_2024:p40:text2]",
            " AAPL_2024:p38:table0 ",
            "element_id=AAPL_2024:p99:text0",
            "the income statement",
        ],
    )
    rep = verify_citations(ans, shown)
    assert rep.cited == [
        "AAPL_2024:p38:table0",
        "AAPL_2024:p40:text1",
        "AAPL_2024:p40:text2",
        "AAPL_2024:p99:text0",
        "the income statement",
    ]
    assert rep.grounded == ["AAPL_2024:p38:table0", "AAPL_2024:p40:text1", "AAPL_2024:p40:text2"]
    # an id that was not shown, and a string naming no id, stay ungrounded and are kept
    assert rep.ungrounded == ["AAPL_2024:p99:text0", "the income statement"]
    assert ans.citations[0] == "element_id=AAPL_2024:p38:table0"  # the answer is not rewritten


def test_a_shown_id_outside_the_pattern_still_matches_exactly() -> None:
    shown = {"brk-b_2024:p3:text1"}
    rep = verify_citations(Answer(answer="x", citations=["brk-b_2024:p3:text1"]), shown)
    assert rep.grounded == ["brk-b_2024:p3:text1"] and rep.ungrounded == []


def test_extract_inline_citations() -> None:
    assert extract_inline_citations(
        "see PG_2025:p12:table3 and PG_2025:p12:table3, PG_2025:p13:figure0"
    ) == ["PG_2025:p12:table3", "PG_2025:p13:figure0"]


def test_parse_json_response_tolerates_fences_and_prose() -> None:
    assert parse_json_response('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_response('Sure: {"a": [1, 2]} done') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        parse_json_response("nothing here")


class Out(BaseModel):
    answer: str
    citations: list[str]
    refused: bool


def test_stub_client_caches_and_tracks_spend(tmp_path) -> None:  # type: ignore[no-untyped-def]
    cfg = LLMModelConfig(
        provider="stub",
        model="stub-1",
        family="stub",
        input_price_per_m=1.0,
        output_price_per_m=1.0,
    )
    tracker = SpendTracker(ledger_dir=tmp_path / "spend", ceiling_usd=1.0)
    cache = ContentCache(directory=tmp_path / "cache")
    client = LLMClient(cfg, cache=cache, tracker=tracker)
    ctx = "[element_id=AAPL_2024:p3:table1] (doc AAPL_2024, page 3, table)\nNet sales were $391,035 million.\n"
    r1 = client.complete([Message.user(ctx)], system="sys", schema=Out, namespace="t")
    assert isinstance(r1.parsed, Out)
    assert r1.parsed.citations == ["AAPL_2024:p3:table1"]
    assert "391,035" in r1.parsed.answer
    assert not r1.cached and tracker.total_calls == 1
    r2 = client.complete([Message.user(ctx)], system="sys", schema=Out, namespace="t")
    # A cache hit makes no call and spends nothing; it replays the original call's usage so
    # per-query tokens / cost / latency survive runs resumed from the cache.
    spent = tracker.total_usd
    assert r2.cached and tracker.total_calls == 1 and tracker.total_usd == spent
    assert r2.usage.cached and r2.usage.cost_usd == r1.usage.cost_usd > 0
    assert (r2.usage.input_tokens, r2.usage.output_tokens) == (
        r1.usage.input_tokens,
        r1.usage.output_tokens,
    )
    r3 = client.complete([Message.user(ctx + "x")], system="sys", schema=Out, namespace="t")
    assert not r3.cached and tracker.total_calls == 2
    assert cache.stats.hits == 1 and cache.stats.misses == 2


def test_get_llm_stub_override_zeroes_prices() -> None:
    cfg = LLMModelConfig(
        provider="anthropic",
        model="claude-x",
        family="anthropic",
        input_price_per_m=5.0,
        output_price_per_m=25.0,
    )
    c = get_llm(cfg, stub=True)
    assert c.cfg.provider == "stub" and c.cfg.input_price_per_m == 0.0

"""Mojibake repair (UTF-8 rendered as Windows-1252) and its place in the ingest path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from docrag.config import DEFAULT_BASE_CONFIG, load_config
from docrag.ingest.pipeline import ingest_corpus, layout_path, load_parsed
from docrag.ingest.textrepair import repair_mojibake, repair_parsed
from docrag.schemas import ElementType, ParsedDocument
from tests.test_resume import _layout_corpus

UNDEFINED = (0x81, 0x8D, 0x8F, 0x90, 0x9D)
# Characters that occur in the filings, by code point (kept out of the source as literals).
APOSTROPHE, LQUOTE, RQUOTE = chr(0x2019), chr(0x201C), chr(0x201D)
EM_DASH, EN_DASH, BULLET, NBSP = chr(0x2014), chr(0x2013), chr(0x2022), chr(0xA0)
TRADEMARK, REGISTERED, SECTION, EURO = chr(0x2122), chr(0xAE), chr(0xA7), chr(0x20AC)
BOX, BOX_X, GE, E_ACUTE, A_CIRC = chr(0x2610), chr(0x2612), chr(0x2265), chr(0xE9), chr(0xE2)
A_CIRC_CAP = chr(0xC2)


def moji(text: str) -> str:
    """What Chromium shows when UTF-8 ``text`` is rendered as Windows-1252."""
    return "".join(
        chr(b) if b in UNDEFINED else bytes([b]).decode("cp1252") for b in text.encode("utf-8")
    )


@pytest.mark.parametrize(
    "original",
    [
        f"The Company{APOSTROPHE}s net sales",
        f"See the definitions of {LQUOTE}large accelerated filer,{RQUOTE} and others",
        f"0.000% Notes due 2025 {EM_DASH} The Nasdaq Stock Market; 2019{EN_DASH}2023",
        f"{BULLET} Keytruda{REGISTERED} and Gardasil{TRADEMARK}; {SECTION} 404(b); {EURO}14.2 billion",
        f"Yes {BOX_X} No {BOX}; ratio {GE} 1.5; R{E_ACUTE}sum{E_ACUTE}",
    ],
)
def test_strict_round_trip(original: str) -> None:
    damaged = moji(original)
    assert (damaged != original and A_CIRC in damaged) or A_CIRC_CAP in damaged
    assert repair_mojibake(damaged) == original


def test_clean_text_is_returned_unchanged() -> None:
    for text in (
        "",
        "plain ascii, $391,035 million",
        f"Nestl{E_ACUTE} S.A. and Wal-Mart de M{E_ACUTE}xico",
        f"Ag{chr(0xEA)}ncia Nacional de Vigil{A_CIRC}ncia Sanit{chr(0xE1)}ria",
        f"caf{E_ACUTE} {EURO} 5 na{chr(0xEF)}ve",  # an accent followed by space and a euro sign
        f"S{chr(0xC3)}O PAULO",
        f"{A_CIRC_CAP}ge d'or",  # a real capital A-circumflex starts a word
        f"already fine: {APOSTROPHE}{EM_DASH}{RQUOTE}",
    ):
        assert repair_mojibake(text) is text


def test_non_breaking_space_after_whitespace_normalisation() -> None:
    # The parser had already turned the NBSP half of the pair into a plain space.
    assert repair_mojibake(f"Rule{A_CIRC_CAP} 12b-2") == f"Rule{NBSP}12b-2"
    assert repair_mojibake(f"policies and procedures that:{A_CIRC_CAP}") == (
        "policies and procedures that: "
    )
    assert repair_mojibake(f"{A_CIRC_CAP} {A_CIRC_CAP} {A_CIRC_CAP} ").strip(NBSP + " ") == ""


def test_forms_altered_by_pdf_text_extraction() -> None:
    lead = A_CIRC + EURO
    assert (
        repair_mojibake(f"Notes due 2025 | {lead}' | Nasdaq")
        == f"Notes due 2025 | {EM_DASH} | Nasdaq"
    )
    assert repair_mojibake(f"growth company{lead} in Rule") == f"growth company{RQUOTE} in Rule"
    assert repair_mojibake(f"Services and Solutions.{lead}") == f"Services and Solutions.{RQUOTE}"
    tilde = chr(0x02DC)
    assert repair_mojibake(f"{A_CIRC}{tilde}' ANNUAL REPORT") == f"{BOX_X} ANNUAL REPORT"
    assert repair_mojibake(f"Yes {A_CIRC}{tilde} No") == f"Yes {BOX} No"
    assert repair_mojibake(f"pay {A_CIRC},{chr(0xAC)}14.2 billion") == f"pay {EURO}14.2 billion"
    assert repair_mojibake(f"Vision Pro{A_CIRC}'{chr(0xA2)} is") == f"Vision Pro{TRADEMARK} is"
    assert repair_mojibake(f"{A_CIRC}-{chr(0xA6)} amounts paid") == f"{chr(0x25E6)} amounts paid"
    assert repair_mojibake(f"M{A_CIRC}{chr(0x02C6)}'M") == f"M{chr(0x2212)}M"
    assert repair_mojibake(f"NOTE 6 {chr(0x80)}' INVENTORIES") == f"NOTE 6 {EM_DASH} INVENTORIES"
    assert repair_mojibake(f"stray{chr(0x90)} control") == "stray control"


def _damage(parsed: ParsedDocument) -> ParsedDocument:
    """Give the fixture document the kinds of damage found in the real filings."""
    item7 = moji(f"Item 7. Management{APOSTROPHE}s Discussion")
    junk = f"{A_CIRC_CAP} {A_CIRC_CAP} {A_CIRC_CAP} {A_CIRC_CAP}"
    for el in parsed.elements:
        if el.section_path and el.section_path[0].startswith("Item 7"):
            el.section_path = [item7, junk]
    heading, text, table = parsed.elements[0], parsed.elements[1], parsed.elements[2]
    heading.text = item7
    text.text = moji(f"The Company{APOSTROPHE}s net sales increased 8%{NBSP}{EM_DASH} a record.")
    table.caption_text = moji(f"Revenue {LQUOTE}by segment{RQUOTE}")
    table.table_markdown = moji(f"| Segment | 2024 |\n|---|---|\n| Cloud{TRADEMARK} | 1,200 |")
    table.table_html = moji(f"<table><tr><td>Cloud{TRADEMARK}</td><td>1,200</td></tr></table>")
    parsed.elements[3].text = junk  # an element made only of garbled spaces
    return parsed


def test_repair_parsed_fixes_every_text_field_and_keeps_ids(parsed_doc: ParsedDocument) -> None:
    doc = _damage(parsed_doc)
    ids_before = [e.element_id for e in doc.elements]
    changed = repair_parsed(doc)
    assert [e.element_id for e in doc.elements] == ids_before  # nothing added or removed
    assert changed == 4  # heading, text, table and the junk element (+ their section paths)
    heading, text, table, junk = doc.elements[:4]
    item7 = f"Item 7. Management{APOSTROPHE}s Discussion"
    assert heading.text == item7
    assert text.text == f"The Company{APOSTROPHE}s net sales increased 8% {EM_DASH} a record."
    assert table.caption_text == f"Revenue {LQUOTE}by segment{RQUOTE}"
    assert f"| Cloud{TRADEMARK} | 1,200 |" in (table.table_markdown or "")
    assert table.table_markdown.count("\n") == 2  # table rows survive whitespace cleanup
    assert f"<td>Cloud{TRADEMARK}</td>" in (table.table_html or "")
    assert junk.text == ""  # kept as an element, but empty: chunking ignores it
    assert all(e.section_path == [item7] for e in doc.elements[:4])  # junk heading dropped
    assert repair_parsed(doc) == 0  # idempotent
    untouched = doc.elements[4]
    assert (
        untouched.type == ElementType.HEADING and untouched.text == "Item 8. Financial Statements"
    )


def test_ingest_repairs_in_memory_and_never_rewrites_the_layout_cache(
    parsed_doc: ParsedDocument, tmp_path: Path
) -> None:
    layout_cfg = _layout_corpus(parsed_doc, tmp_path)
    cfg = load_config(  # the repair on, as before the v3 re-parse (off by default since then)
        DEFAULT_BASE_CONFIG,
        inline={
            "corpus.manifest": layout_cfg.corpus.manifest,
            "ingest.dpi": 72,
            "ingest.repair_mojibake": True,
        },
    )
    path = layout_path(cfg, "DOCA_2024")
    damaged = _damage(ParsedDocument.model_validate_json(path.read_text(encoding="utf-8")))
    path.write_text(json.dumps(damaged.model_dump(mode="json")), encoding="utf-8")
    layout_bytes = {p.name: p.read_bytes() for p in path.parent.glob("*.json")}

    ingest_corpus(cfg, stub=True)
    assert {p.name: p.read_bytes() for p in path.parent.glob("*.json")} == layout_bytes
    fixed = load_parsed(cfg, "DOCA_2024", stub=True)
    assert fixed.elements[1].text.startswith(f"The Company{APOSTROPHE}s net sales")
    assert A_CIRC not in json.dumps(fixed.model_dump(mode="json"), ensure_ascii=False)
    assert len(fixed.elements) == len(damaged.elements)
    # enrichment ran on the repaired text (the stub echoes the prompt it was given)
    summary = fixed.elements[2].table_summary or ""
    assert f"Management{APOSTROPHE}s Discussion" in summary and A_CIRC not in summary

    off = load_config(
        DEFAULT_BASE_CONFIG,
        inline={
            "corpus.manifest": cfg.corpus.manifest,
            "ingest.dpi": 72,
            "ingest.repair_mojibake": False,
        },
    )
    assert off.layout_signature() == cfg.layout_signature()  # same cached layout parse
    assert off.parse_signature() != cfg.parse_signature()  # different enrichment output
    ingest_corpus(off, stub=True)
    assert A_CIRC in load_parsed(off, "DOCA_2024", stub=True).elements[1].text

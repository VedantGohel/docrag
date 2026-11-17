"""Repair of mojibake in parsed text (UTF-8 bytes that were rendered as Windows-1252).

Found by the pipeline A smoke test: 54 of the 60 filings were printed to PDF by Chromium as
Windows-1252 although the local HTML was UTF-8 (the acquisition bug is fixed in
``acquire.localise_html``, but only re-acquired filings benefit). Their text therefore reads
"Company" + U+00E2 U+20AC U+2122 + "s" for "Company's", U+00C2 for a non-breaking space, and so
on.

The damage is reversible. Two passes:

1. strict: each run of characters that, mapped back to Windows-1252 bytes, forms a valid UTF-8
   multi-byte sequence is replaced by the character it encodes;
2. a short table of sequences that the PDF text extraction altered after the damage was done
   (it turns curly quotes into ASCII quotes and drops C1 control characters), so they no longer
   round-trip byte for byte.

Anything else is left untouched: text without mojibake comes back as the same object.

The repair runs when the cached layout parse is loaded for enrichment
(``ingest.repair_mojibake``, part of the parse signature), never on the layout cache itself.
It cannot fix the rendered page images, which show the same garbled characters until the
filings are re-acquired and re-parsed.
"""

from __future__ import annotations

import re

from docrag.ingest.layout import clean_text
from docrag.schemas import ParsedDocument

# Windows-1252 as browsers decode it: the five bytes the code page leaves undefined map to the
# C1 control characters of the same value.
_UNDEFINED = (0x81, 0x8D, 0x8F, 0x90, 0x9D)

# A UTF-8 lead byte seen as a Latin-1 letter (U+00C2..U+00F4).
_LEAD_FIRST, _LEAD_LAST = "\u00c2", "\u00f4"
# Cheap test for "may contain damage": a lead character or a C1 control character.
_CANDIDATE = re.compile(f"[{_LEAD_FIRST}-{_LEAD_LAST}\u0080-\u009f]")
# Bytes C2 A0 are the non-breaking space. Whitespace normalisation at parse time turned its
# second half into a plain space, so only this lead may be completed by a space.
_NBSP_LEAD = "\u00c2"

# Sequences the strict pass cannot reverse because the PDF text extraction altered them after
# the damage was done: it turns curly quotes into ASCII quotes, low quotes into commas and
# dashes into hyphens, and it drops C1 control characters. Each entry was matched against the
# character entities of the source filings (for example, the number of
# "a-circumflex, euro sign, apostrophe" sequences equals the number of em dashes).
# Order matters: longer forms first.
_EXTRACTION_ALTERED: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile("\u00e2\u20ac'"), "\u2014"),  # em dash (also the rare en dash / hyphen)
    (re.compile("\u00e2\u02dc'"), "\u2612"),  # ballot box with x
    (re.compile("\u00e2\u02dc"), "\u2610"),  # ballot box
    (re.compile("\u00e2,\u00ac"), "\u20ac"),  # euro sign
    (re.compile("\u00e2\u02c6'"), "\u2212"),  # minus sign
    (re.compile("\u00e2-\u00a6"), "\u25e6"),  # white bullet
    (re.compile("\u00e2-\u00aa"), "\u25aa"),  # black small square
    (re.compile("\u00e2'\u00a2"), "\u2122"),  # trade mark sign
    (re.compile("\u00e2 \u20ac \u00a2"), "\u2022"),  # bullet, glyphs spaced out in a table cell
    (re.compile("\u00e2 \u02dc(?: \u0090)?"), "\u2610"),  # ballot box, spaced out
    (re.compile("\u0080'"), "\u2014"),  # em dash whose lead character was lost
    (re.compile("\u00e2\u20ac"), "\u201d"),  # right double quote (its last byte was dropped)
    (re.compile("[\u0080-\u009f]"), ""),  # leftover C1 control characters are never text
    # a non-breaking space whose second half was stripped with the surrounding whitespace;
    # a real capital A-circumflex is followed by a letter and is left alone
    (re.compile("\u00c2(?![A-Za-z\u00c0-\u024f])"), " "),
)


def _byte_of(ch: str) -> int | None:
    """The Windows-1252 byte a character was decoded from, or ``None`` if there is none."""
    code = ord(ch)
    if code < 0x80 or code in _UNDEFINED or 0xA0 <= code <= 0xFF:
        return code
    try:
        return ch.encode("cp1252")[0]
    except UnicodeEncodeError:
        return None


def _decode(lead: str, rest: str) -> tuple[str, int] | None:
    """Decode ``lead + rest[:n]`` as one UTF-8 character; returns ``(char, n)`` or ``None``."""
    first = ord(lead)
    need = 1 if first < 0xE0 else (2 if first < 0xF0 else 3)
    if len(rest) < need:
        return None
    raw = bytearray([first])
    for ch in rest[:need]:
        if ch == " " and lead == _NBSP_LEAD:
            raw.append(0xA0)
            continue
        b = _byte_of(ch)
        if b is None or not 0x80 <= b <= 0xBF:
            return None
        raw.append(b)
    try:
        return raw.decode("utf-8"), need
    except UnicodeDecodeError:
        return None


def repair_mojibake(text: str) -> str:
    """Undo UTF-8-read-as-Windows-1252 damage; text without it is returned unchanged."""
    if not text or not _CANDIDATE.search(text):
        return text
    out: list[str] = []
    i, n, changed = 0, len(text), False
    while i < n:
        ch = text[i]
        if _LEAD_FIRST <= ch <= _LEAD_LAST:
            decoded = _decode(ch, text[i + 1 : i + 4])
            if decoded is not None:
                out.append(decoded[0])
                i += 1 + decoded[1]
                changed = True
                continue
        out.append(ch)
        i += 1
    fixed = "".join(out)
    for pattern, replacement in _EXTRACTION_ALTERED:
        fixed, n_subs = pattern.subn(replacement, fixed)
        changed = changed or n_subs > 0
    return fixed if changed else text


def _repair_text(text: str | None) -> str | None:
    """Repair, then re-normalise whitespace (a repaired non-breaking space becomes a space)."""
    if not text:
        return text
    fixed = repair_mojibake(text)
    return text if fixed is text else clean_text(fixed)


def repair_parsed(parsed: ParsedDocument) -> int:
    """Repair every text field of a parsed document in place; returns the elements changed.

    Elements are never added or removed (ids and counts stay those of the layout parse). A
    heading that consisted only of garbled spaces ends up empty and is dropped from the
    section paths that mention it.
    """
    n_changed = 0
    for el in parsed.elements:
        before = (el.text, el.caption_text, el.table_markdown, el.table_html, el.section_path)
        el.text = _repair_text(el.text) or ""
        el.caption_text = _repair_text(el.caption_text) or None
        el.table_markdown = _repair_text(el.table_markdown)
        if el.table_html:
            el.table_html = repair_mojibake(el.table_html)
        if el.section_path:
            el.section_path = [s for s in (_repair_text(p) for p in el.section_path) if s]
        after = (el.text, el.caption_text, el.table_markdown, el.table_html, el.section_path)
        n_changed += int(after != before)
    return n_changed

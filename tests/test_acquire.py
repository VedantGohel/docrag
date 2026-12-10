"""EDGAR acquisition logic without network access."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from docrag.ingest.acquire import (
    RateLimiter,
    fiscal_year_of,
    localise_html,
    plan_companies,
    select_filings,
)

SUBMISSIONS = {
    "filings": {
        "recent": {
            "form": ["10-K", "10-K/A", "10-Q", "10-K", "10-K", "10-K"],
            "filingDate": [
                "2025-11-01",
                "2025-11-15",
                "2025-08-01",
                "2024-11-01",
                "2023-11-03",
                "2023-10-28",
            ],
            "reportDate": [
                "2025-09-27",
                "2025-09-27",
                "2025-06-28",
                "2024-09-28",
                "2023-09-30",
                "2023-09-30",
            ],
            "accessionNumber": [
                "0000320193-25-000001",
                "0000320193-25-000002",
                "0000320193-25-000003",
                "0000320193-24-000001",
                "0000320193-23-000002",
                "0000320193-23-000001",
            ],
            "primaryDocument": [
                "a-2025.htm",
                "a-2025a.htm",
                "q.htm",
                "a-2024.htm",
                "a-2023b.htm",
                "a-2023.htm",
            ],
        }
    }
}


def test_select_filings_one_per_fiscal_year_excluding_amendments() -> None:
    refs = select_filings(
        SUBMISSIONS, "AAPL", "320193", "Apple Inc.", "technology", ["10-K"], [2023, 2024, 2025]
    )
    assert [r.fiscal_year for r in refs] == [2023, 2024, 2025]
    assert [r.primary_document for r in refs] == [
        "a-2023b.htm",
        "a-2024.htm",
        "a-2025.htm",
    ]  # latest per year wins
    assert refs[0].doc_id == "AAPL_2023"
    assert (
        refs[2].url
        == "https://www.sec.gov/Archives/edgar/data/320193/000032019325000001/a-2025.htm"
    )


def test_fiscal_year_from_report_date() -> None:
    assert fiscal_year_of("2025-01-31") == 2025  # Walmart-style January year end
    assert fiscal_year_of("2024-12-31") == 2024


def test_plan_companies_round_robin_over_sectors() -> None:
    plan = {
        "sectors": {"technology": ["AAPL", "MSFT"], "healthcare": ["JNJ"], "consumer": ["PG", "KO"]}
    }
    assert plan_companies(plan) == [
        ("technology", "AAPL"),
        ("healthcare", "JNJ"),
        ("consumer", "PG"),
        ("technology", "MSFT"),
        ("consumer", "KO"),
    ]


def test_localise_html_rewrites_images_and_strips_scripts(tmp_path: Path) -> None:
    html = """<html><head><script>alert(1)</script></head><body>
    <img src="chart1.jpg"><img src="data:image/png;base64,AAAA"><img src="missing.gif">
    <p>text</p></body></html>"""
    fetched: list[str] = []

    def fetch(url: str) -> bytes | None:
        fetched.append(url)
        return None if url.endswith("missing.gif") else b"JPEGDATA"

    out = localise_html(
        html, "https://www.sec.gov/Archives/edgar/data/1/2/doc.htm", tmp_path / "assets", fetch
    )
    assert "https://www.sec.gov/Archives/edgar/data/1/2/chart1.jpg" in fetched
    assert "<script>" not in out.html
    assert (tmp_path / "assets" / "chart1.jpg").read_bytes() == b"JPEGDATA"
    assert "chart1.jpg" in out.html and "file:" in out.html
    assert out.missing == ["https://www.sec.gov/Archives/edgar/data/1/2/missing.gif"]
    assert "missing.gif" not in out.html  # dropped
    assert "data:image/png" in out.html  # data URIs untouched
    assert "<style>" in out.html


def test_localised_html_declares_utf8_so_chromium_does_not_guess(tmp_path: Path) -> None:
    """Regression: the saved file is UTF-8 but kept the filing's ASCII prolog, so Chromium
    rendered apostrophes, quotes and non-breaking spaces as Windows-1252 mojibake."""
    source = (
        "<?xml version='1.0' encoding='ASCII'?>"
        "<html xmlns='http://www.w3.org/1999/xhtml'><head><title>10-K</title>"
        "<meta http-equiv='Content-Type' content='text/html; charset=us-ascii'/></head>"
        "<body><p>The Company&#8217;s net sales&#160;&#8212; &#8220;as reported&#8221;</p>"
        "</body></html>"
    )
    out = localise_html(source, "https://www.sec.gov/x/y.htm", tmp_path / "assets", lambda u: None)
    html = out.html
    assert "encoding='ASCII'" not in html and "us-ascii" not in html and "<?xml" not in html
    assert html.count("charset") == 1
    head = html[html.index("<head>") : html.index("</head>")]
    assert head.startswith('<head><meta charset="utf-8"/>')  # first thing in <head>
    apostrophe, nbsp, em_dash, lq, rq = (chr(c) for c in (0x2019, 0xA0, 0x2014, 0x201C, 0x201D))
    expected = f"The Company{apostrophe}s net sales{nbsp}{em_dash} {lq}as reported{rq}"
    assert expected in html
    # what Chromium reads from disk decodes to the same characters
    path = tmp_path / "local.html"
    path.write_text(html, encoding="utf-8")
    assert expected in path.read_bytes().decode("utf-8")
    # a filing without any declaration gets one too
    bare = localise_html(
        "<html><body><p>R&#233;sum&#233;</p></body></html>", "https://x/y", tmp_path / "a", None
    )
    assert '<meta charset="utf-8"/>' in bare.html
    assert f"R{chr(0xE9)}sum{chr(0xE9)}" in bare.html


def test_rate_limiter_spacing() -> None:
    rl = RateLimiter(rate=50)  # 20ms spacing
    t0 = time.monotonic()
    for _ in range(5):
        rl.wait()
    assert time.monotonic() - t0 >= 0.08 - 0.02


def test_edgar_user_agent_is_a_required_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    """No personal address ships with the code: the User-Agent comes only from .env."""
    from docrag.config import EDGAR_USER_AGENT_PLACEHOLDER, Settings, get_settings
    from docrag.ingest.acquire import EdgarClient

    monkeypatch.setenv("DOCRAG_EDGAR_USER_AGENT", "")
    get_settings.cache_clear()
    assert Settings.model_fields["docrag_edgar_user_agent"].default is None
    with pytest.raises(ValueError, match="DOCRAG_EDGAR_USER_AGENT is not set"):
        EdgarClient()
    monkeypatch.setenv("DOCRAG_EDGAR_USER_AGENT", EDGAR_USER_AGENT_PLACEHOLDER)
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="placeholder"):
        EdgarClient()
    monkeypatch.setenv("DOCRAG_EDGAR_USER_AGENT", "DocRAG research no-contact")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="contact email"):
        EdgarClient()
    monkeypatch.setenv("DOCRAG_EDGAR_USER_AGENT", "DocRAG test tester@example.org")
    get_settings.cache_clear()
    client = EdgarClient()
    assert client.user_agent == "DocRAG test tester@example.org"
    client.close()


def test_env_example_ships_the_placeholder_not_an_address() -> None:
    from docrag.config import EDGAR_USER_AGENT_PLACEHOLDER, REPO_ROOT

    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    line = next(x for x in text.splitlines() if x.startswith("DOCRAG_EDGAR_USER_AGENT="))
    assert line.split("=", 1)[1].strip().strip('"') == EDGAR_USER_AGENT_PLACEHOLDER


def test_an_xml_prolog_parsed_as_a_comment_is_removed_too() -> None:
    """Newer libxml2 (CI, Kaggle) turns the prolog into <!--?xml ...?-->; it must still go."""
    from bs4 import BeautifulSoup
    from bs4.element import Comment

    from docrag.ingest.acquire import declare_utf8

    soup = BeautifulSoup("<html><head><title>x</title></head><body>a</body></html>", "lxml")
    soup.insert(0, Comment("?xml version='1.0' encoding='ASCII'?"))
    soup.insert(1, Comment(" a real comment "))
    declare_utf8(soup, soup.head)
    html = str(soup)
    assert "encoding='ASCII'" not in html and "a real comment" in html
    assert html.count("charset") == 1

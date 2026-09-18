"""EDGAR acquisition logic without network access."""

from __future__ import annotations

import time
from pathlib import Path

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


def test_rate_limiter_spacing() -> None:
    rl = RateLimiter(rate=50)  # 20ms spacing
    t0 = time.monotonic()
    for _ in range(5):
        rl.wait()
    assert time.monotonic() - t0 >= 0.08 - 0.02

"""`docrag acquire --rerender`: print the manifest's filings to PDF again with the encoding fix,
keeping ids stable, moving old PDFs and page images aside once, resumable."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fitz
import pytest

from docrag.config import get_settings
from docrag.ingest.acquire import RERENDER_MARKER, rerender_corpus

SOURCE = (
    "<?xml version='1.0' encoding='ASCII'?>\n"
    "<html><head><title>10-K</title></head><body>"
    "<p>The Company&#8217;s net sales&#160;&#8212; record</p>"
    "<img src='chart_g1.jpg'/></body></html>"
)


def _corpus(n_docs: int = 2) -> list[dict[str, Any]]:
    settings = get_settings()
    docs = []
    for i in range(n_docs):
        doc_id = f"CO{i}_2024"
        d = settings.raw_dir / doc_id
        (d / "assets").mkdir(parents=True)
        (d / "source.htm").write_text(SOURCE, encoding="ascii")
        (d / "assets" / "chart_g1.jpg").write_bytes(b"jpg")
        old = fitz.open()
        for _ in range(5):
            old.new_page()
        old.save(str(d / f"{doc_id}.pdf"))
        img_dir = settings.page_images_dir / "dpi200" / doc_id
        img_dir.mkdir(parents=True)
        (img_dir / "p0001.png").write_bytes(b"old image")
        docs.append(
            {
                "doc_id": doc_id,
                "company": f"Company {i}",
                "ticker": f"CO{i}",
                "cik": str(i),
                "sector": "technology",
                "fiscal_year": 2024,
                "form_type": "10-K",
                "filing_date": "2024-11-01",
                "accession": f"000-{i}",
                "url": f"https://www.sec.gov/Archives/edgar/data/{i}/co{i}.htm",
                "pdf_path": (d / f"{doc_id}.pdf").as_posix(),
                "n_pages": 5,
                "source_format": "ixbrl_html",
            }
        )
    (settings.raw_dir / "manifest.json").write_text(
        json.dumps({"documents": docs, "plan": {"fiscal_years": [2024]}}), encoding="utf-8"
    )
    return docs


class FakeRenderer:
    def __init__(self, pages: int = 4) -> None:
        self.pages = pages
        self.calls: list[str] = []
        self.htmls: list[str] = []

    def __call__(self, html_path: Path, pdf_path: Path, opts: dict[str, Any]) -> int:
        self.calls.append(pdf_path.stem)
        self.htmls.append(html_path.read_text(encoding="utf-8"))
        doc = fitz.open()
        for _ in range(self.pages):
            doc.new_page()
        doc.save(str(pdf_path))
        return self.pages


def _plan(tmp_path: Path) -> Path:
    plan = tmp_path / "corpus.yaml"
    plan.write_text("pdf: {page_format: Letter, scale: 0.9}\n", encoding="utf-8")
    return plan


def test_rerender_moves_old_files_once_and_keeps_ids(tmp_path: Path) -> None:
    settings = get_settings()
    before = _corpus()
    render = FakeRenderer(pages=4)
    docs = rerender_corpus(_plan(tmp_path), renderer=render)
    assert [d.doc_id for d in docs] == ["CO0_2024", "CO1_2024"] and render.calls == [
        "CO0_2024",
        "CO1_2024",
    ]
    manifest = json.loads((settings.raw_dir / "manifest.json").read_text(encoding="utf-8"))
    after = {d["doc_id"]: d for d in manifest["documents"]}
    for d in before:  # everything but the page count is unchanged
        assert {k: v for k, v in after[d["doc_id"]].items() if k != "n_pages"} == {
            k: v for k, v in d.items() if k != "n_pages"
        }
        assert after[d["doc_id"]]["n_pages"] == 4
        old_pdf = settings.raw_dir / "_old_pdfs" / f"{d['doc_id']}.pdf"
        assert fitz.open(str(old_pdf)).page_count == 5  # the old PDF, kept aside
        old_img = settings.page_images_dir / "_old" / "dpi200" / d["doc_id"] / "p0001.png"
        assert old_img.read_bytes() == b"old image"
        assert not (settings.page_images_dir / "dpi200" / d["doc_id"]).exists()
        marker = json.loads(
            (settings.raw_dir / d["doc_id"] / RERENDER_MARKER).read_text(encoding="utf-8")
        )
        assert marker["utf8_declared"] and marker["n_pages_before"] == 5
    html = render.htmls[0]
    assert '<meta charset="utf-8"/>' in html and "<?xml" not in html
    assert f"Company{chr(0x2019)}s net sales{chr(0xA0)}{chr(0x2014)}" in html

    # resumable: nothing is redone, and the copies in _old are never overwritten
    again = FakeRenderer(pages=7)
    rerender_corpus(_plan(tmp_path), renderer=again)
    assert again.calls == []


def test_an_interrupted_rerender_continues_where_it_stopped(tmp_path: Path) -> None:
    settings = get_settings()
    _corpus()

    class Crash(FakeRenderer):
        def __call__(self, html_path: Path, pdf_path: Path, opts: dict[str, Any]) -> int:
            if pdf_path.stem == "CO1_2024":
                raise RuntimeError("power cut")
            return super().__call__(html_path, pdf_path, opts)

    with pytest.raises(RuntimeError):
        rerender_corpus(_plan(tmp_path), renderer=Crash())
    assert (settings.raw_dir / "CO0_2024" / RERENDER_MARKER).exists()
    assert not (settings.raw_dir / "CO1_2024" / RERENDER_MARKER).exists()
    # CO1's old PDF was already moved aside; the rerun renders it without moving anything again
    assert (settings.raw_dir / "_old_pdfs" / "CO1_2024.pdf").exists()
    render = FakeRenderer()
    rerender_corpus(_plan(tmp_path), renderer=render)
    assert render.calls == ["CO1_2024"]
    assert fitz.open(str(settings.raw_dir / "_old_pdfs" / "CO1_2024.pdf")).page_count == 5


def test_redownload_needs_the_user_agent_before_anything_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = get_settings()
    _corpus(1)
    monkeypatch.setenv("DOCRAG_EDGAR_USER_AGENT", "")
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="DOCRAG_EDGAR_USER_AGENT"):
        rerender_corpus(_plan(tmp_path), redownload=True, renderer=FakeRenderer())
    assert (settings.raw_dir / "CO0_2024" / "CO0_2024.pdf").exists()  # nothing was moved
    assert not (settings.raw_dir / "_old_pdfs").exists()


def test_redownload_fetches_the_html_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = get_settings()
    _corpus(1)
    monkeypatch.setenv("DOCRAG_EDGAR_USER_AGENT", "DocRAG test tester@example.org")
    get_settings.cache_clear()
    fetched: list[str] = []

    class FakeClient:
        def get(self, url: str) -> Any:
            fetched.append(url)
            return SimpleNamespace(content=SOURCE.replace("record", "fresh copy").encode())

        def close(self) -> None:
            pass

    render = FakeRenderer()
    rerender_corpus(_plan(tmp_path), redownload=True, client_factory=FakeClient, renderer=render)
    assert fetched == ["https://www.sec.gov/Archives/edgar/data/0/co0.htm"]  # images are cached
    assert "fresh copy" in (settings.raw_dir / "CO0_2024" / "source.htm").read_text("utf-8")
    assert "fresh copy" in render.htmls[0]


def test_ingest_refuses_a_half_finished_rerender() -> None:
    from docrag.config import DEFAULT_BASE_CONFIG, load_config
    from docrag.ingest.acquire import rerender_pending
    from docrag.ingest.pipeline import ingest_corpus

    settings = get_settings()
    _corpus()
    ids = ["CO0_2024", "CO1_2024"]
    assert rerender_pending(ids) == []  # no re-render started: a fresh corpus is never blocked
    (settings.raw_dir / "_old_pdfs").mkdir()
    (settings.raw_dir / "CO0_2024" / RERENDER_MARKER).write_text("{}", encoding="utf-8")
    assert rerender_pending(ids) == ["CO1_2024"]
    cfg = load_config(
        DEFAULT_BASE_CONFIG,
        inline={"corpus.manifest": (settings.raw_dir / "manifest.json").as_posix()},
    )
    with pytest.raises(RuntimeError, match="not re-rendered yet"):
        ingest_corpus(cfg, stub=True)
    assert not list(settings.processed_dir.glob("layout/*/*.json"))  # nothing was parsed


def test_the_reparse_writes_a_new_layout_directory_and_v2_stays_reachable() -> None:
    from docrag.config import DEFAULT_BASE_CONFIG, PAID_BASE_CONFIG, load_config

    current = load_config(DEFAULT_BASE_CONFIG)
    fallback = load_config(DEFAULT_BASE_CONFIG, inline={"ingest.layout_version": "v2"})
    assert current.ingest.layout_version == "v3"
    # the existing layout parse of the old PDFs, kept untouched as the fallback
    assert fallback.layout_signature() == "a1c9e0bb00324b78"
    assert current.layout_signature() != fallback.layout_signature()
    assert load_config(PAID_BASE_CONFIG).layout_signature() == current.layout_signature()

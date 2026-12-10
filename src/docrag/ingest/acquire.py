"""Corpus acquisition: SEC EDGAR 10-K filings -> local PDFs + ``data/raw/manifest.json``.

EDGAR serves 10-K filings as inline-XBRL HTML, not PDF. We download the primary document and
every image it references (respecting EDGAR's fair-access rules: descriptive User-Agent and at
most 10 requests/second, configured below 10), rewrite image references to local files, and
print the page to PDF with a headless Chromium (Playwright). Chromium never touches sec.gov.

All network access goes through :class:`EdgarClient`, which applies a token-bucket rate limit
and retries on 429/5xx with exponential backoff.
"""

from __future__ import annotations

import json
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
import yaml
from bs4 import BeautifulSoup
from bs4.element import Comment, Declaration, ProcessingInstruction
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from docrag.config import REPO_ROOT, get_settings
from docrag.schemas import Document
from docrag.utils.logging import get_logger

log = get_logger(__name__)

EDGAR_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
EDGAR_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"
EDGAR_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{filename}"


class RateLimiter:
    """Simple token bucket: at most ``rate`` requests per second, thread-safe."""

    def __init__(self, rate: float) -> None:
        self.rate = max(0.1, rate)
        self._interval = 1.0 / self.rate
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._next:
                time.sleep(self._next - now)
                now = time.monotonic()
            self._next = max(now, self._next) + self._interval


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, httpx.TransportError | httpx.TimeoutException)


class EdgarClient:
    def __init__(self, user_agent: str | None = None, max_rps: float | None = None) -> None:
        settings = get_settings()
        self.user_agent = user_agent or settings.require_edgar_user_agent()
        if "@" not in self.user_agent:
            raise ValueError(
                "EDGAR requires a User-Agent with a contact email: 'Org name email@example.com'"
            )
        self.limiter = RateLimiter(max_rps or settings.docrag_edgar_max_rps)
        self._client = httpx.Client(
            headers={
                "User-Agent": self.user_agent,
                "Accept-Encoding": "gzip, deflate",
                "Accept": "*/*",
            },
            timeout=httpx.Timeout(60.0, connect=30.0),
            follow_redirects=True,
        )
        self.requests_made = 0

    @retry(
        retry=retry_if_exception(_retryable),
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=1.0, min=2.0, max=60.0),
        reraise=True,
    )
    def get(self, url: str) -> httpx.Response:
        self.limiter.wait()
        self.requests_made += 1
        resp = self._client.get(url)
        resp.raise_for_status()
        return resp

    def get_json(self, url: str) -> Any:
        return self.get(url).json()

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------------------------------
# Filing discovery
# ---------------------------------------------------------------------------------------


@dataclass
class FilingRef:
    ticker: str
    cik: str
    company: str
    sector: str
    form: str
    fiscal_year: int
    filing_date: str
    report_date: str
    accession: str
    primary_document: str

    @property
    def acc_nodash(self) -> str:
        return self.accession.replace("-", "")

    @property
    def doc_id(self) -> str:
        return f"{self.ticker}_{self.fiscal_year}"

    @property
    def url(self) -> str:
        return EDGAR_ARCHIVE_URL.format(
            cik=int(self.cik), acc_nodash=self.acc_nodash, filename=self.primary_document
        )


def load_ticker_map(client: EdgarClient, cache_path: Path) -> dict[str, tuple[str, str]]:
    """ticker -> (cik, company title), cached on disk."""
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        data = client.get_json(EDGAR_TICKERS_URL)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(data), encoding="utf-8")
    out: dict[str, tuple[str, str]] = {}
    for row in data.values():
        out[str(row["ticker"]).upper()] = (str(row["cik_str"]), str(row["title"]))
    return out


def fiscal_year_of(report_date: str) -> int:
    """Fiscal year is the calendar year of the period end date (EDGAR ``reportDate``)."""
    return int(report_date[:4])


def select_filings(
    submissions: dict[str, Any],
    ticker: str,
    cik: str,
    company: str,
    sector: str,
    form_types: list[str],
    fiscal_years: list[int],
) -> list[FilingRef]:
    """Pick one filing per requested fiscal year from an EDGAR submissions payload.

    Amendments (10-K/A) are excluded; when a fiscal year has several original filings the most
    recent one wins.
    """
    recent = submissions.get("filings", {}).get("recent", {})
    keys = ("form", "filingDate", "reportDate", "accessionNumber", "primaryDocument")
    rows = list(zip(*(recent.get(k, []) for k in keys), strict=False))
    by_year: dict[int, FilingRef] = {}
    for form, filing_date, report_date, accession, primary in rows:
        if form not in form_types or not report_date or not primary:
            continue
        fy = fiscal_year_of(report_date)
        if fy not in fiscal_years:
            continue
        ref = FilingRef(
            ticker=ticker,
            cik=cik,
            company=company,
            sector=sector,
            form=form,
            fiscal_year=fy,
            filing_date=filing_date,
            report_date=report_date,
            accession=accession,
            primary_document=primary,
        )
        if fy not in by_year or filing_date > by_year[fy].filing_date:
            by_year[fy] = ref
    return [by_year[y] for y in sorted(by_year)]


# ---------------------------------------------------------------------------------------
# HTML localisation
# ---------------------------------------------------------------------------------------

_DATA_URI = re.compile(r"^data:", re.I)


@dataclass
class LocalisedHtml:
    html: str
    assets: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)


def localise_html(
    html: str,
    base_url: str,
    asset_dir: Path,
    fetch: Any,
) -> LocalisedHtml:
    """Rewrite ``<img src>`` (and ``<link href>``) to local files so Chromium works offline.

    ``fetch(url) -> bytes | None`` performs the (rate-limited) download.
    """
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.find_all(["script", "iframe"]):
        tag.decompose()
    result = LocalisedHtml(html="")
    asset_dir.mkdir(parents=True, exist_ok=True)
    for tag, attr in [(t, "src") for t in soup.find_all("img")] + [
        (t, "href") for t in soup.find_all("link", rel=lambda v: v and "stylesheet" in v)
    ]:
        src = tag.get(attr)
        if not isinstance(src, str) or not src or _DATA_URI.match(src):
            continue
        url = urljoin(base_url, src)
        name = Path(urlparse(url).path).name or "asset"
        local = asset_dir / name
        if not local.exists():
            data = fetch(url)
            if data is None:
                result.missing.append(url)
                tag.decompose()
                continue
            local.write_bytes(data)
        tag[attr] = local.resolve().as_uri()
        result.assets.append(str(local))
    # Force a printable base font size and keep page breaks the filer defined.
    style = soup.new_tag("style")
    style.string = (
        "html,body{background:#fff !important;} "
        "@page{size:auto;} "
        "table{page-break-inside:auto;} tr{page-break-inside:avoid;} "
        "img{max-width:100% !important;height:auto !important;}"
    )
    head = soup.head or soup.new_tag("head")
    if soup.head is None and soup.html is not None:
        soup.html.insert(0, head)
    head.append(style)
    declare_utf8(soup, head)
    result.html = str(soup)
    return result


def _is_prolog(node: Any) -> bool:
    """An XML prolog or doctype. Newer libxml2 HTML parsers (e.g. on Linux) keep
    ``<?xml ...?>`` as a bogus comment ``<!--?xml ...?-->`` instead of a processing
    instruction; both forms still carry the wrong encoding and must go."""
    if isinstance(node, ProcessingInstruction | Declaration):
        return True
    return isinstance(node, Comment) and node.strip().lower().startswith("?xml")


def declare_utf8(soup: BeautifulSoup, head: Any) -> None:
    """Make the document say it is UTF-8, which is how it is written to disk.

    EDGAR iXBRL files are ASCII with numeric character entities and often carry an
    ``<?xml ... encoding='ASCII'?>`` prolog. Parsing turns the entities into real characters,
    so the saved file is UTF-8, but with the old prolog (or no declaration at all) Chromium
    rendered it as Windows-1252: every apostrophe, quote, dash and non-breaking space came out
    as mojibake in the PDF text and in the page images (54 of the first 60 filings).
    """
    for node in soup.find_all(string=_is_prolog):
        node.extract()
    for meta in soup.find_all("meta"):
        http_equiv = str(meta.get("http-equiv", "")).lower()
        if meta.get("charset") is not None or http_equiv == "content-type":
            meta.decompose()
    head.insert(0, soup.new_tag("meta", charset="utf-8"))


# ---------------------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------------------


def html_to_pdf(html_path: Path, pdf_path: Path, pdf_opts: dict[str, Any]) -> int:
    """Print a local HTML file to PDF with headless Chromium; returns the page count."""
    from playwright.sync_api import sync_playwright

    margin = f"{pdf_opts.get('margin_in', 0.6)}in"
    timeout_ms = int(pdf_opts.get("timeout_s", 240) * 1000)
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu", "--no-sandbox"])
        try:
            page = browser.new_page()
            page.set_default_timeout(timeout_ms)
            page.goto(html_path.resolve().as_uri(), wait_until="load")
            page.emulate_media(media="print")
            page.pdf(
                path=str(pdf_path),
                format=pdf_opts.get("page_format", "Letter"),
                print_background=True,
                prefer_css_page_size=False,
                scale=float(pdf_opts.get("scale", 0.9)),
                margin={"top": margin, "bottom": margin, "left": margin, "right": margin},
            )
        finally:
            browser.close()
    return count_pdf_pages(pdf_path)


def count_pdf_pages(pdf_path: Path) -> int:
    import fitz  # PyMuPDF

    with fitz.open(str(pdf_path)) as doc:
        return int(doc.page_count)


# ---------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------


def load_plan(plan_path: Path) -> dict[str, Any]:
    with open(plan_path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    return plan


def plan_companies(plan: dict[str, Any]) -> list[tuple[str, str]]:
    """Round-robin over sectors so a ``--limit`` still spans all sectors."""
    sectors: dict[str, list[str]] = plan["sectors"]
    lists = {s: list(t) for s, t in sectors.items()}
    out: list[tuple[str, str]] = []
    while any(lists.values()):
        for sector, tickers in lists.items():
            if tickers:
                out.append((sector, tickers.pop(0).upper()))
    return out


def load_manifest(path: Path) -> dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"created_at": datetime.now(UTC).isoformat(), "documents": []}


def save_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = datetime.now(UTC).isoformat()
    manifest["documents"] = sorted(manifest["documents"], key=lambda d: d["doc_id"])
    manifest["n_documents"] = len(manifest["documents"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_documents(manifest_path: Path | None = None, limit: int | None = None) -> list[Document]:
    settings = get_settings()
    manifest_path = manifest_path or (settings.raw_dir / "manifest.json")
    manifest = load_manifest(manifest_path)
    docs = []
    for d in manifest["documents"]:
        d = dict(d)
        d["pdf_path"] = str(d["pdf_path"]).replace("\\", "/")
        docs.append(Document.model_validate(d))
    docs.sort(key=lambda d: d.doc_id)
    return docs[:limit] if limit else docs


def acquire_corpus(
    plan_path: Path = Path("configs/corpus.yaml"),
    limit: int | None = None,
    force: bool = False,
    raw_dir: Path | None = None,
) -> list[Document]:
    settings = get_settings()
    raw_dir = raw_dir or settings.raw_dir
    plan_path = plan_path if plan_path.is_absolute() else REPO_ROOT / plan_path
    plan = load_plan(plan_path)
    target = int(limit or plan.get("target_count", 60))
    manifest_path = raw_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    have = {d["doc_id"]: d for d in manifest["documents"]}

    client = EdgarClient()
    tickers = load_ticker_map(client, raw_dir / "company_tickers.json")
    docs: list[Document] = []
    t0 = time.time()
    try:
        for sector, ticker in plan_companies(plan):
            if len(docs) >= target:
                break
            if ticker not in tickers:
                log.warning("ticker %s not found in EDGAR ticker map; skipping", ticker)
                continue
            cik, company = tickers[ticker]
            subs = client.get_json(EDGAR_SUBMISSIONS_URL.format(cik=cik))
            refs = select_filings(
                subs, ticker, cik, company, sector, plan["form_types"], plan["fiscal_years"]
            )
            if len(refs) < len(plan["fiscal_years"]):
                log.warning(
                    "%s: only %d of %d fiscal years available",
                    ticker,
                    len(refs),
                    len(plan["fiscal_years"]),
                )
            for ref in refs:
                if len(docs) >= target:
                    break
                doc_dir = raw_dir / ref.doc_id
                pdf_path = doc_dir / f"{ref.doc_id}.pdf"
                if pdf_path.exists() and not force and ref.doc_id in have:
                    docs.append(Document.model_validate(have[ref.doc_id]))
                    log.info("%s: cached (%d pages)", ref.doc_id, have[ref.doc_id]["n_pages"])
                    continue
                doc = _acquire_one(client, ref, doc_dir, pdf_path, plan.get("pdf", {}))
                have[doc.doc_id] = doc.model_dump(mode="json")
                manifest["documents"] = list(have.values())
                save_manifest(manifest_path, manifest)
                docs.append(doc)
                log.info(
                    "%s: %d pages (%s) [%d/%d, %.0fs elapsed, %d requests]",
                    doc.doc_id,
                    doc.n_pages,
                    doc.filing_date,
                    len(docs),
                    target,
                    time.time() - t0,
                    client.requests_made,
                )
    finally:
        client.close()
    manifest["documents"] = list(have.values())
    manifest["plan"] = {k: plan[k] for k in ("form_types", "fiscal_years", "sectors")}
    manifest["user_agent_note"] = "EDGAR fair-access: descriptive User-Agent, <10 req/s"
    save_manifest(manifest_path, manifest)
    log.info("corpus: %d documents, %d total pages", len(docs), sum(d.n_pages for d in docs))
    return docs


# ---------------------------------------------------------------------------------------
# Re-rendering with the encoding fix, without changing the corpus
# ---------------------------------------------------------------------------------------

RERENDER_MARKER = "rerender.json"
OLD_PDFS_DIR = "_old_pdfs"  # under data/raw/
OLD_IMAGES_DIR = "_old"  # under data/page_images/


def rerender_pending(doc_ids: list[str]) -> list[str]:
    """Filings a started re-render (``acquire --rerender``) has not printed yet.

    Empty when no re-render was ever started (no ``data/raw/_old_pdfs/``), so a corpus acquired
    fresh, whose PDFs already declare UTF-8, is never blocked.
    """
    raw = get_settings().raw_dir
    if not (raw / OLD_PDFS_DIR).exists():
        return []
    return [d for d in doc_ids if not (raw / d / RERENDER_MARKER).exists()]


def _move_once(src: Path, dst: Path) -> bool:
    """Move ``src`` to ``dst`` unless ``dst`` already holds the earlier copy; True if moved."""
    if not src.exists() or dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst))
    return True


def rerender_corpus(
    plan_path: Path = Path("configs/corpus.yaml"),
    limit: int | None = None,
    redownload: bool = False,
    client_factory: Any = None,
    renderer: Any = None,
) -> list[Document]:
    """Print every filing in the manifest to PDF again, with the encoding fix (``declare_utf8``).

    The manifest is the corpus: nothing is re-selected from EDGAR, so doc ids, accessions and
    URLs stay exactly as they are and only ``n_pages`` can change. Per filing, once: the old PDF
    moves to ``data/raw/_old_pdfs/`` and its page images to ``data/page_images/_old/`` (they
    belong to the old layout parse, which is never touched). Then the EDGAR HTML (fetched again
    with ``redownload``; otherwise the stored, byte-exact copy) is localised and printed to PDF.
    A marker file per filing makes the command resumable. ``client_factory`` and ``renderer``
    are testing seams for the EDGAR client and the Chromium printer.
    """
    settings = get_settings()
    if redownload:
        settings.require_edgar_user_agent()  # fail before anything is moved
    plan = load_plan(plan_path)
    pdf_opts = plan.get("pdf", {})
    manifest_path = settings.raw_dir / "manifest.json"
    manifest = load_manifest(manifest_path)
    entries = sorted(manifest["documents"], key=lambda d: d["doc_id"])
    if limit:
        entries = entries[:limit]
    old_pdfs = settings.raw_dir / OLD_PDFS_DIR
    old_images = settings.page_images_dir / OLD_IMAGES_DIR
    render = renderer or html_to_pdf
    make_client = client_factory or EdgarClient
    client: Any = None

    def get_client() -> Any:
        nonlocal client
        if client is None:
            client = make_client()
        return client

    def fetch(url: str) -> bytes | None:
        try:
            return bytes(get_client().get(url).content)
        except httpx.HTTPStatusError as e:
            log.warning("asset %s failed: %s", url, e.response.status_code)
            return None

    done: list[Document] = []
    t0 = time.time()
    try:
        for i, entry in enumerate(entries, start=1):
            doc_id = entry["doc_id"]
            doc_dir = settings.raw_dir / doc_id
            pdf_path = Path(str(entry["pdf_path"]).replace("\\", "/"))
            pdf_path = pdf_path if pdf_path.is_absolute() else REPO_ROOT / pdf_path
            marker = doc_dir / RERENDER_MARKER
            if marker.exists() and pdf_path.exists():
                log.info("[%d/%d] %s: already re-rendered", i, len(entries), doc_id)
                done.append(Document.model_validate({**entry, "pdf_path": entry["pdf_path"]}))
                continue
            pages_before = int(entry.get("n_pages", 0))
            _move_once(pdf_path, old_pdfs / pdf_path.name)
            for dpi_dir in sorted(p for p in settings.page_images_dir.glob("dpi*") if p.is_dir()):
                _move_once(dpi_dir / doc_id, old_images / dpi_dir.name / doc_id)
            html_raw = doc_dir / "source.htm"
            if redownload or not html_raw.exists():
                data = get_client().get(entry["url"]).content
                tmp = html_raw.with_suffix(".htm.part")
                doc_dir.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(data)
                tmp.replace(html_raw)
            html = html_raw.read_text(encoding="utf-8", errors="replace")
            localised = localise_html(html, entry["url"], doc_dir / "assets", fetch)
            if localised.missing:
                log.warning("%s: %d assets unavailable", doc_id, len(localised.missing))
            local_html = doc_dir / "local.html"
            local_html.write_text(localised.html, encoding="utf-8")
            n_pages = int(render(local_html, pdf_path, pdf_opts))
            entry["n_pages"] = n_pages
            save_manifest(manifest_path, manifest)
            marker.write_text(
                json.dumps(
                    {
                        "rerendered_at": datetime.now(UTC).isoformat(),
                        "utf8_declared": True,
                        "redownloaded": bool(redownload),
                        "n_pages_before": pages_before,
                        "n_pages": n_pages,
                    },
                    indent=1,
                ),
                encoding="utf-8",
            )
            done.append(Document.model_validate({**entry, "pdf_path": entry["pdf_path"]}))
            log.info(
                "[%d/%d] %s: %d pages (was %d), %.0fs elapsed",
                i,
                len(entries),
                doc_id,
                n_pages,
                pages_before,
                time.time() - t0,
            )
    finally:
        if client is not None:
            client.close()
    log.info("re-rendered corpus: %d documents, %d pages", len(done), sum(d.n_pages for d in done))
    return done


def _acquire_one(
    client: EdgarClient, ref: FilingRef, doc_dir: Path, pdf_path: Path, pdf_opts: dict[str, Any]
) -> Document:
    doc_dir.mkdir(parents=True, exist_ok=True)
    html_raw = doc_dir / "source.htm"
    if not html_raw.exists():
        html_raw.write_bytes(client.get(ref.url).content)
    html = html_raw.read_text(encoding="utf-8", errors="replace")

    def fetch(url: str) -> bytes | None:
        try:
            return client.get(url).content
        except httpx.HTTPStatusError as e:
            log.warning("asset %s failed: %s", url, e.response.status_code)
            return None

    localised = localise_html(html, ref.url, doc_dir / "assets", fetch)
    local_html = doc_dir / "local.html"
    local_html.write_text(localised.html, encoding="utf-8")
    n_pages = html_to_pdf(local_html, pdf_path, pdf_opts)
    return Document(
        doc_id=ref.doc_id,
        company=ref.company,
        ticker=ref.ticker,
        cik=ref.cik,
        sector=ref.sector,
        fiscal_year=ref.fiscal_year,
        form_type=ref.form,
        filing_date=ref.filing_date,
        accession=ref.accession,
        url=ref.url,
        pdf_path=(
            pdf_path.relative_to(REPO_ROOT).as_posix()
            if pdf_path.is_relative_to(REPO_ROOT)
            else pdf_path.as_posix()
        ),
        n_pages=n_pages,
        source_format="ixbrl_html",
    )

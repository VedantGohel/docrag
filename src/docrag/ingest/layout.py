"""Layout parsing -> typed :class:`Element` list.

Two parsers selected by ``ingest.parser``:

* ``pymupdf_text`` - the naive baseline: one TEXT element per page (raw text dump), no tables,
  no figures, no section structure.
* ``docling``      - Docling layout detection + TableFormer table structure. Produces headings
  (with a section path from the heading hierarchy), text, list items, captions, footnotes,
  page headers/footers, tables (Markdown + HTML + shape) and figures (bbox + caption).

Bounding boxes are normalised to [0, 1] with a top-left origin.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from docrag.config import PipelineConfig
from docrag.ingest.render import resolve_pdf_path
from docrag.schemas import BBox, Document, Element, ElementType, Page, ParsedDocument
from docrag.utils.logging import get_logger

log = get_logger(__name__)

_WS = re.compile(r"[ \t\u00a0]+")
_NL = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = text.replace("\r", "")
    text = _WS.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _NL.sub("\n\n", text).strip()


def element_id(doc_id: str, page: int, etype: ElementType, n: int) -> str:
    return f"{doc_id}:p{page}:{etype.value}{n}"


# ---------------------------------------------------------------------------------------
# Naive parser
# ---------------------------------------------------------------------------------------


def parse_with_pymupdf(doc: Document, cfg: PipelineConfig) -> ParsedDocument:
    pdf = resolve_pdf_path(doc)
    pages: list[Page] = []
    elements: list[Element] = []
    with fitz.open(str(pdf)) as d:
        n = d.page_count
        if cfg.corpus.max_pages_per_doc:
            n = min(n, cfg.corpus.max_pages_per_doc)
        for i in range(n):
            page = d[i]
            text = clean_text(page.get_text("text"))
            pages.append(
                Page(
                    doc_id=doc.doc_id,
                    page=i + 1,
                    width_pt=float(page.rect.width),
                    height_pt=float(page.rect.height),
                    n_text_chars=len(text),
                )
            )
            if text:
                elements.append(
                    Element(
                        element_id=element_id(doc.doc_id, i + 1, ElementType.TEXT, 0),
                        doc_id=doc.doc_id,
                        page=i + 1,
                        type=ElementType.TEXT,
                        bbox=BBox.full_page(),
                        text=text,
                        order=0,
                    )
                )
    return ParsedDocument(
        doc=doc,
        pages=pages,
        elements=elements,
        parser="pymupdf_text",
        parse_signature=cfg.parse_signature(),
    )


def page_texts(doc: Document, max_pages: int | None = None) -> dict[int, str]:
    """Plain text per page (used for BM25 over pages in pipeline B and for review crops)."""
    out: dict[int, str] = {}
    with fitz.open(str(resolve_pdf_path(doc))) as d:
        n = d.page_count if max_pages is None else min(d.page_count, max_pages)
        for i in range(n):
            out[i + 1] = clean_text(d[i].get_text("text"))
    return out


# ---------------------------------------------------------------------------------------
# Docling parser
# ---------------------------------------------------------------------------------------

_converter: Any = None
_converter_key: str | None = None
_converter_lock = threading.Lock()


def get_converter(cfg: PipelineConfig) -> Any:
    """Process-wide Docling converter (models are loaded once)."""
    global _converter, _converter_key
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        TableFormerMode,
        TableStructureOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    key = cfg.ingest.docling_table_mode
    with _converter_lock:
        if _converter is None or _converter_key != key:
            opts = PdfPipelineOptions(
                do_ocr=False,
                do_table_structure=True,
                generate_page_images=False,
                generate_picture_images=False,
                table_structure_options=TableStructureOptions(
                    mode=TableFormerMode.ACCURATE if key == "accurate" else TableFormerMode.FAST,
                    do_cell_matching=True,
                ),
            )
            opts.accelerator_options.num_threads = max(1, os.cpu_count() or 1)
            _converter = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
            )
            _converter_key = key
            log.info("docling converter ready (table mode=%s)", key)
        return _converter


_LABEL_MAP: dict[str, ElementType] = {
    "section_header": ElementType.HEADING,
    "title": ElementType.HEADING,
    "text": ElementType.TEXT,
    "paragraph": ElementType.TEXT,
    "list_item": ElementType.LIST_ITEM,
    "table": ElementType.TABLE,
    "picture": ElementType.FIGURE,
    "chart": ElementType.FIGURE,
    "caption": ElementType.CAPTION,
    "footnote": ElementType.FOOTNOTE,
    "page_header": ElementType.PAGE_HEADER,
    "page_footer": ElementType.PAGE_FOOTER,
    "code": ElementType.OTHER,
    "formula": ElementType.OTHER,
    "document_index": ElementType.TEXT,
    "reference": ElementType.TEXT,
}


_PART_RE = re.compile(r"^PART\s+[IVX]+\b", re.I)
_ITEM_RE = re.compile(r"^Item\s+\d+[A-C]?\.", re.I)


def heading_level(text: str, docling_level: int) -> int:
    """10-K aware heading depth: PART (1) > Item N. (2) > everything else (3+).

    Docling reports level 1 for nearly all headings in printed filings, so the filing's own
    conventions are used to build a useful ``section_path``.
    """
    if _PART_RE.match(text):
        return 1
    if _ITEM_RE.match(text):
        return 2
    return max(3, docling_level + 2)


def _norm_bbox(bbox: Any, width: float, height: float) -> BBox:
    tl = bbox.to_top_left_origin(height) if hasattr(bbox, "to_top_left_origin") else bbox

    def clip(v: float) -> float:
        return min(1.0, max(0.0, v))

    left, top = clip(tl.l / width), clip(tl.t / height)
    right, bottom = clip(tl.r / width), clip(tl.b / height)
    if right < left:
        left, right = right, left
    if bottom < top:
        top, bottom = bottom, top
    return BBox(l=left, t=top, r=right, b=bottom)


def parse_with_docling(doc: Document, cfg: PipelineConfig) -> ParsedDocument:
    from docling_core.types.doc import DocItemLabel

    pdf = resolve_pdf_path(doc)
    converter = get_converter(cfg)
    kwargs: dict[str, Any] = {}
    if cfg.corpus.max_pages_per_doc:
        kwargs["page_range"] = (1, cfg.corpus.max_pages_per_doc)
    result = converter.convert(str(pdf), **kwargs)
    dl = result.document

    sizes: dict[int, tuple[float, float]] = {}
    for pno, pitem in dl.pages.items():
        sizes[int(pno)] = (float(pitem.size.width), float(pitem.size.height))
    pages = [
        Page(doc_id=doc.doc_id, page=p, width_pt=w, height_pt=h)
        for p, (w, h) in sorted(sizes.items())
    ]

    elements: list[Element] = []
    counters: dict[tuple[int, str], int] = {}
    order: dict[int, int] = {}
    heading_stack: list[tuple[int, str]] = []

    for item, _level in dl.iterate_items(with_groups=False):
        prov = getattr(item, "prov", None)
        if not prov:
            continue
        p0 = prov[0]
        page_no = int(p0.page_no)
        if page_no not in sizes:
            continue
        width, height = sizes[page_no]
        label = item.label.value if isinstance(item.label, DocItemLabel) else str(item.label)
        etype = _LABEL_MAP.get(label, ElementType.OTHER)
        bbox = _norm_bbox(p0.bbox, width, height)
        n = counters.get((page_no, etype.value), 0)
        counters[(page_no, etype.value)] = n + 1
        ordinal = order.get(page_no, 0)
        order[page_no] = ordinal + 1
        eid = element_id(doc.doc_id, page_no, etype, n)

        if etype == ElementType.TABLE:
            md, html = "", ""
            try:
                md = item.export_to_markdown(doc=dl)
                html = item.export_to_html(doc=dl, add_caption=False)
            except Exception as e:
                log.warning("%s: table export failed: %s", eid, e)
            data = getattr(item, "data", None)
            n_rows = int(getattr(data, "num_rows", 0) or 0)
            n_cols = int(getattr(data, "num_cols", 0) or 0)
            caption = clean_text(item.caption_text(doc=dl) or "")
            md = clean_text(md)
            if not md.strip():
                continue
            elements.append(
                Element(
                    element_id=eid,
                    doc_id=doc.doc_id,
                    page=page_no,
                    type=etype,
                    bbox=bbox,
                    text=caption or md[:200],
                    section_path=[t for _, t in heading_stack],
                    order=ordinal,
                    table_markdown=md,
                    table_html=html.strip() or None,
                    n_rows=n_rows,
                    n_cols=n_cols,
                    caption_text=caption or None,
                )
            )
            continue

        if etype == ElementType.FIGURE:
            caption = clean_text(item.caption_text(doc=dl) or "")
            elements.append(
                Element(
                    element_id=eid,
                    doc_id=doc.doc_id,
                    page=page_no,
                    type=etype,
                    bbox=bbox,
                    text=caption,
                    section_path=[t for _, t in heading_stack],
                    order=ordinal,
                    caption_text=caption or None,
                )
            )
            continue

        text = clean_text(getattr(item, "text", "") or "")
        if not text:
            continue
        if etype == ElementType.HEADING:
            level = heading_level(text, int(getattr(item, "level", 1) or 1))
            heading_stack = [(lv, t) for lv, t in heading_stack if lv < level] + [(level, text)]
        elements.append(
            Element(
                element_id=eid,
                doc_id=doc.doc_id,
                page=page_no,
                type=etype,
                bbox=bbox,
                text=text,
                section_path=[t for _, t in heading_stack],
                order=ordinal,
            )
        )

    # per-page stats
    stats: dict[int, dict[str, int]] = {}
    for el in elements:
        s = stats.setdefault(el.page, {"tables": 0, "figures": 0, "chars": 0})
        if el.type == ElementType.TABLE:
            s["tables"] += 1
        elif el.type == ElementType.FIGURE:
            s["figures"] += 1
        else:
            s["chars"] += len(el.text)
    for pg in pages:
        s = stats.get(pg.page, {})
        pg.n_tables = s.get("tables", 0)
        pg.n_figures = s.get("figures", 0)
        pg.n_text_chars = s.get("chars", 0)

    return ParsedDocument(
        doc=doc,
        pages=pages,
        elements=elements,
        parser="docling",
        parse_signature=cfg.parse_signature(),
    )


def parse_layout(doc: Document, cfg: PipelineConfig) -> ParsedDocument:
    if cfg.ingest.parser == "pymupdf_text":
        return parse_with_pymupdf(doc, cfg)
    if cfg.ingest.parser == "docling":
        return parse_with_docling(doc, cfg)
    raise ValueError(f"unknown parser {cfg.ingest.parser}")


def crops_dir(root: Path) -> Path:
    return root / "crops"

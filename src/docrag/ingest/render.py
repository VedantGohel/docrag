"""Page rendering with PyMuPDF.

Pages are rendered once per (doc, page, dpi) into ``data/page_images/<doc_id>/p<NNNN>.png``
and re-used by the layout parser, the vision index, the review CLI and the API.
"""

from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image

from docrag.config import REPO_ROOT, get_settings
from docrag.schemas import BBox, Document


def page_image_path(doc_id: str, page: int, dpi: int, root: Path | None = None) -> Path:
    root = root or get_settings().page_images_dir
    return root / f"dpi{dpi}" / doc_id / f"p{page:04d}.png"


def resolve_pdf_path(doc: Document) -> Path:
    p = Path(doc.pdf_path)
    return p if p.is_absolute() else REPO_ROOT / p


def render_document(
    doc: Document, dpi: int, max_pages: int | None = None, root: Path | None = None
) -> list[Path]:
    """Render every page (or the first ``max_pages``) to PNG; skips pages already on disk."""
    out: list[Path] = []
    pdf = resolve_pdf_path(doc)
    with fitz.open(str(pdf)) as d:
        n = d.page_count if max_pages is None else min(d.page_count, max_pages)
        zoom = dpi / 72.0
        mat = fitz.Matrix(zoom, zoom)
        for i in range(n):
            path = page_image_path(doc.doc_id, i + 1, dpi, root)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                pix = d[i].get_pixmap(matrix=mat, alpha=False)
                pix.save(str(path))
            out.append(path)
    return out


def render_page(pdf_path: Path, page: int, dpi: int) -> Image.Image:
    with fitz.open(str(pdf_path)) as d:
        zoom = dpi / 72.0
        pix = d[page - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def page_sizes(pdf_path: Path) -> list[tuple[float, float]]:
    with fitz.open(str(pdf_path)) as d:
        return [(float(p.rect.width), float(p.rect.height)) for p in d]


def crop_region(image_path: Path, bbox: BBox, pad: float = 0.01) -> Image.Image:
    """Crop a normalised bbox out of a rendered page image (with a little padding)."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    left, top, right, bottom = (
        max(0.0, bbox.l - pad),
        max(0.0, bbox.t - pad),
        min(1.0, bbox.r + pad),
        min(1.0, bbox.b + pad),
    )
    x0, y0, x1, y1 = int(left * w), int(top * h), int(right * w), int(bottom * h)
    if x1 <= x0 or y1 <= y0:
        return img
    return img.crop((x0, y0, x1, y1))


def resize_max_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        return img
    scale = max_side / max(w, h)
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)

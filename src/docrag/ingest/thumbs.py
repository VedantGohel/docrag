"""Small page thumbnails for the demo's search preview (``docrag thumbs``, PROGRESS.md D76).

One WebP per page, 300 px wide by default, under
``data/page_images/thumbs_w<width>/<doc_id>/p<NNNN>.webp``. A thumbnail is made from the page
image the pipeline already rendered; for a page that was never rendered, the page is drawn
straight from the PDF at a low resolution (nothing is written at full size). The API serves
the files with a long cache lifetime, and makes a missing one on first request.
"""

from __future__ import annotations

import os
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from docrag.config import get_settings
from docrag.ingest.render import page_image_path, render_page, resolve_pdf_path
from docrag.schemas import Document

THUMB_WIDTH = 300
THUMB_QUALITY = 70
SOURCE_DPI = 72  # enough for a 300 px thumbnail of a US-letter page (612 px at 72 dpi)
# PyMuPDF must not render from two threads at once: a page never rendered to an image is
# drawn from its PDF one at a time; scaling and encoding stay parallel
_PDF_LOCK = threading.Lock()


def thumb_path(doc_id: str, page: int, width: int = THUMB_WIDTH, root: Path | None = None) -> Path:
    root = root or get_settings().page_images_dir
    return root / f"thumbs_w{width}" / doc_id / f"p{page:04d}.webp"


def make_thumbnail(
    image: Image.Image, dst: Path, width: int = THUMB_WIDTH, quality: int = THUMB_QUALITY
) -> Path:
    """Scale ``image`` to ``width`` (aspect kept) and write it as WebP, atomically."""
    rgb = image.convert("RGB")
    height = max(1, round(rgb.height * width / rgb.width))
    small = rgb.resize((width, height), Image.Resampling.LANCZOS)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    small.save(tmp, "WEBP", quality=quality, method=6)
    os.replace(tmp, dst)
    return dst


def ensure_thumbnail(
    doc: Document, page: int, dpi: int, width: int = THUMB_WIDTH, root: Path | None = None
) -> tuple[Path, bool]:
    """The page's thumbnail, made if missing; the second value says whether it was made."""
    dst = thumb_path(doc.doc_id, page, width, root)
    if dst.exists():
        return dst, False
    src = page_image_path(doc.doc_id, page, dpi)
    if src.exists():
        with Image.open(src) as im:
            make_thumbnail(im, dst, width)
    else:
        with _PDF_LOCK:
            image = render_page(resolve_pdf_path(doc), page, SOURCE_DPI)
        make_thumbnail(image, dst, width)
    return dst, True


def build_thumbnails(
    docs: Sequence[Document],
    dpi: int,
    width: int = THUMB_WIDTH,
    workers: int = 4,
    root: Path | None = None,
) -> dict[str, Any]:
    """Every page's thumbnail; existing ones are kept. Returns counts and the total size."""
    jobs = [(d, p) for d in docs for p in range(1, d.n_pages + 1)]

    def one(job: tuple[Document, int]) -> tuple[Path, bool]:
        return ensure_thumbnail(job[0], job[1], dpi, width, root)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        done = list(pool.map(one, jobs))
    return {
        "documents": len(docs),
        "pages": len(jobs),
        "made": sum(1 for _, made in done if made),
        "kept": sum(1 for _, made in done if not made),
        "bytes": sum(p.stat().st_size for p, _ in done),
        "root": (root or get_settings().page_images_dir).joinpath(f"thumbs_w{width}").as_posix(),
    }

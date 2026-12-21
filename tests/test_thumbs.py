"""Page thumbnails for the demo's search preview (``docrag thumbs``, PROGRESS.md D75)."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from docrag.ingest.render import page_image_path, render_document
from docrag.ingest.thumbs import THUMB_WIDTH, build_thumbnails, thumb_path
from docrag.sample import make_pdf
from docrag.schemas import Document


def _doc(tmp_path: Path, doc_id: str, pages: list[str]) -> Document:
    pdf = tmp_path / f"{doc_id}.pdf"
    make_pdf(pdf, pages)
    return Document(
        doc_id=doc_id,
        company="Test Inc.",
        ticker=doc_id.split("_")[0],
        cik="1",
        sector="technology",
        fiscal_year=2024,
        form_type="10-K",
        url="https://example.com",
        pdf_path=pdf.as_posix(),
        n_pages=len(pages),
    )


def test_thumbnails_are_made_once_from_the_page_images_or_the_pdf(tmp_path: Path) -> None:
    rendered = _doc(tmp_path, "RNDR_2024", ["first page", "second page"])
    unrendered = _doc(tmp_path, "PDFO_2024", ["only page"])
    render_document(rendered, dpi=100)  # pages already rendered, as after a parse
    assert page_image_path("RNDR_2024", 2, 100).exists()

    first = build_thumbnails([rendered, unrendered], dpi=100, workers=2)
    assert first["documents"] == 2 and first["pages"] == 3
    assert first["made"] == 3 and first["kept"] == 0 and first["bytes"] > 0
    assert not page_image_path("PDFO_2024", 1, 100).exists()  # drawn from the PDF, not saved
    for doc_id, page in (("RNDR_2024", 1), ("RNDR_2024", 2), ("PDFO_2024", 1)):
        path = thumb_path(doc_id, page)
        assert path.suffix == ".webp" and path.parent.parent.name == f"thumbs_w{THUMB_WIDTH}"
        with Image.open(path) as im:
            assert im.format == "WEBP" and im.width == THUMB_WIDTH
            assert abs(im.height / im.width - 792 / 612) < 0.01  # the page's aspect ratio

    again = build_thumbnails([rendered, unrendered], dpi=100)
    assert again["made"] == 0 and again["kept"] == 3

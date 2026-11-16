"""Figure enrichment: crop -> VLM -> structured :class:`FigureData`.

Every VLM call is cached by SHA-256 of the crop bytes + prompt version + model, so re-running
ingestion never re-bills a figure that was already read.
"""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, Field

from docrag.config import REPO_ROOT, PipelineConfig
from docrag.generate.llm import ImagePart, LLMClient, Message, get_llm
from docrag.generate.prompts import get_prompt
from docrag.ingest.render import crop_region, resize_max_side
from docrag.schemas import Element, FigureData
from docrag.utils.logging import get_logger

log = get_logger(__name__)


class FigureExtraction(BaseModel):
    """Structured-output schema (kept flat and null-free for strict JSON-schema decoding)."""

    chart_type: str = "other"
    title: str = ""
    axis_labels: dict[str, str] = Field(default_factory=dict)
    units: str = ""
    legend: list[str] = Field(default_factory=list)
    data_table: list[list[str]] = Field(default_factory=list)
    caption: str = ""
    summary: str = ""
    confidence: float = 0.0


VALID_CHART_TYPES = {
    "simple_bar",
    "grouped_bar",
    "stacked_bar",
    "line",
    "dual_axis",
    "pie",
    "scatter",
    "area",
    "waterfall",
    "table_image",
    "diagram",
    "other",
    "not_a_chart",
}


def to_figure_data(x: FigureExtraction) -> FigureData:
    ct = x.chart_type if x.chart_type in VALID_CHART_TYPES else "other"
    return FigureData(
        chart_type=ct,  # validated above
        title=x.title or None,
        axis_labels={k: v for k, v in x.axis_labels.items() if v},
        units=x.units or None,
        caption=x.caption or None,
        data_table=[[str(c) for c in row] for row in x.data_table],
        summary=x.summary or None,
        legend=list(x.legend),
        confidence=max(0.0, min(1.0, float(x.confidence))),
    )


class FigureExtractor:
    def __init__(self, cfg: PipelineConfig, stub: bool = False) -> None:
        self.cfg = cfg
        self.version = cfg.ingest.prompt_version
        self.llm: LLMClient = get_llm(cfg.models.llm(cfg.ingest.chart_vlm), self.version, stub=stub)
        self.max_side = cfg.vision.image_max_side

    def extract(
        self, png_bytes: bytes, caption_hint: str | None = None
    ) -> tuple[FigureData, float, bool]:
        """Return ``(figure_data, cost_usd, was_cached)``."""
        hint = f"Caption near the figure: {caption_hint}\n" if caption_hint else ""
        user = get_prompt(self.version, "chart_user").format(caption_hint=hint)
        resp = self.llm.complete(
            [Message.user(ImagePart(png_bytes), user)],
            system=get_prompt(self.version, "chart_system"),
            schema=FigureExtraction,
            namespace="chart_vlm",
            temperature=0.0,
        )
        return to_figure_data(resp.parsed), resp.usage.cost_usd, resp.cached


def crop_figure(
    page_image: Path, el: Element, out_dir: Path, max_side: int
) -> tuple[Path, bytes, int]:
    """Crop the element's bbox from the page render; returns (path, png_bytes, area_px)."""
    img = crop_region(page_image, el.bbox, pad=0.005)
    area = img.size[0] * img.size[1]
    img = resize_max_side(img, max_side)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{el.element_id.replace(':', '_')}.png"
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    if not path.exists():
        path.write_bytes(data)
    return path, data, area


def resolve_crop(el: Element) -> Path | None:
    """Path of a figure element's crop on disk, or ``None`` when there is none."""
    if not el.image_path:
        return None
    crop = Path(el.image_path)
    crop = crop if crop.is_absolute() else REPO_ROOT / crop
    return crop if crop.exists() else None


def crop_area_px(crop: Path) -> int:
    """Pixel area of a stored crop (what ``ingest.min_figure_area_px`` is compared against)."""
    with Image.open(crop) as im:
        return im.size[0] * im.size[1]


def load_png(path: Path, max_side: int | None = None) -> bytes:
    img = Image.open(path).convert("RGB")
    if max_side:
        img = resize_max_side(img, max_side)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()

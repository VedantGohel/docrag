"""Shared data models for DocRAG.

Coordinates: every :class:`BBox` is normalised to the page (0..1, origin top-left) so it is
independent of DPI and can be drawn directly on any rendering of the page.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

AnswerType = Literal["numeric", "string", "boolean", "unanswerable"]
Category = Literal[
    "text_lookup",
    "table_lookup",
    "chart_reading",
    "multi_hop",
    "numeric_computation",
    "unanswerable",
]
Difficulty = Literal["easy", "medium", "hard"]
ChartType = Literal[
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
]

CATEGORIES: tuple[str, ...] = (
    "text_lookup",
    "table_lookup",
    "chart_reading",
    "multi_hop",
    "numeric_computation",
    "unanswerable",
)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BBox(Model):
    """Normalised bounding box, origin top-left, all values in [0, 1]."""

    l: float = Field(ge=0.0, le=1.0)  # noqa: E741
    t: float = Field(ge=0.0, le=1.0)
    r: float = Field(ge=0.0, le=1.0)
    b: float = Field(ge=0.0, le=1.0)

    @property
    def area(self) -> float:
        return max(0.0, self.r - self.l) * max(0.0, self.b - self.t)

    def to_pixels(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            round(self.l * width),
            round(self.t * height),
            round(self.r * width),
            round(self.b * height),
        )

    @classmethod
    def full_page(cls) -> BBox:
        return cls(l=0.0, t=0.0, r=1.0, b=1.0)


class ElementType(StrEnum):
    TEXT = "text"
    HEADING = "heading"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    LIST_ITEM = "list_item"
    FOOTNOTE = "footnote"
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    OTHER = "other"


class FigureData(Model):
    """Structured VLM reading of a figure crop."""

    chart_type: ChartType = "other"
    title: str | None = None
    axis_labels: dict[str, str] = Field(default_factory=dict)
    units: str | None = None
    caption: str | None = None
    data_table: list[list[str]] = Field(default_factory=list)
    summary: str | None = None
    legend: list[str] = Field(default_factory=list)
    confidence: float | None = None

    def data_table_markdown(self) -> str:
        if not self.data_table:
            return ""
        rows = [[str(c) for c in r] for r in self.data_table]
        width = max(len(r) for r in rows)
        rows = [r + [""] * (width - len(r)) for r in rows]
        head, body = rows[0], rows[1:]
        out = ["| " + " | ".join(head) + " |", "|" + "---|" * width]
        out += ["| " + " | ".join(r) + " |" for r in body]
        return "\n".join(out)


class Element(Model):
    """A typed layout element on a single page."""

    element_id: str
    doc_id: str
    page: int = Field(ge=1)
    type: ElementType
    bbox: BBox
    text: str = ""
    section_path: list[str] = Field(default_factory=list)
    order: int = 0
    # tables
    table_markdown: str | None = None
    table_html: str | None = None
    table_summary: str | None = None
    n_rows: int | None = None
    n_cols: int | None = None
    # figures
    figure: FigureData | None = None
    image_path: str | None = None
    caption_text: str | None = None

    @property
    def is_table(self) -> bool:
        return self.type == ElementType.TABLE

    @property
    def is_figure(self) -> bool:
        return self.type == ElementType.FIGURE


class Page(Model):
    doc_id: str
    page: int = Field(ge=1)
    width_pt: float
    height_pt: float
    image_path: str | None = None
    n_tables: int = 0
    n_figures: int = 0
    n_text_chars: int = 0


class Document(Model):
    doc_id: str
    company: str
    ticker: str
    cik: str
    sector: str
    fiscal_year: int
    form_type: str
    filing_date: str | None = None
    accession: str | None = None
    url: str
    pdf_path: str
    n_pages: int = 0
    source_format: str = "html"


class ParsedDocument(Model):
    doc: Document
    pages: list[Page]
    elements: list[Element]
    parser: str
    parse_signature: str
    parsed_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    def elements_on_page(self, page: int) -> list[Element]:
        return [e for e in self.elements if e.page == page]

    def counts_by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.elements:
            out[e.type.value] = out.get(e.type.value, 0) + 1
        return out


ChunkKind = Literal["text", "table", "table_summary", "figure", "page", "parent"]


class Chunk(Model):
    chunk_id: str
    doc_id: str
    kind: ChunkKind
    text: str  # what gets embedded / BM25-indexed
    gen_text: str | None = None  # what the generator sees (defaults to ``text``)
    element_ids: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    section_path: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    token_count: int = 0
    order: int = 0

    @property
    def generation_text(self) -> str:
        return self.gen_text if self.gen_text is not None else self.text


RetrievalSource = Literal["dense", "sparse", "hybrid", "vision", "fused", "reranked"]


class RetrievedItem(Model):
    chunk_id: str
    doc_id: str
    score: float
    rank: int
    source: RetrievalSource
    element_ids: list[str] = Field(default_factory=list)
    pages: list[int] = Field(default_factory=list)
    kind: str = "text"


class Usage(Model):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float = 0.0
    model: str = ""
    # Served from the content cache (no API call). Tokens, cost and latency are then the
    # ORIGINAL call's, replayed, so per-query numbers survive resumed runs; actual spend and
    # actual requests are tracked separately (spend tracker, usage ledger) and never replayed.
    cached: bool = False
    latency_ms: float = 0.0  # duration of the provider call itself (replayed when cached)
    wait_ms: float = 0.0  # time slept for rate limits / 429 backoff around this call
    replayed_latency_ms: float = 0.0  # = latency_ms when cached, else 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
            model=self.model or other.model,
            cached=self.cached and other.cached,
            latency_ms=self.latency_ms + other.latency_ms,
            wait_ms=self.wait_ms + other.wait_ms,
            replayed_latency_ms=self.replayed_latency_ms + other.replayed_latency_ms,
        )


class Answer(Model):
    answer: str
    citations: list[str] = Field(default_factory=list)  # element_ids as emitted by the model
    is_refusal: bool = False
    raw: str = ""
    usage: Usage = Field(default_factory=Usage)


class CitationReport(Model):
    cited: list[str] = Field(default_factory=list)
    grounded: list[str] = Field(default_factory=list)
    ungrounded: list[str] = Field(default_factory=list)
    gold_hit: list[str] = Field(default_factory=list)

    @property
    def precision(self) -> float | None:
        return None if not self.cited else len(self.grounded) / len(self.cited)


class GoldRecord(Model):
    """A human-verified evaluation question. ``data/eval/goldset.jsonl`` is a list of these."""

    qid: str
    question: str
    answer: str
    answer_type: AnswerType
    tolerance: float | None = None
    category: Category
    gold_doc_id: str
    gold_pages: list[int] = Field(default_factory=list)
    gold_elements: list[str] = Field(default_factory=list)
    difficulty: Difficulty = "medium"
    verified_by: str | None = None
    notes: str = ""


CandidateStatus = Literal["proposed", "accepted", "edited", "rejected", "skipped"]


class CandidateRecord(GoldRecord):
    """A machine-proposed question awaiting human review."""

    status: CandidateStatus = "proposed"
    proposed_by: str = ""
    page_kind: str = ""  # stratum the page was sampled from
    crop_path: str | None = None
    rationale: str = ""
    original_answer: str | None = None


class QueryResult(Model):
    qid: str
    question: str
    retrieved: list[RetrievedItem]
    answer: Answer
    citation_report: CitationReport
    latency_ms: float
    cost_usd: float
    input_tokens: int = 0  # query transform + answer generation
    output_tokens: int = 0
    transformed_queries: list[str] = Field(default_factory=list)
    # Why the answerer gave no usable reply (cut off by its token cap, invalid JSON); None when
    # it answered. Such a question is scored as a no-answer: incorrect (PROGRESS.md D60).
    no_answer: str | None = None


class QuestionScore(Model):
    qid: str
    category: str
    answer_type: str
    difficulty: str
    predicted: str
    gold: str
    correct: bool | None = None
    exact_match: bool | None = None
    judge_score: float | None = None
    judge_rationale: str | None = None
    refusal_correct: bool | None = None
    element_recall: dict[str, float] = Field(default_factory=dict)
    page_recall: dict[str, float] = Field(default_factory=dict)
    ndcg10: float | None = None
    mrr: float | None = None
    citation_precision: float | None = None
    n_ungrounded: int = 0
    n_cited: int = 0
    latency_ms: float = 0.0
    cost_usd: float = 0.0
    # Tokens of the system under test (query transform + answer). The judge's tokens are
    # evaluation overhead and are kept apart.
    input_tokens: int = 0
    output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    retrieved_ids: list[str] = Field(default_factory=list)
    # The answerer's reply was unusable (D60): scored incorrect, never judged
    no_answer: bool = False
    no_answer_reason: str | None = None


class RunSummary(Model):
    run_hash: str
    run_name: str
    arm_factor: str
    arm_kind: str
    config: dict[str, Any]
    n_questions: int
    metrics: dict[str, float]
    per_category: dict[str, dict[str, float]]
    latency_p50_ms: float
    latency_p95_ms: float
    cost_usd: float
    index_size_mb: float
    ingest_seconds: float
    started_at: str
    finished_at: str
    git_commit: str | None = None
    env_profile: str = ""

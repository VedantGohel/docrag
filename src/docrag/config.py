"""Configuration for DocRAG.

Two layers:

* :class:`Settings` - environment-driven runtime settings (API keys, paths, spend ceiling),
  loaded with pydantic-settings from ``.env`` / the process environment.
* :class:`PipelineConfig` - the full experimental pipeline definition loaded from
  ``configs/base.yaml`` with optional overlay files (``configs/ablations/*.yaml``).

Every pipeline component is selected through :class:`PipelineConfig`; nothing in the source
hardcodes a model name, chunk size, or top-k. Unknown keys fail loudly. A run is identified by
:meth:`PipelineConfig.run_hash`, the SHA-256 of the canonical JSON of the *functional* config
(``run.name`` / ``run.notes`` / ``run.arm_kind`` are excluded because they do not change results).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_CONFIG = REPO_ROOT / "configs" / "base.yaml"  # free API tiers
PAID_BASE_CONFIG = REPO_ROOT / "configs" / "base_paid.yaml"  # original Claude + gpt-5-mini stack
# The value .env.example ships with; require_edgar_user_agent() refuses it.
EDGAR_USER_AGENT_PLACEHOLDER = "DocRAG research Your Name your.email@example.com"
ABLATIONS_DIR = REPO_ROOT / "configs" / "ablations"
# What the API serves by default (D70): an overlay on base.yaml equal to the top_k_12 arm.
SERVE_CONFIG = REPO_ROOT / "configs" / "serve.yaml"
# The offline sample (D70): three synthetic filings, served with the stub models (no keys).
SAMPLE_CONFIG = REPO_ROOT / "configs" / "sample.yaml"

# Fields that never influence results and are excluded from the run hash.
NON_FUNCTIONAL_RUN_FIELDS = {"name", "notes", "arm_kind", "reference"}


class StrictModel(BaseModel):
    """Base for all config models: unknown keys are an error."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --------------------------------------------------------------------------------------
# Runtime settings (environment)
# --------------------------------------------------------------------------------------


class Settings(BaseSettings):
    """Runtime settings read from ``.env`` and the environment.

    All keys are documented in ``.env.example``.
    """

    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    mistral_api_key: str | None = None
    gemini_api_key: str | None = None
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    # Only needed for configs/base_paid.yaml
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    hf_token: str | None = None

    docrag_spend_ceiling_usd: float = 25.0
    # Ceilings per model family inside the total, as JSON, e.g. {"google": 11}. Kept as a
    # string: pydantic-settings would merge a dict from the environment with the one in
    # .env instead of replacing it. Read it with spend_family_ceilings().
    docrag_spend_ceiling_by_family_usd: str = "{}"
    # Who writes to the spend and usage ledgers: "local" here, one origin per Kaggle session
    # run. Origins never share counters, so ledgers from different machines merge exactly.
    docrag_ledger_origin: str = "local"
    # Required for EDGAR downloads (SEC fair access asks for "Name contact-email"); no default,
    # so no personal address ships with the code. See require_edgar_user_agent().
    docrag_edgar_user_agent: str | None = None
    docrag_edgar_max_rps: float = 8.0

    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    docrag_data_dir: Path = Path("data")
    docrag_results_dir: Path = Path("results")
    docrag_models_dir: Path = Path("models")
    docrag_cache_dir: Path = Path("data/cache")
    # Where indexes live (index/, vision/, qdrant/). Default: under <data>/processed. Point it
    # at a scratch directory to build a throwaway index that cannot be mistaken for a real one.
    docrag_index_dir: Path | None = None

    docrag_device: str = "auto"
    docrag_log_level: str = "INFO"
    docrag_log_json: bool = False
    docrag_api_concurrency: int = 4
    # Time zone used when telling the user when a quota resets (IANA name)
    docrag_display_tz: str = "Asia/Kolkata"
    # GPU offload: how to call the Kaggle CLI (its token lives in ~/.kaggle, never read here)
    # and the Kaggle user; empty = read from `kaggle config view`.
    docrag_kaggle_cli: str = "uvx --with six kaggle@latest"
    docrag_kaggle_username: str | None = None

    @field_validator(
        "qdrant_url",
        "qdrant_api_key",
        "anthropic_api_key",
        "openai_api_key",
        "gemini_api_key",
        "mistral_api_key",
        "hf_token",
        "docrag_index_dir",
        "docrag_edgar_user_agent",
        "docrag_kaggle_username",
        mode="before",
    )
    @classmethod
    def _empty_to_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    def spend_family_ceilings(self) -> dict[str, float]:
        try:
            data = json.loads(self.docrag_spend_ceiling_by_family_usd or "{}")
            return {str(k): float(v) for k, v in data.items()}
        except (ValueError, AttributeError, TypeError) as e:
            raise ValueError(
                "DOCRAG_SPEND_CEILING_BY_FAMILY_USD must be a JSON object of family -> USD, "
                f'e.g. {{"google": 11}}; got {self.docrag_spend_ceiling_by_family_usd!r}'
            ) from e

    def require_edgar_user_agent(self) -> str:
        """The EDGAR User-Agent from ``.env``, or a clear error if it is missing or unchanged."""
        ua = (self.docrag_edgar_user_agent or "").strip()
        if not ua:
            raise ValueError(
                "DOCRAG_EDGAR_USER_AGENT is not set. SEC EDGAR requires a descriptive User-Agent "
                'with a contact email. Add it to .env, e.g. DOCRAG_EDGAR_USER_AGENT="DocRAG '
                'research Your Name you@your-domain.org".'
            )
        if ua == EDGAR_USER_AGENT_PLACEHOLDER:
            raise ValueError(
                "DOCRAG_EDGAR_USER_AGENT still has the placeholder from .env.example. Replace it "
                "with your own name and contact email."
            )
        if "@" not in ua:
            raise ValueError(
                "DOCRAG_EDGAR_USER_AGENT must contain a contact email ('Name email@domain'), as "
                "SEC EDGAR's fair-access policy requires."
            )
        return ua

    def _abs(self, p: Path) -> Path:
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def data_dir(self) -> Path:
        return self._abs(self.docrag_data_dir)

    @property
    def results_dir(self) -> Path:
        return self._abs(self.docrag_results_dir)

    @property
    def models_dir(self) -> Path:
        return self._abs(self.docrag_models_dir)

    @property
    def cache_dir(self) -> Path:
        return self._abs(self.docrag_cache_dir)

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def index_root(self) -> Path:
        """Parent of ``index/``, ``vision/`` and the embedded ``qdrant/`` store."""
        return self._abs(self.docrag_index_dir) if self.docrag_index_dir else self.processed_dir

    @property
    def page_images_dir(self) -> Path:
        return self.data_dir / "page_images"

    @property
    def eval_dir(self) -> Path:
        return self.data_dir / "eval"

    @property
    def runs_db(self) -> Path:
        return self.results_dir / "runs.duckdb"

    def api_key_for_env(self, env_name: str) -> str | None:
        """Resolve an API key by its environment variable name (e.g. ``OPENAI_API_KEY``)."""
        return getattr(self, env_name.lower(), None)

    def base_url_for_env(self, env_name: str | None) -> str | None:
        if not env_name:
            return None
        return getattr(self, env_name.lower(), None)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# --------------------------------------------------------------------------------------
# Pipeline configuration (YAML)
# --------------------------------------------------------------------------------------

ParserName = Literal["docling", "pymupdf_text"]
TableRepr = Literal["markdown", "html", "markdown_summary", "linearized"]
ChartHandling = Literal["none", "caption", "vlm_table", "vlm_table_summary"]
ChunkStrategy = Literal["fixed", "layout", "parent", "semantic"]
RetrievalMode = Literal["dense", "sparse", "hybrid"]
QueryTransform = Literal["none", "rewrite", "hyde", "multi_query"]
PipelineName = Literal["A", "B", "C"]
ProviderName = Literal["anthropic", "openai_compatible", "stub"]
ThinkingMode = Literal["none", "adaptive", "budget"]
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]
MaxTokensParam = Literal["max_tokens", "max_completion_tokens"]
# How a JSON answer is requested from an openai_compatible endpoint:
#   json_schema - response_format {"type": "json_schema", ...} (server-side schema)
#   json_object - response_format {"type": "json_object"} + the schema appended to the system prompt
#   prompt      - no response_format; the schema is appended to the system prompt only
# The reply is always validated locally against the pydantic schema.
StructuredOutputMode = Literal["json_schema", "json_object", "prompt"]


class RunConfig(StrictModel):
    name: str = "base"
    seed: int = 42
    notes: str = ""
    arm_kind: Literal["ablation", "baseline", "base"] = "ablation"
    # Another arm file (stem) this arm is compared with instead of base: it must differ from
    # that arm in exactly one factor (e.g. the vision retriever, compared with pipeline_B)
    reference: str | None = None


class CorpusConfig(StrictModel):
    manifest: str = "data/raw/manifest.json"
    limit: int | None = None
    max_pages_per_doc: int | None = None


class IngestConfig(StrictModel):
    parser: ParserName = "docling"
    dpi: int = Field(200, ge=72, le=400)
    table_repr: TableRepr = "markdown_summary"
    chart_handling: ChartHandling = "vlm_table"
    chart_vlm: str = "chart_vlm"
    table_summarizer: str = "table_llm"
    prompt_version: str = "v1"
    min_figure_area_px: int = 40000
    docling_table_mode: Literal["fast", "accurate"] = "fast"
    layout_version: str = "v3"  # bump when layout.py parsing logic or the PDFs change
    min_table_rows_for_summary: int = 2
    # Undo UTF-8-rendered-as-Windows-1252 damage when the cached layout parse is loaded
    # (see ingest/textrepair.py). Part of the parse signature, not of the layout signature.
    repair_mojibake: bool = True
    # Tables and figures enriched at once (D45). Not part of any signature: the same calls are
    # made and cached under the same keys for any value; each provider's
    # limits.max_concurrency still bounds what is in flight.
    workers: int = Field(1, ge=1)


class ChunkingConfig(StrictModel):
    strategy: ChunkStrategy = "layout"
    chunk_tokens: int = Field(512, ge=32)
    overlap_tokens: int = Field(64, ge=0)
    parent_tokens: int = Field(2048, ge=128)
    semantic_threshold: float = Field(0.35, ge=0.0, le=1.0)
    tokenizer: str = "cl100k_base"

    @model_validator(mode="after")
    def _overlap_lt_chunk(self) -> ChunkingConfig:
        if self.overlap_tokens >= self.chunk_tokens:
            raise ValueError("chunking.overlap_tokens must be smaller than chunk_tokens")
        return self


class EmbedderSelection(StrictModel):
    name: str = "bge-m3"
    batch_size: int = Field(8, ge=1)
    max_length: int = Field(1024, ge=64)


class RetrievalConfig(StrictModel):
    mode: RetrievalMode = "hybrid"
    top_k: int = Field(5, ge=1)
    candidate_k: int = Field(40, ge=1)
    rrf_k: int = Field(60, ge=1)
    rerank: bool = True
    reranker: str = "bge-reranker-v2-m3"
    rerank_top_n: int = Field(20, ge=1)
    query_transform: QueryTransform = "none"
    multi_query_n: int = Field(3, ge=1)
    transform_model: str = "transform_llm"


class VisionConfig(StrictModel):
    embedder: str = "colsmol-256m"
    top_k_pages: int = Field(3, ge=1)
    batch_size: int = Field(2, ge=1)
    max_docs: int | None = None
    doc_ids: list[str] | None = None  # explicit subset for CPU-only hosts (overrides max_docs)
    image_max_side: int = Field(1024, ge=256)


class GenerationConfig(StrictModel):
    model: str = "answerer"
    max_context_tokens: int = Field(6000, ge=256)
    include_page_crops: bool = True
    max_crops: int = Field(3, ge=0)
    prompt_version: str = "v1"
    temperature: float = Field(0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(1024, ge=16)


class PlanningConfig(StrictModel):
    """Assumptions used ONLY by ``docrag quota-plan`` to project API calls and tokens.

    Nothing in the pipeline reads them, so they are excluded from the run hash.
    """

    goldset_size: int = Field(150, ge=1)  # verified questions the sweep is planned for
    candidates: int = Field(260, ge=1)  # candidates proposed by the question generator
    # Upper bound on the share of questions with a string answer (the only ones the LLM judges)
    judged_share: float = Field(0.4, ge=0.0, le=1.0)
    # Share of goldset questions whose filing is in the pipeline B/C document subset (D12)
    vision_subset_share: float = Field(0.25, gt=0.0, le=1.0)
    judge_validation_sample: int = Field(50, ge=0)
    chart_label_sample: int = Field(40, ge=0)
    # Expected output tokens per call, including thinking tokens where a model always thinks.
    # Input tokens are measured (tables, prompts) or bounded from the config (context budget).
    output_tokens: dict[str, int] = Field(
        default_factory=lambda: {
            "figure_reading": 1200,
            "table_summary": 120,
            "question_generation": 1500,
            "answer": 200,
            "query_transform": 120,
            "judge": 300,
        }
    )
    # Daily request limits to show in the "what if the limit is lower" table
    rpd_scenarios: list[int] = Field(default_factory=lambda: [1000, 500, 250, 100, 20])
    # Durations used by `docrag next` and the index plan (measured on this machine unless noted)
    layout_seconds_per_page: float = Field(5.5, gt=0)  # Docling FAST, PROGRESS.md layout log
    rerender_seconds_per_filing: float = Field(15.0, gt=0)  # Chromium print (Phase 1: ~9 s)
    colsmol_seconds_per_page: float = Field(45.0, gt=0)  # PROGRESS.md D12: 30-60 s/page
    review_minutes_per_candidate: float = Field(1.5, gt=0)  # your estimate; adjust
    chart_label_minutes_per_chart: float = Field(3.0, gt=0)
    judge_label_minutes_per_answer: float = Field(1.0, gt=0)
    # After the re-parse: switch ingest.repair_mojibake off when corpus-stats reports at most
    # this many repaired elements (it was 39,783 before the encoding fix)
    repair_off_max_elements: int = Field(100, ge=0)
    # The gate before the sweep (`docrag gate`): usable credit per model family at the
    # provider (after tax), and the share of the remaining balance the projection must leave
    provider_credit_usd: dict[str, float] = Field(default_factory=dict)
    gate_headroom: float = Field(0.15, ge=0.0, lt=1.0)
    # GPU offload (Kaggle T4, fp32) throughput used by the index plan until a Kaggle run has
    # reported measured numbers (`docrag embed-import` stores them). Assumptions, not measured.
    gpu_tokens_per_s: dict[str, float] = Field(
        default_factory=lambda: {"bge-m3": 2000.0, "bge-small": 20000.0, "e5-base": 8000.0}
    )
    gpu_seconds_per_page: float = Field(1.0, gt=0)
    reranker_seconds_per_pair: float | None = Field(None, gt=0)  # set by a measurement


class OffloadConfig(StrictModel):
    """Computing the embeddings on a GPU elsewhere (``docrag embed-export`` -> Kaggle notebook ->
    ``docrag embed-import``). Excluded from the run hash: the same models, revisions, texts and
    settings give the same vectors wherever they are computed, which the import checks by
    recomputing a sample on this machine."""

    dir: str = "gpu_offload"  # relative: under DOCRAG_DATA_DIR
    shard_texts: int = Field(4000, ge=1)  # texts per parquet shard
    shard_pages: int = Field(100, ge=1)  # page images per vision shard
    gpu_batch_size: int = Field(32, ge=1)
    gpu_vision_batch_size: int = Field(4, ge=1)
    # a page embedder spread over the GPUs (device_map auto: ColQwen2.5 in float32 over two
    # T4s) holds about half its weights on each, next to the activations: fewer pages at once
    gpu_vision_batch_size_spread: int = Field(2, ge=1)
    # Kaggle GPU sessions end at 12 h: stop starting new shards after this many hours
    time_budget_hours: float = Field(11.0, gt=0)
    validate_texts: int = Field(200, ge=0)  # per text model, recomputed on CPU at import
    validate_pages: int = Field(5, ge=0)
    min_cosine: float = Field(0.9999, gt=0.0, le=1.0)
    # float16/bfloat16 page vectors (the dtype vision-bench selected when float32 did not run)
    # against the CPU's float32: the minimum over the sampled pages of the mean patch cosine
    min_cosine_half: float = Field(0.995, gt=0.0, le=1.0)
    # pages whose float16 vectors are NaN/inf are recomputed in float32 on the CPU (slow);
    # past this many (over reruns) the page step stops instead
    max_cpu_fallback_pages: int = Field(40, ge=0)
    kaggle_dataset: str = "docrag-embed-input"
    kaggle_kernel: str = "docrag-embed"
    kaggle_accelerator: str = "NvidiaTeslaT4"
    # Tried in order when the default PyPI torch wheel sees no GPU on the Kaggle machine
    torch_index_urls: list[str] = Field(
        default_factory=lambda: [
            "https://download.pytorch.org/whl/cu126",
            "https://download.pytorch.org/whl/cu128",
        ]
    )


class EvalConfig(StrictModel):
    goldset: str = "data/eval/goldset.jsonl"
    judge: str = "judge"
    question_generator: str = "question_generator"
    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    numeric_default_tolerance: float = Field(0.01, ge=0.0)
    # Questions evaluated at once. 1 = strictly sequential. Results are the same for any value
    # (not part of the run hash); API calls are bounded per provider by the models'
    # limits.max_concurrency and rate limits, local retrieval (GPU) runs one question at a time.
    workers: int = Field(1, ge=1)


class RateLimitConfig(StrictModel):
    """Rate limits of ONE model on the provider's plan, plus how to react to HTTP 429.

    ``null`` means "no such limit". The limits are enforced client-side by a file-based limiter
    shared by every process of this checkout (``data/cache/usage``). They never influence
    results and are excluded from the run hash.
    """

    rps: float | None = Field(None, gt=0)  # requests per second
    rpm: int | None = Field(None, ge=1)  # requests per minute
    rpd: int | None = Field(None, ge=1)  # requests per quota day
    tpm: int | None = Field(None, ge=1)  # tokens (input + output) per minute
    tpd: int | None = Field(None, ge=1)  # tokens per quota day
    tpmo: int | None = Field(None, ge=1)  # tokens per calendar month
    # Set to true once the numbers above were checked in the provider's console. Until then
    # `docrag status` and the quota plan flag them as unconfirmed.
    confirmed: bool = False
    daily_reset_time: str = "00:00"  # HH:MM, in daily_reset_tz, when rpd/tpd reset
    daily_reset_tz: str = "UTC"  # IANA zone; monthly limits reset on the 1st in this zone
    # HTTP 429 handling
    max_retries: int = Field(6, ge=0)  # per-minute 429s retried before stopping
    backoff_initial_s: float = Field(2.0, gt=0)  # used when the provider sends no Retry-After
    backoff_max_s: float = Field(60.0, gt=0)
    max_wait_s: float = Field(120.0, gt=0)  # a longer Retry-After is treated as a quota stop
    # A 429 body matching one of these (case-insensitive regex) means the daily / monthly quota is
    # used up: stop cleanly, never retry. Anything else is a per-minute limit.
    daily_quota_patterns: list[str] = Field(default_factory=list)
    monthly_quota_patterns: list[str] = Field(default_factory=list)
    # Optional regex with one group: seconds to wait, when the provider puts it in the 429 body
    retry_after_body_pattern: str | None = None
    # HTTP statuses that mean "billing or budget exhausted" (e.g. Mistral's 402 for no credits,
    # monthly budget or spending limit): stop cleanly, never retry.
    billing_stop_status_codes: list[int] = Field(default_factory=list)
    # The key is on a paid plan (e.g. Gemini prepaid): served calls are billed at the configured
    # prices, and check-models reports "usable (paid plan)" instead of testing for free mode.
    paid: bool = False
    # Token estimates used to pace tpm BEFORE the provider reports real usage
    chars_per_token_estimate: float = Field(4.0, gt=0)
    image_tokens_estimate: int = Field(1000, ge=0)
    # Parallel calls (``eval.workers`` > 1). At most ``max_concurrency`` requests are in flight
    # at once per concurrency group: the provider account, i.e. the model's family unless
    # ``concurrency_group`` says otherwise. Every model of a group must agree on the number.
    # A per-minute 429 halves the group's current limit and pauses the whole group for the
    # Retry-After; successes raise it again by one step per window, up to this maximum.
    max_concurrency: int = Field(1, ge=1)
    concurrency_group: str | None = None
    # Spend reservations: before a request is sent, its worst-case cost is reserved against the
    # spend ceilings. Input tokens are bounded by the UTF-8 bytes of the text (a token is at
    # least one byte) plus this many tokens per image; output by the request's token cap.
    image_tokens_max: int = Field(6000, ge=0)

    @field_validator("daily_reset_time")
    @classmethod
    def _valid_time(cls, v: str) -> str:
        datetime.strptime(v, "%H:%M")
        return v

    @field_validator("daily_reset_tz")
    @classmethod
    def _valid_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
        except (ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"unknown time zone {v!r}") from e
        return v

    @field_validator("daily_quota_patterns", "monthly_quota_patterns")
    @classmethod
    def _valid_patterns(cls, v: list[str]) -> list[str]:
        for pat in v:
            re.compile(pat)
        return v

    @field_validator("retry_after_body_pattern")
    @classmethod
    def _valid_retry_pattern(cls, v: str | None) -> str | None:
        if v is not None and re.compile(v).groups != 1:
            raise ValueError("retry_after_body_pattern needs exactly one capture group (seconds)")
        return v

    @property
    def has_limits(self) -> bool:
        return any(
            x is not None for x in (self.rps, self.rpm, self.rpd, self.tpm, self.tpd, self.tpmo)
        )


class PriceChange(StrictModel):
    """A published price change: from ``from_date`` (UTC, inclusive) these prices apply."""

    from_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    input_price_per_m: float = Field(..., ge=0.0)
    output_price_per_m: float = Field(..., ge=0.0)


class LLMModelConfig(StrictModel):
    """One LLM/VLM role. Provider differences are expressed as fields here, never as
    ``if provider_name == ...`` branches in the client."""

    provider: ProviderName
    model: str
    family: str
    api_key_env: str | None = None
    base_url: str | None = None  # openai_compatible endpoint; wins over base_url_env
    base_url_env: str | None = None
    input_price_per_m: float = Field(0.0, ge=0.0)
    output_price_per_m: float = Field(0.0, ge=0.0)
    # Dated price changes (e.g. a promotional price that ends); the spend ledger uses the price
    # of the day of the call
    price_changes: list[PriceChange] = Field(default_factory=list)
    max_tokens: int = Field(1024, ge=1)
    # anthropic provider
    thinking: ThinkingMode = "none"
    effort: EffortLevel | None = None
    thinking_budget: int | None = None
    # request shaping (openai_compatible)
    temperature_supported: bool = True  # false: never send `temperature`
    max_tokens_param: MaxTokensParam = "max_completion_tokens"
    structured_output: StructuredOutputMode = "json_schema"
    reasoning_effort: str | None = None  # sent as `reasoning_effort` when set
    # Extra output tokens for models that think before answering: added to the token cap of
    # every request, because thinking counts against the same cap as the answer.
    reasoning_reserve_tokens: int = Field(0, ge=0)
    # image input
    supports_images: bool = True
    image_max_side: int | None = Field(None, ge=64)  # downscale larger images before sending
    max_images: int | None = Field(
        None, ge=1
    )  # provider cap per request (exceeding it is an error)
    max_image_bytes: int | None = Field(None, ge=1024)  # provider cap per encoded image
    # free-tier rate limits and 429 handling (not part of the run hash)
    limits: RateLimitConfig = Field(default_factory=RateLimitConfig)

    @property
    def usage_key(self) -> str:
        """Key of this model's quota bucket and usage-ledger rows (``family/model``)."""
        return f"{self.family}/{self.model}"

    @property
    def concurrency_group(self) -> str:
        """Provider account whose in-flight requests share ``limits.max_concurrency``."""
        return self.limits.concurrency_group or self.family


class EmbedderModelConfig(StrictModel):
    hf_id: str
    dim: int = Field(..., ge=1)
    normalize: bool = True
    query_prefix: str = ""
    doc_prefix: str = ""


class RerankerModelConfig(StrictModel):
    hf_id: str
    max_length: int = Field(1024, ge=64)


class VisionEmbedderModelConfig(StrictModel):
    hf_id: str
    backend: Literal["colpali", "stub"] = "colpali"
    arch: Literal["idefics3", "qwen2", "qwen2_5", "paligemma"] = "idefics3"
    dim: int = Field(128, ge=1)
    # On a GPU: the weights' dtype (the CPU always runs float32) and the placement: "single" =
    # one GPU, "auto" = spread over every visible GPU (a model too large for one T4 in fp32).
    # Vectors from another dtype are cached apart (vision_namespace).
    cuda_dtype: Literal["float32", "float16", "bfloat16"] = "float32"
    device_map: Literal["single", "auto"] = "single"


class ModelsConfig(StrictModel):
    """Registry of every model the pipeline may use.

    ``embedders`` / ``rerankers`` / ``vision_embedders`` are fixed sub-registries; every other
    key is an LLM entry (validated as :class:`LLMModelConfig`).
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    embedders: dict[str, EmbedderModelConfig]
    rerankers: dict[str, RerankerModelConfig]
    vision_embedders: dict[str, VisionEmbedderModelConfig]

    @model_validator(mode="after")
    def _validate_llm_entries(self) -> ModelsConfig:
        extra = self.model_extra or {}
        for key, val in list(extra.items()):
            if not isinstance(val, LLMModelConfig):
                try:
                    extra[key] = LLMModelConfig.model_validate(val)
                except Exception as e:
                    raise ValueError(f"models.{key}: invalid LLM entry: {e}") from e
        groups: dict[str, tuple[str, int]] = {}
        for key in sorted(extra):
            m = extra[key]
            group = m.concurrency_group
            first = groups.setdefault(group, (key, m.limits.max_concurrency))
            if first[1] != m.limits.max_concurrency:
                raise ValueError(
                    f"models.{key} and models.{first[0]} share the concurrency group '{group}' "
                    f"but set limits.max_concurrency to {m.limits.max_concurrency} and {first[1]}"
                )
        return self

    def llm(self, key: str) -> LLMModelConfig:
        extra = self.model_extra or {}
        if key not in extra:
            raise KeyError(f"models.{key} is not defined in the config (known: {sorted(extra)})")
        val = extra[key]
        return val if isinstance(val, LLMModelConfig) else LLMModelConfig.model_validate(val)

    def llm_keys(self) -> list[str]:
        return sorted(self.model_extra or {})


class PipelineConfig(StrictModel):
    run: RunConfig = Field(default_factory=RunConfig)
    corpus: CorpusConfig = Field(default_factory=CorpusConfig)
    ingest: IngestConfig = Field(default_factory=IngestConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedder: EmbedderSelection = Field(default_factory=EmbedderSelection)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    pipeline: PipelineName = "A"
    vision: VisionConfig = Field(default_factory=VisionConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    eval: EvalConfig = Field(default_factory=EvalConfig)
    planning: PlanningConfig = Field(default_factory=PlanningConfig)
    offload: OffloadConfig = Field(default_factory=OffloadConfig)
    models: ModelsConfig

    # -- cross references -------------------------------------------------------------
    @model_validator(mode="after")
    def _check_references(self) -> PipelineConfig:
        if self.embedder.name not in self.models.embedders:
            raise ValueError(f"embedder.name={self.embedder.name!r} not in models.embedders")
        if self.retrieval.rerank and self.retrieval.reranker not in self.models.rerankers:
            raise ValueError(
                f"retrieval.reranker={self.retrieval.reranker!r} not in models.rerankers"
            )
        if self.vision.embedder not in self.models.vision_embedders:
            raise ValueError(
                f"vision.embedder={self.vision.embedder!r} not in models.vision_embedders"
            )
        for ref in (
            self.generation.model,
            self.eval.judge,
            self.eval.question_generator,
            self.ingest.chart_vlm,
            self.ingest.table_summarizer,
            self.retrieval.transform_model,
        ):
            try:
                self.models.llm(ref)
            except KeyError as e:
                raise ValueError(str(e)) from e
        if self.retrieval.top_k > self.retrieval.candidate_k:
            raise ValueError("retrieval.top_k cannot exceed retrieval.candidate_k")
        # Roles that share a model share one quota bucket, so their limits must agree.
        by_bucket: dict[str, tuple[str, RateLimitConfig]] = {}
        for role in self.models.llm_keys():
            m = self.models.llm(role)
            first = by_bucket.setdefault(m.usage_key, (role, m.limits))
            if first[1] != m.limits:
                raise ValueError(
                    f"models.{role}.limits differs from models.{first[0]}.limits although both "
                    f"use {m.usage_key}; one model has one set of limits"
                )
        return self

    # -- convenience accessors ---------------------------------------------------------
    @property
    def embedder_model(self) -> EmbedderModelConfig:
        return self.models.embedders[self.embedder.name]

    @property
    def reranker_model(self) -> RerankerModelConfig:
        return self.models.rerankers[self.retrieval.reranker]

    @property
    def vision_embedder_model(self) -> VisionEmbedderModelConfig:
        return self.models.vision_embedders[self.vision.embedder]

    @property
    def answerer_model(self) -> LLMModelConfig:
        return self.models.llm(self.generation.model)

    def assert_generator_differs_from_answerer(self) -> None:
        """The eval-question generator must be a different model family from the answerer.

        A circular eval (same family proposes and answers) invalidates the whole study.
        """
        gen = self.models.llm(self.eval.question_generator)
        ans = self.models.llm(self.generation.model)
        if gen.family == ans.family or gen.model == ans.model:
            raise ValueError(
                "Circular eval: question_generator family "
                f"{gen.family!r}/{gen.model!r} must differ from answerer "
                f"{ans.family!r}/{ans.model!r}"
            )

    def assert_judge_differs_from_answerer(self) -> None:
        """The LLM judge must be a different model family from the answerer.

        A judge from the answerer's own family tends to prefer that family's phrasing and
        errors (self-preference), which biases every judge-based number.
        """
        judge = self.models.llm(self.eval.judge)
        ans = self.models.llm(self.generation.model)
        if judge.family == ans.family or judge.model == ans.model:
            raise ValueError(
                "Self-judging eval: judge family "
                f"{judge.family!r}/{judge.model!r} must differ from answerer "
                f"{ans.family!r}/{ans.model!r}"
            )

    def assert_eval_families(self) -> None:
        """Both family rules; called at the start of every evaluation stage."""
        self.assert_generator_differs_from_answerer()
        self.assert_judge_differs_from_answerer()

    # -- hashing -----------------------------------------------------------------------
    def functional_dict(self) -> dict[str, Any]:
        d = self.model_dump(mode="json")
        d["run"] = {k: v for k, v in d["run"].items() if k not in NON_FUNCTIONAL_RUN_FIELDS}
        for role in self.models.llm_keys():  # rate limits pace calls; they never change results
            d["models"][role].pop("limits", None)
        d["eval"].pop("workers", None)  # how many questions run at once, not what they return
        d["ingest"].pop("workers", None)  # how many enrichment calls run at once, likewise
        d.pop("planning", None)  # quota-plan assumptions; the pipeline never reads them
        d.pop("offload", None)  # where embeddings are computed, not what they are
        return d

    def canonical_json(self) -> str:
        return json.dumps(self.functional_dict(), sort_keys=True, separators=(",", ":"))

    def run_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()[:16]

    def layout_signature(self) -> str:
        """Hash of the factors that determine the raw *layout parse* (no LLM enrichment)."""
        d = self.functional_dict()
        keep = {
            "corpus": d["corpus"],
            "parser": d["ingest"]["parser"],
            "dpi": d["ingest"]["dpi"],
            "docling_table_mode": d["ingest"]["docling_table_mode"],
            "layout_version": d["ingest"]["layout_version"],
        }
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]

    def parse_signature(self) -> str:
        """Hash of the factors that determine *parsing* output (independent of chunking)."""
        d = self.functional_dict()
        ingest = {k: v for k, v in d["ingest"].items() if k not in ("table_repr", "chart_handling")}
        ingest["chart_vlm_model"] = d["models"][self.ingest.chart_vlm]["model"]
        ingest["table_summarizer_model"] = d["models"][self.ingest.table_summarizer]["model"]
        keep = {"corpus": d["corpus"], "ingest": ingest}
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]

    def index_signature(self) -> str:
        """Hash of the factors that determine the *text index* (arms can share indexes).

        Includes the parse signature, because chunks embed the enrichment (figure readings,
        table summaries): an index must not outlive a change of the enrichment models. Whether
        the index was built with the offline stub embedder is kept apart by ``index_dir``.
        """
        d = self.functional_dict()
        keep = {
            "corpus": d["corpus"],
            "ingest": d["ingest"],
            "parse_signature": self.parse_signature(),
            "chunking": d["chunking"],
            "embedder": d["embedder"],
            "embedder_model": d["models"]["embedders"][self.embedder.name],
        }
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]

    def vision_index_signature(self) -> str:
        d = self.functional_dict()
        keep = {
            "corpus": d["corpus"],
            "dpi": d["ingest"]["dpi"],
            "repair_mojibake": d["ingest"]["repair_mojibake"],  # page texts shown with images
            "vision": {
                k: v for k, v in d["vision"].items() if k in ("embedder", "max_docs", "doc_ids")
            },
            "vision_model": d["models"]["vision_embedders"][self.vision.embedder],
        }
        return hashlib.sha256(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------
# Loading / overlaying
# --------------------------------------------------------------------------------------


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` (dicts merge, everything else replaces)."""
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for k, v in override.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    return data


def expand_dotted(flat: Mapping[str, Any]) -> dict[str, Any]:
    """``{"retrieval.top_k": 3}`` -> ``{"retrieval": {"top_k": 3}}``."""
    out: dict[str, Any] = {}
    for key, val in flat.items():
        parts = key.split(".")
        cur = out
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        cur[parts[-1]] = val
    return out


def load_config(
    base: str | Path = DEFAULT_BASE_CONFIG,
    overrides: list[str | Path] | None = None,
    inline: Mapping[str, Any] | None = None,
) -> PipelineConfig:
    """Load ``base`` then overlay each override file, then ``inline`` (dotted keys allowed)."""
    data = load_yaml(base)
    for ov in overrides or []:
        data = deep_merge(data, load_yaml(ov))
    if inline:
        data = deep_merge(data, expand_dotted(inline))
    return PipelineConfig.model_validate(data)


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, Mapping):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def diff_factors(a: PipelineConfig, b: PipelineConfig) -> list[str]:
    """Dotted paths of every functional field that differs between two configs."""
    fa, fb = flatten(a.functional_dict()), flatten(b.functional_dict())
    return sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))


# Ablation factor groups: an arm may only change keys within ONE of these groups.
FACTOR_GROUPS: dict[str, tuple[str, ...]] = {
    "chunking": ("chunking.strategy",),
    "table_repr": ("ingest.table_repr",),
    "chart_handling": ("ingest.chart_handling",),
    "embedder": ("embedder.name",),
    "retrieval_mode": ("retrieval.mode",),
    "reranker": ("retrieval.rerank",),
    "query_transform": ("retrieval.query_transform",),
    "pipeline": ("pipeline",),
    "top_k": ("retrieval.top_k",),
    # the generator arm swaps in models.generator_alt (used by no other run) with its own
    # reasoning reserve (configs/ablations/generator_alt.yaml, PROGRESS.md D60)
    "generator": ("generation.model", "models.generator_alt.reasoning_reserve_tokens"),
    "vision_embedder": ("vision.embedder",),
}


def ablation_factor(base: PipelineConfig, arm: PipelineConfig) -> str:
    """Return the single factor group an arm varies, or raise if it varies more than one."""
    changed = diff_factors(base, arm)
    if not changed:
        raise ValueError(f"arm {arm.run.name!r} does not differ from base")
    groups = {g for g, keys in FACTOR_GROUPS.items() if any(c in keys for c in changed)}
    unknown = [c for c in changed if not any(c in keys for keys in FACTOR_GROUPS.values())]
    if unknown:
        raise ValueError(f"arm {arm.run.name!r} changes non-factor keys: {unknown}")
    if len(groups) != 1:
        raise ValueError(
            f"arm {arm.run.name!r} varies {len(groups)} factors {sorted(groups)}; must be exactly 1"
        )
    return groups.pop()


def arm_factor(
    base: Path,
    base_cfg: PipelineConfig,
    arm: PipelineConfig,
    inline: dict[str, Any] | None = None,
) -> str:
    """The factor an arm varies: against base, or against its ``run.reference`` arm."""
    if arm.run.arm_kind == "baseline":
        return "baseline"
    if arm.run.reference:
        ref_file = ABLATIONS_DIR / f"{arm.run.reference}.yaml"
        if not ref_file.exists():
            raise ValueError(f"arm {arm.run.name!r}: reference arm file {ref_file} not found")
        return ablation_factor(load_config(base, [ref_file], inline), arm)
    return ablation_factor(base_cfg, arm)


def list_ablation_files(directory: str | Path = ABLATIONS_DIR) -> list[Path]:
    return sorted(Path(directory).glob("*.yaml"))

"""Table enrichment: LLM summary indexed as a separate vector pointing at the same element."""

from __future__ import annotations

from docrag.config import PipelineConfig
from docrag.generate.llm import LLMClient, Message, get_llm
from docrag.generate.prompts import get_prompt
from docrag.schemas import Element

MAX_TABLE_CHARS = 6000


class TableSummarizer:
    def __init__(self, cfg: PipelineConfig, stub: bool = False) -> None:
        self.cfg = cfg
        self.version = cfg.ingest.prompt_version
        self.llm: LLMClient = get_llm(
            cfg.models.llm(cfg.ingest.table_summarizer), self.version, stub=stub
        )
        self.min_rows = cfg.ingest.min_table_rows_for_summary

    def wants(self, el: Element) -> bool:
        return (
            bool(el.table_markdown) and (el.n_rows or 0) >= self.min_rows and (el.n_cols or 0) >= 2
        )

    def summarize(self, el: Element) -> tuple[str, float, bool]:
        """Return ``(summary, cost_usd, was_cached)``."""
        table = (el.table_markdown or "")[:MAX_TABLE_CHARS]
        section = " > ".join(el.section_path) or "unknown section"
        user = get_prompt(self.version, "table_summary_user").format(section=section, table=table)
        resp = self.llm.complete(
            [Message.user(user)],
            system=get_prompt(self.version, "table_summary_system"),
            namespace="table_summary",
            temperature=0.0,
        )
        return resp.text.strip(), resp.usage.cost_usd, resp.cached

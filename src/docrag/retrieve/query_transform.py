"""Query transforms: none | rewrite | HyDE | multi-query (LLM-backed, cached)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from docrag.config import PipelineConfig
from docrag.generate.llm import LLMClient, Message, get_llm
from docrag.generate.prompts import get_prompt
from docrag.schemas import Usage


class MultiQuery(BaseModel):
    queries: list[str] = Field(default_factory=list)


class QueryTransformer:
    def __init__(self, cfg: PipelineConfig, stub: bool = False) -> None:
        self.cfg = cfg
        self.mode = cfg.retrieval.query_transform
        self.n = cfg.retrieval.multi_query_n
        self.version = cfg.generation.prompt_version
        self.stub = stub
        self.llm: LLMClient | None = None
        if self.mode != "none":
            self.llm = get_llm(
                cfg.models.llm(cfg.retrieval.transform_model), self.version, stub=stub
            )

    def transform(self, question: str) -> tuple[list[str], Usage]:
        """Return ``(queries, usage)``. The original question is always included for
        multi_query; rewrite/hyde replace it."""
        if self.mode == "none" or self.llm is None:
            return [question], Usage()
        if self.stub:
            if self.mode == "multi_query":
                return [question] + [
                    f"{question} (variant {i + 1})" for i in range(self.n)
                ], Usage()
            return [question], Usage()
        system = get_prompt(self.version, "rewrite_system")
        if self.mode == "rewrite":
            resp = self.llm.complete(
                [Message.user(get_prompt(self.version, "rewrite_user").format(question=question))],
                system=system,
                namespace="qt",
                temperature=0.0,
            )
            q = resp.text.strip().strip('"')
            return [q or question], resp.usage
        if self.mode == "hyde":
            resp = self.llm.complete(
                [Message.user(get_prompt(self.version, "hyde_user").format(question=question))],
                system=system,
                namespace="qt",
                temperature=0.0,
            )
            return [resp.text.strip() or question], resp.usage
        if self.mode == "multi_query":
            resp = self.llm.complete(
                [
                    Message.user(
                        get_prompt(self.version, "multi_query_user").format(
                            question=question, n=self.n
                        )
                    )
                ],
                system=system,
                schema=MultiQuery,
                namespace="qt",
                temperature=0.0,
            )
            extra = [q.strip() for q in resp.parsed.queries if q.strip()][: self.n]
            return [question, *extra], resp.usage
        raise ValueError(f"unknown query_transform {self.mode}")

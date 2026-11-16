"""LLM judge for open (string) answers, with an offline stub for tests."""

from __future__ import annotations

from pydantic import BaseModel

from docrag.config import PipelineConfig
from docrag.eval.metrics import string_match
from docrag.generate.llm import LLMClient, Message, get_llm
from docrag.generate.prompts import get_prompt
from docrag.schemas import Usage


class JudgeVerdict(BaseModel):
    correct: bool
    rationale: str = ""


class Judge:
    def __init__(self, cfg: PipelineConfig, stub: bool = False) -> None:
        self.cfg = cfg
        self.stub = stub
        self.version = cfg.generation.prompt_version
        self.llm: LLMClient = get_llm(cfg.models.llm(cfg.eval.judge), self.version, stub=stub)
        self.model_id = self.llm.cfg.model

    def judge(
        self, question: str, gold: str, predicted: str, tolerance: float | None
    ) -> tuple[bool, str, Usage]:
        """Return ``(correct, rationale, usage)``."""
        if self.stub:
            ok = string_match(predicted, gold)
            return ok, "stub: normalised containment", Usage()
        tol = tolerance if tolerance is not None else self.cfg.eval.numeric_default_tolerance
        user = get_prompt(self.version, "judge_user").format(
            question=question, gold=gold, predicted=predicted, tolerance=tol
        )
        resp = self.llm.complete(
            [Message.user(user)],
            system=get_prompt(self.version, "judge_system"),
            schema=JudgeVerdict,
            namespace="judge",
            temperature=0.0,
        )
        verdict: JudgeVerdict = resp.parsed
        return bool(verdict.correct), verdict.rationale, resp.usage

"""Answer generation: context assembly (text + table HTML + page/figure images) and a
structured answer with mandatory element_id citations."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from docrag.config import PipelineConfig
from docrag.generate.llm import ImagePart, LiveReply, LLMClient, Message, TextPart, get_llm
from docrag.generate.prompts import get_prompt
from docrag.index.chunking import Tokenizer
from docrag.ingest.figures import load_png
from docrag.ingest.render import page_image_path
from docrag.retrieve.router import Retriever
from docrag.schemas import Answer, Element, RetrievedItem, Usage
from docrag.utils.paths import resolve_stored_path


class AnswerSchema(BaseModel):
    answer: str = ""
    citations: list[str] = Field(default_factory=list)
    refused: bool = False
    reasoning: str = ""


class AnswerText:
    """The ``answer`` string of a structured reply, decoded while the reply still arrives (D80).

    ``answer`` is the schema's first field, so its text comes before the citations. A reply that
    starts any other way yields nothing here; the complete reply is parsed as always."""

    _START = re.compile(r'\s*(?:```(?:json)?\s*)?\{\s*"answer"\s*:\s*"')

    def __init__(self) -> None:
        self._raw = ""
        self._at: int | None = None  # of the first character not decoded yet
        self._ended = False

    def feed(self, piece: str) -> str:
        """The answer's text that this piece completes."""
        self._raw += piece
        if self._ended:
            return ""
        if self._at is None:
            m = self._START.match(self._raw)
            if m is None:
                return ""
            self._at = m.end()
        raw, i = self._raw, self._at
        while i < len(raw):
            if raw[i] == '"':
                self._ended = True
                break
            n = 1
            if raw[i] == "\\":  # an escape is decoded whole, a surrogate pair as one
                n = 6 if raw[i + 1 : i + 2] == "u" else 2
                if n == 6 and raw[i + 2 : i + 4].lower() in ("d8", "d9", "da", "db"):
                    n = 12
            if i + n > len(raw):
                break
            i += n
        done, self._at = raw[self._at : i], i
        try:
            return str(json.loads(f'"{done}"', strict=False))
        except ValueError:  # not valid JSON: leave it to the complete reply
            self._ended = True
            return ""


def context_tag(item: RetrievedItem) -> str:
    ids = item.element_ids
    if len(ids) == 1:
        return f"[element_id={ids[0]}]"
    if not ids:
        return f"[chunk={item.chunk_id}]"
    return "[element_ids=" + "; ".join(ids) + "]"


class Answerer:
    def __init__(self, cfg: PipelineConfig, retriever: Retriever, stub: bool = False) -> None:
        self.cfg = cfg
        self.retriever = retriever
        self.version = cfg.generation.prompt_version
        self.llm: LLMClient = get_llm(cfg.answerer_model, self.version, stub=stub)
        self.tok = Tokenizer(cfg.chunking.tokenizer)
        self.stub = stub

    def _element(self, eid: str) -> Element | None:
        idx = self.retriever.index
        return idx.elements.get(eid) if idx is not None else None

    def build_context(
        self, items: Sequence[RetrievedItem]
    ) -> tuple[str, list[RetrievedItem], list[ImagePart]]:
        budget = self.cfg.generation.max_context_tokens
        used_tokens = 0
        blocks: list[str] = []
        used: list[RetrievedItem] = []
        images: list[ImagePart] = []
        max_crops = self.cfg.generation.max_crops if self.cfg.generation.include_page_crops else 0
        supports_images = self.cfg.answerer_model.supports_images
        for it in items:
            text = self.retriever.text_of(it)
            if it.kind == "page" and not text.strip():
                text = "(page image)"
            block = f"{context_tag(it)} (doc {it.doc_id}, page {', '.join(map(str, it.pages)) or '?'}, {it.kind})\n{text}"
            n = self.tok.count(block)
            if used and used_tokens + n > budget:
                if it.kind == "page" and len(images) < max_crops:
                    block = f"{context_tag(it)} (doc {it.doc_id}, page {', '.join(map(str, it.pages))}, page image only)"
                    n = self.tok.count(block)
                else:
                    continue
            if n > budget and not used:
                ids = self.tok.encode(block)[: budget - 8]
                block = self.tok.decode(ids)
                n = len(ids)
            blocks.append(block)
            used.append(it)
            used_tokens += n
            if supports_images and len(images) < max_crops:
                img = self._image_for(it)
                if img is not None:
                    images.append(img)
        return "\n\n".join(blocks), used, images

    def _image_for(self, it: RetrievedItem) -> ImagePart | None:
        max_side = self.cfg.vision.image_max_side
        try:
            if it.kind == "page" and it.pages:
                p = page_image_path(it.doc_id, it.pages[0], self.cfg.ingest.dpi)
                return ImagePart(load_png(p, max_side)) if p.exists() else None
            if it.kind == "figure" and it.element_ids:
                el = self._element(it.element_ids[0])
                if el is not None and el.image_path:
                    p = resolve_stored_path(el.image_path)
                    return ImagePart(load_png(p, max_side)) if p.exists() else None
        except OSError:
            return None
        return None

    def answer(
        self, question: str, items: Sequence[RetrievedItem], live: LiveReply | None = None
    ) -> tuple[Answer, list[RetrievedItem]]:
        """The answer and the context it was given. ``live`` hears the raw reply as the model
        writes it; the answer and its citations are taken from the complete reply only."""
        context, used, images = self.build_context(items)
        if not used:
            return Answer(
                answer="No relevant context was retrieved.",
                citations=[],
                is_refusal=True,
                raw="",
                usage=Usage(),
            ), []
        user_text = get_prompt(self.version, "answer_user").format(
            question=question, context=context
        )
        parts: list[ImagePart | TextPart] = [*images, TextPart(user_text)]
        resp = self.llm.complete(
            [Message("user", parts)],
            system=get_prompt(self.version, "answer_system"),
            schema=AnswerSchema,
            max_tokens=self.cfg.generation.max_output_tokens,
            temperature=self.cfg.generation.temperature,
            namespace="answer",
            live=live,
        )
        parsed: AnswerSchema = resp.parsed
        return (
            Answer(
                answer=parsed.answer.strip(),
                citations=[c.strip() for c in parsed.citations if c and c.strip()],
                is_refusal=bool(parsed.refused),
                raw=resp.text,
                usage=resp.usage,
            ),
            used,
        )

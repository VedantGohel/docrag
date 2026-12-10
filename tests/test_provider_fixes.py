"""Provider fixes from the branch review, checked against the providers' documentation.

* Mistral reports exhausted credits, monthly budget or spending limits as HTTP 402: a clean
  billing stop, never retried, never a traceback.
* Thinking counts against the same token cap as the answer: reasoning models get a configured
  reserve on top of the stage's budget.
* Gemini's structured-output docs do not list ``$defs``/``$ref`` or ``default``: the schemas
  sent to any provider are inlined and default-free, and replies still validate locally.
* ``check-models`` probes each model with the call its most demanding role really makes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import openai
import pytest

from docrag.config import DEFAULT_BASE_CONFIG, LLMModelConfig, get_settings, load_config
from docrag.eval.generate_candidates import Proposals
from docrag.generate.answerer import AnswerSchema
from docrag.generate.llm import LLMClient, Message, _schema_dict, _stub_fill
from docrag.generate.model_check import check_models, text_probe
from docrag.ingest.figures import FigureExtraction
from docrag.utils.cache import ContentCache
from docrag.utils.usage import EXIT_CODE_QUOTA_STOP, BillingStop, QuotaStop
from tests.fakes import FakeOpenAI, completion, default_reply

MISTRAL_402 = {
    "object": "error",
    "message": "API budget exhausted.",
    "type": "payment_required",
    "code": "2303",
}


def _client(cfg: LLMModelConfig, fake: FakeOpenAI, monkeypatch: pytest.MonkeyPatch, tmp: Path):
    client = LLMClient(cfg, cache=ContentCache(directory=tmp / "llm-cache"))
    monkeypatch.setattr(client, "_get_openai_client", lambda: fake)
    return client


def _status_error(status: int, body: dict[str, Any]) -> Exception:
    request = httpx.Request("POST", "https://provider.test/v1/chat/completions")
    response = httpx.Response(status, json=body, request=request)
    return openai.APIStatusError(body["message"], response=response, body=body)


# ---------------------------------------------------------------------------------------
# Config reflects the provider docs
# ---------------------------------------------------------------------------------------


def test_free_stack_reasoning_settings_follow_the_provider_docs() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    small, large = cfg.models.llm("answerer"), cfg.models.llm("generator_alt")
    # Mistral Small 4 accepts only "none" or "high"; Large 4 rejects "none" and defaults to high
    assert small.reasoning_effort == "none" and small.reasoning_reserve_tokens == 0
    assert large.reasoning_effort in ("low", "medium", "high")
    assert large.reasoning_reserve_tokens >= 1024
    for role in ("chart_vlm", "question_generator", "judge"):
        gemini = cfg.models.llm(role)
        # gemini-3.5-flash-lite thinks at "minimal" by default; "low" would raise it
        assert gemini.reasoning_effort in (None, "minimal")
        assert gemini.reasoning_reserve_tokens > 0  # thinking shares the output cap
    for role in ("answerer", "table_llm", "transform_llm", "generator_alt"):
        m = cfg.models.llm(role)
        assert m.limits.billing_stop_status_codes == [402]
        # Mistral bills API use (no free API access per its docs): real list prices, so the
        # spend ledger and ceiling meter it
        assert m.input_price_per_m > 0 and m.output_price_per_m > 0


# ---------------------------------------------------------------------------------------
# HTTP 402: billing stop
# ---------------------------------------------------------------------------------------


def test_402_is_a_clean_billing_stop_and_never_retried(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_time: Any
) -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG).models.llm("table_llm")

    def before(kwargs: dict[str, Any]) -> None:
        raise _status_error(402, MISTRAL_402)

    fake = FakeOpenAI(before=before)
    client = _client(cfg, fake, monkeypatch, tmp_path)
    with pytest.raises(BillingStop) as exc:
        client.complete([Message.user("summarise this table")])
    assert isinstance(exc.value, QuotaStop)  # the CLI turns it into exit code 3, not a traceback
    assert "HTTP 402" in str(exc.value) and "API budget exhausted." in str(exc.value)
    assert "rerun the same command to continue" in str(exc.value)
    assert len(fake.requests) == 1 and fake_time.sleeps == []


def test_402_without_the_config_entry_stays_an_ordinary_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    judge = load_config(DEFAULT_BASE_CONFIG).models.llm("judge")
    cfg = judge.model_copy(
        update={"limits": judge.limits.model_copy(update={"billing_stop_status_codes": []})}
    )

    def before(kwargs: dict[str, Any]) -> None:
        raise _status_error(402, MISTRAL_402)

    client = _client(cfg, FakeOpenAI(before=before), monkeypatch, tmp_path)
    with pytest.raises(Exception) as exc:
        client.complete([Message.user("x")])
    assert not isinstance(exc.value, QuotaStop)


def test_cli_exits_with_code_3_on_a_billing_stop(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import docrag.cli as cli
    import docrag.ingest.pipeline as pipeline

    def refused(*args: Any, **kwargs: Any) -> None:
        raise BillingStop("mistral-small-2603", 402, "API budget exhausted.")

    monkeypatch.setattr(pipeline, "ingest_corpus", refused)
    monkeypatch.setattr(sys, "argv", ["docrag", "ingest"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == EXIT_CODE_QUOTA_STOP
    out = capsys.readouterr()
    assert "HTTP 402" in out.out and "Traceback" not in out.out + out.err


# ---------------------------------------------------------------------------------------
# Reasoning reserve
# ---------------------------------------------------------------------------------------


def test_reasoning_reserve_is_added_to_the_stage_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    base = load_config(DEFAULT_BASE_CONFIG)
    large = base.models.llm("generator_alt")
    fake = FakeOpenAI()
    client = _client(large, fake, monkeypatch, tmp_path)
    client.complete(
        [Message.user("[element_id=A_2024:p1:text0] (doc A_2024, page 1, text)\nRevenue rose.\n")],
        schema=AnswerSchema,
        max_tokens=base.generation.max_output_tokens,
        temperature=0.0,
    )
    (req,) = fake.requests
    assert req["max_tokens"] == base.generation.max_output_tokens + large.reasoning_reserve_tokens
    assert req["reasoning_effort"] == large.reasoning_effort
    small = base.models.llm("answerer")
    fake2 = FakeOpenAI()
    _client(small, fake2, monkeypatch, tmp_path).complete([Message.user("q")], max_tokens=1024)
    assert (
        fake2.requests[0]["max_tokens"] == 1024 and fake2.requests[0]["reasoning_effort"] == "none"
    )


def test_reserve_is_part_of_the_cache_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    large = load_config(DEFAULT_BASE_CONFIG).models.llm("generator_alt")
    fake = FakeOpenAI()
    _client(large, fake, monkeypatch, tmp_path).complete([Message.user("q")])
    more = large.model_copy(update={"reasoning_reserve_tokens": large.reasoning_reserve_tokens + 1})
    _client(more, fake, monkeypatch, tmp_path).complete([Message.user("q")])
    assert len(fake.requests) == 2


def test_a_reply_cut_off_by_thinking_names_the_knobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    large = load_config(DEFAULT_BASE_CONFIG).models.llm("generator_alt")
    fake = FakeOpenAI(reply=lambda kw: '{"answer": "Revenue ro')
    monkeypatch.setattr(
        fake.chat.completions,
        "create",
        lambda **kw: (fake.requests.append(kw), completion('{"answer": "Revenue ro'))[1],
    )
    client = _client(large, fake, monkeypatch, tmp_path)
    with pytest.raises(Exception) as exc:
        client.complete([Message.user("q")], schema=AnswerSchema, namespace="answer")
    message = str(exc.value)
    assert "reasoning_reserve_tokens" in message and "generation.max_output_tokens" in message


# ---------------------------------------------------------------------------------------
# Portable schemas
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("model", [Proposals, AnswerSchema, FigureExtraction])
def test_schemas_sent_to_providers_are_inlined_and_default_free(model: Any) -> None:
    schema = _schema_dict(model)
    assert schema is not None
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and '"default"' not in text
    # still strict: every object closes its properties and requires all of them
    stack: list[Any] = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                assert node["additionalProperties"] is False
                assert set(node["required"]) == set(node["properties"])
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def test_inlined_nested_schema_still_describes_the_items() -> None:
    schema = _schema_dict(Proposals)
    assert schema is not None
    item = schema["properties"]["items"]["items"]
    assert item["type"] == "object" and {"question", "answer", "gold_element_ids"} <= set(
        item["properties"]
    )
    filled = _stub_fill(schema, "Elements: - X_2024:p1:table0 [table] Revenue")
    assert Proposals.model_validate(filled).items  # a reply shaped by it validates locally


# ---------------------------------------------------------------------------------------
# check-models probes the real calls
# ---------------------------------------------------------------------------------------


def test_text_probe_uses_each_models_most_demanding_role() -> None:
    cfg = load_config(DEFAULT_BASE_CONFIG)
    what, _, system, schema, max_tokens = text_probe(
        cfg, ["chart_vlm", "judge", "question_generator"]
    )
    assert schema is Proposals and "question" in what
    what, messages, system, schema, max_tokens = text_probe(
        cfg, ["answerer", "table_llm", "transform_llm"]
    )
    assert schema is AnswerSchema and max_tokens == cfg.generation.max_output_tokens
    assert system and "element_id" in messages[0].parts[0].text  # type: ignore[union-attr]
    # the generator arm's model is probed as an answerer too (no stage uses it otherwise)
    assert text_probe(cfg, ["generator_alt"])[3] is AnswerSchema
    assert text_probe(cfg, ["table_llm"])[0] == "minimal JSON"


def test_check_models_flags_a_cut_off_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")
    get_settings.cache_clear()
    cfg = load_config(DEFAULT_BASE_CONFIG)
    large = cfg.models.llm("generator_alt").model
    small = cfg.models.llm("answerer").model

    class Truncating(FakeOpenAI):
        def _create(self, **kwargs: Any) -> Any:
            self.requests.append(kwargs)
            text = default_reply(kwargs)
            resp = completion(text)
            if kwargs["model"] == large and "image_url" not in json.dumps(kwargs["messages"]):
                resp.choices[0].finish_reason = "length"
            return resp

    fake = Truncating(models=[{"id": large}, {"id": small}])
    fake.chat.completions.create = fake._create  # type: ignore[attr-defined]

    def factory(model_cfg: LLMModelConfig) -> LLMClient:
        return _client(model_cfg, fake, monkeypatch, tmp_path)

    result = check_models(cfg, probe=True, max_calls=10, client_factory=factory)
    by_model = {m.cfg.model: m for m in result.models}
    assert by_model[large].text_ok is False
    assert any("CUT OFF" in n for n in by_model[large].notes)
    assert by_model[small].text_ok is True
    assert any("answer prompt" in n for n in by_model[small].notes)
    assert result.calls_made <= 10


def test_cli_exits_with_code_2_when_the_spend_ceiling_is_crossed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import docrag.cli as cli
    import docrag.ingest.pipeline as pipeline
    from docrag.utils.cost import SpendCeilingExceeded

    def over(*args: Any, **kwargs: Any) -> None:
        raise SpendCeilingExceeded("Spend $0.01 exceeds ceiling $0.00; aborting.")

    monkeypatch.setattr(pipeline, "ingest_corpus", over)
    monkeypatch.setattr(sys, "argv", ["docrag", "ingest"])
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == cli.EXIT_CODE_SPEND_CEILING == 2
    out = capsys.readouterr()
    assert "STOPPED: Spend $0.01 exceeds ceiling $0.00" in out.out
    assert "Traceback" not in out.out + out.err

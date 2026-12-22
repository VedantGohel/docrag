"""The API's warm-up (``DOCRAG_WARM_UP``, D78, D84): one retrieval, then the answer model's client.
It runs before the service reports ready, only when asked, and never generates anything."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import docrag.api.main as main
from docrag.config import DEFAULT_BASE_CONFIG, SERVE_CONFIG, load_config
from docrag.generate.llm import WarmUp


class FakeRetriever:
    def __init__(self) -> None:
        self.asked: list[str] = []
        self.index = None
        self.state = main.AppState()
        self.client_at: list[tuple[int, bool]] = []  # retrievals done, and ready, at its warm-up

    def retrieve(self, question: str) -> Any:
        self.asked.append(question)
        return None


@pytest.fixture
def built(monkeypatch: pytest.MonkeyPatch) -> FakeRetriever:
    """``AppState.load`` with the serving default's config and a fake retriever."""
    import docrag.generate.answerer as answerer
    import docrag.retrieve.router as router

    retriever = FakeRetriever()
    monkeypatch.setattr(router, "build_retriever", lambda cfg, stub=False: retriever)

    def warm_up() -> WarmUp:
        retriever.client_at.append((len(retriever.asked), retriever.state.ready))
        return WarmUp(load_s=4.0, request_s=0.126)

    fake = SimpleNamespace(llm=SimpleNamespace(warm_up=warm_up))
    monkeypatch.setattr(answerer, "Answerer", lambda cfg, r, stub=False: fake)
    monkeypatch.setenv("DOCRAG_STUB", "1")
    monkeypatch.delenv("DOCRAG_ARM", raising=False)
    monkeypatch.delenv("DOCRAG_CONFIG", raising=False)
    return retriever


@pytest.mark.parametrize("wanted", [True, False])
def test_load_warms_up_before_ready_only_when_asked(
    built: FakeRetriever, monkeypatch: pytest.MonkeyPatch, wanted: bool
) -> None:
    if wanted:
        monkeypatch.setenv("DOCRAG_WARM_UP", "1")
    else:
        monkeypatch.delenv("DOCRAG_WARM_UP", raising=False)
    state = built.state
    state.load()
    assert state.ready and state.error is None
    assert built.asked == ([main.WARM_UP_QUERY] if wanted else [])
    assert (state.warm_up_s is not None) is wanted
    # the client comes last, so its connection is as new as it can be at the first question
    assert built.client_at == ([(1, False)] if wanted else [])
    said = {"load_s": 4.0, "request_s": 0.13, "error": None}
    assert state.client_warm_up == (said if wanted else None)


def test_the_warm_up_skips_a_query_transform_that_would_call_a_model() -> None:
    state = main.AppState()
    state.cfg = load_config(
        DEFAULT_BASE_CONFIG, [SERVE_CONFIG], {"retrieval.query_transform": "rewrite"}
    )
    retriever = FakeRetriever()
    state.retriever = retriever
    assert state.warm_up() is None
    assert retriever.asked == []
    # the serving default has no transform, so it does warm up
    state.cfg = load_config(DEFAULT_BASE_CONFIG, [SERVE_CONFIG])
    took = state.warm_up()
    assert took is not None and took >= 0
    assert retriever.asked == [main.WARM_UP_QUERY]

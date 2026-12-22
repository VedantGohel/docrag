"""The search prepared while the question is typed (PROGRESS.md D80): it is the served search and
nothing else, it never holds up a preview or an answer, and it is never kept without a bound."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from docrag.api.preview import preview_pages
from docrag.api.search import FirstStage, ServedSearch
from docrag.eval.runner import ensure_indexes
from docrag.ingest.pipeline import ingest_corpus
from docrag.retrieve.rerank import rerank
from docrag.retrieve.router import RetrievalOutput, build_retriever
from docrag.schemas import RetrievedItem
from tests.test_integration import _cfg, corpus  # noqa: F401  (fixture re-export)

torch = pytest.importorskip("torch")
LAYERS = 6


def until(what: Callable[[], object], timeout_s: float = 5.0) -> None:
    end = time.monotonic() + timeout_s
    while not what():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.002)


class Layer(torch.nn.Module):  # type: ignore[misc,name-defined]
    def __init__(self, n: int, owner: Reranker) -> None:
        super().__init__()
        self.n, self.owner = n, [owner]  # in a list: not a submodule

    def forward(self, x: Any) -> Any:
        self.owner[0].entered(self.n)
        return torch.sin(x * (self.n + 2)) + x


class Reranker:
    """A cross-encoder in miniature: a torch model with a list of layers, scoring in one batch.
    ``hold`` stops it inside a layer until the test calls ``release``."""

    model_id = "tiny"

    def __init__(self) -> None:
        self.steps: list[tuple[str, int]] = []
        self.query = threading.local()
        self.holding: dict[int, threading.Event] = {}
        self.model = torch.nn.Module()
        self.model.encoder = torch.nn.ModuleList([Layer(i, self) for i in range(LAYERS)])
        self.fail: Exception | None = None
        self.loads = 0

    def _load(self) -> Any:
        self.loads += 1
        return self.model

    def entered(self, layer: int) -> None:
        self.steps.append((self.query.text, layer))
        if gate := self.holding.get(layer):
            assert gate.wait(5)

    def hold(self, layer: int) -> None:
        self.holding[layer] = threading.Event()

    def release(self) -> None:
        for gate in self.holding.values():
            gate.set()
        self.holding = {}

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if self.fail is not None:
            raise self.fail
        self.query.text = query
        model = self._load()
        x = torch.tensor([float(sum(map(ord, query + t))) for t in texts]) / 1000
        for layer in model.encoder:
            x = layer(x)
        return [float(v) for v in x]


class Retriever:
    """The parts of the served retriever that ServedSearch uses."""

    def __init__(self, transform: str = "none") -> None:
        self.cfg = SimpleNamespace(retrieval=SimpleNamespace(query_transform=transform))
        self.reranker = Reranker()
        self.retrieved: list[str] = []
        self.first_stages: list[tuple[str, ...]] = []

    def _text_candidates(self, queries: Sequence[str]) -> list[RetrievedItem]:
        self.first_stages.append(tuple(queries))
        return [
            RetrievedItem(
                chunk_id=f"c{i}",
                doc_id="D",
                pages=[i + 1],
                score=1 / (i + 1),
                rank=i + 1,
                source="hybrid",
            )
            for i in range(8)
        ]

    def retrieve(self, question: str) -> RetrievalOutput:
        self.retrieved.append(question)
        cands = self._text_candidates([question])
        texts = [f"text of {c.chunk_id}" for c in cands]
        items = rerank(cands, texts, question, self.reranker, 3)
        return RetrievalOutput(items, [question], candidates=cands)


@pytest.fixture
def served() -> Iterator[tuple[ServedSearch, Any]]:
    retriever = Retriever()
    search = ServedSearch(retriever, keep=2)  # type: ignore[arg-type]
    yield search, retriever
    retriever.reranker.release()
    search.close()


def ran(retriever: Any, question: str) -> list[int]:
    return [layer for q, layer in retriever.reranker.steps if q == question]


def idle(search: ServedSearch) -> bool:
    return search._run is None and search._next is None


def same(a: RetrievalOutput, b: RetrievalOutput) -> None:
    """Ids, order and scores to the last bit, and everything else an answer reads."""
    assert [i.model_dump() for i in a.items] == [i.model_dump() for i in b.items]
    assert [i.model_dump() for i in a.candidates] == [i.model_dump() for i in b.candidates]
    assert a.queries == b.queries and a.cost_usd == b.cost_usd == 0


@pytest.mark.integration
@pytest.mark.parametrize("pipeline", ["A", "C"])
def test_a_prepared_search_is_the_served_search(
    corpus: tuple[Path, Path],  # noqa: F811
    pipeline: str,
) -> None:
    """The real retriever over the synthetic corpus: prepared after a preview, or not at all,
    the result is that of a retriever this module never touched."""
    cfg = _cfg(*corpus, pipeline=pipeline)
    ingest_corpus(cfg, stub=True)
    ensure_indexes(cfg, stub=True)
    plain = build_retriever(cfg, stub=True)
    shared = build_retriever(cfg, stub=True)
    search = ServedSearch(shared)
    asked = ["How many manufacturing plants does Bolt operate?", "effective tax rate in 2024"]
    for question in asked:
        with search.previewing(question):
            assert preview_pages(shared, question) == preview_pages(plain, question)
        assert search.prepare(question)
        until(lambda q=question: q in search._kept)
        found = search.find(question)
        assert found.how == "ready" and found.output.items
        same(found.output, plain.retrieve(question))
        # the search kept from it is not changed by an answer that used it
        same(search.find(question).output, plain.retrieve(question))
    fresh = search.find("Who is Bolt's auditor?")
    assert fresh.how == "fresh"
    same(fresh.output, plain.retrieve("Who is Bolt's auditor?"))
    search.close()


def test_the_question_that_was_prepared_is_not_searched_again(served: Any) -> None:
    search, retriever = served
    search.prepare("what was revenue")
    until(lambda: "what was revenue" in search._kept)
    t0 = time.perf_counter()
    found = search.find("what was revenue")
    assert (time.perf_counter() - t0) < 0.05
    assert found.how == "ready" and found.search_ms > 0
    assert retriever.retrieved == ["what was revenue"]
    same(found.output, Retriever().retrieve("what was revenue"))
    # a text that differs in anything is another question
    assert search.find("what was revenue?").how == "fresh"
    assert retriever.retrieved == ["what was revenue", "what was revenue?"]


def test_a_question_asked_while_its_search_runs_joins_it(served: Any) -> None:
    search, retriever = served
    retriever.reranker.hold(2)
    search.prepare("what was revenue")
    until(lambda: ran(retriever, "what was revenue") == [0, 1, 2])
    found: list[Any] = []

    def answer() -> None:
        with search.answering():  # which would hold up a preparation nobody waits for
            found.append(search.find("what was revenue"))

    t = threading.Thread(target=answer)
    t.start()
    until(lambda: search._run is not None and search._run.answers == 1)
    with search.previewing("another visitor's text"):  # nor does this stop or pause it
        retriever.reranker.release()
        t.join(5)
    assert found and found[0].how == "joined" and found[0].search_ms > 0
    assert retriever.retrieved == ["what was revenue"]
    assert ran(retriever, "what was revenue") == list(range(LAYERS))
    same(found[0].output, Retriever().retrieve("what was revenue"))


def test_one_at_a_time_and_the_newest_text_wins(served: Any) -> None:
    search, retriever = served
    with search.previewing("what was revenue in"):
        for text in ("what was", "what was revenue", "what was revenue in"):
            assert search.prepare(text)
        time.sleep(0.05)
        assert retriever.retrieved == []  # not while a preview runs
    until(lambda: idle(search))
    assert retriever.retrieved == ["what was revenue in"]
    search.prepare("what was revenue in")  # known already
    until(lambda: idle(search))
    assert retriever.retrieved == ["what was revenue in"]


def test_a_preview_goes_first_and_the_search_then_goes_on(served: Any) -> None:
    search, retriever = served
    retriever.reranker.hold(1)
    search.prepare("what was revenue")
    until(lambda: ran(retriever, "what was revenue") == [0, 1])
    with search.previewing("what was revenue"):
        retriever.reranker.release()
        time.sleep(0.05)
        assert ran(retriever, "what was revenue") == [0, 1]  # the running layer, and no more
        time.sleep(0.3)
    until(lambda: "what was revenue" in search._kept)
    assert ran(retriever, "what was revenue") == list(range(LAYERS))  # each layer once
    assert search._kept["what was revenue"].search_ms < 200  # the search, not the preview's time
    same(search.find("what was revenue").output, Retriever().retrieve("what was revenue"))


@pytest.mark.parametrize("by", ["preview", "prepare", "answer"])
def test_a_changed_text_stops_the_old_search(served: Any, by: str) -> None:
    search, retriever = served
    retriever.reranker.hold(1)
    search.prepare("what was revenue")
    until(lambda: ran(retriever, "what was revenue") == [0, 1])
    new = "what was revenue in 2025"
    if by == "preview":
        with search.previewing(new):
            retriever.reranker.release()
    elif by == "prepare":
        search.prepare(new)
        retriever.reranker.release()
    else:
        t = threading.Thread(target=search.find, args=(new,))
        t.start()
        until(lambda: search._run is None or search._run.stop)
        retriever.reranker.release()
        t.join(5)
    if by == "prepare":  # a newer text took its place, for good
        until(lambda: idle(search))
        assert search.find(new).how == "ready" and ran(retriever, "what was revenue") == [0, 1]
    else:  # nothing newer to prepare: it starts over, and is right
        until(lambda: "what was revenue" in search._kept)
        assert ran(retriever, "what was revenue") == [0, 1, *range(LAYERS)]
    same(search.find("what was revenue").output, Retriever().retrieve("what was revenue"))


def test_an_interrupted_search_waits_until_the_typing_rests(
    served: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Previews of a text that is still being typed come every 250 ms: the old search must not
    start again between two of them."""
    search, retriever = served
    clock = [100.0]
    monkeypatch.setattr("docrag.api.search.time.monotonic", lambda: clock[0])
    retriever.reranker.hold(1)
    search.prepare("what was revenue")
    until(lambda: ran(retriever, "what was revenue") == [0, 1], timeout_s=0.5)
    for text in ("what was revenue i", "what was revenue in", "what was revenue in 2"):
        with search.previewing(text):
            retriever.reranker.release()
        clock[0] += 0.25
        time.sleep(0.03)
        assert retriever.retrieved == ["what was revenue"]
    clock[0] += 0.2  # 0.45 s after the last one
    with search._cv:
        search._cv.notify_all()  # the test's clock does not wake the worker
    monkeypatch.undo()
    until(lambda: "what was revenue" in search._kept)


def test_another_visitors_question_does_not_lose_a_waiting_text(served: Any) -> None:
    search, retriever = served
    with search.answering():
        search.prepare("the first visitor's text")
        assert search.find("the second visitor's question").how == "fresh"
    until(lambda: "the first visitor's text" in search._kept)
    with search.answering():
        search.prepare("the question itself")
        search.find("the question itself")
    time.sleep(0.05)
    assert retriever.retrieved.count("the question itself") == 1 and idle(search)


def test_the_reranker_loads_only_when_it_scores(served: Any) -> None:
    """With every score in the cache no model is needed, so none may be loaded (or fail to)."""
    search, retriever = served
    real = retriever.reranker.score
    retriever.reranker.score = lambda query, texts: [1.0] * len(texts)  # as from the cache
    assert search.find("what was revenue").how == "fresh"
    search.prepare("what was net income")
    until(lambda: "what was net income" in search._kept)
    assert retriever.reranker.loads == 0
    retriever.reranker.score = real
    search.find("what was the tax rate")
    assert retriever.reranker.loads == 1


def test_nothing_is_prepared_during_an_answer(served: Any) -> None:
    search, retriever = served
    with search.answering():
        assert search.find("the question").how == "fresh"
        search.prepare("the next question")
        time.sleep(0.05)  # the model is writing the answer
        assert retriever.retrieved == ["the question"]
    until(lambda: "the next question" in search._kept)


def test_only_the_last_searches_are_kept(served: Any) -> None:
    search, _ = served  # keep=2
    for text in ("one", "two", "three"):
        search.prepare(text)
        until(lambda t=text: t in search._kept)
    assert list(search._kept) == ["two", "three"]
    assert len(search.retriever._text_candidates._kept) == 2


def test_a_query_transform_is_never_paid_for_ahead_of_a_question() -> None:
    retriever = Retriever(transform="hyde")
    search = ServedSearch(retriever)  # type: ignore[arg-type]
    assert not search.can_prepare and search.prepare("what was revenue") is False
    time.sleep(0.02)
    assert retriever.retrieved == [] and search._worker is None
    assert search.find("what was revenue").how == "fresh"


def test_a_preparation_that_fails_is_the_answers_to_report(served: Any) -> None:
    search, retriever = served
    retriever.reranker.fail = RuntimeError("out of memory")
    search.prepare("what was revenue")
    until(lambda: idle(search))
    with pytest.raises(RuntimeError, match="out of memory"):
        search.find("what was revenue")
    retriever.reranker.fail = None
    assert search.find("what was revenue").how == "fresh"
    search.prepare("and net income")  # the worker is still there
    until(lambda: "and net income" in search._kept)


def test_closing_stops_the_worker_and_answers_still_work(served: Any) -> None:
    search, retriever = served
    retriever.reranker.hold(1)
    search.prepare("what was revenue")
    until(lambda: ran(retriever, "what was revenue") == [0, 1])
    worker = search._worker
    threading.Timer(0.05, retriever.reranker.release).start()
    search.close()
    assert worker is not None and not worker.is_alive()
    assert ran(retriever, "what was revenue") == [0, 1]
    assert search.find("what was revenue").how == "fresh"


def test_the_first_stage_runs_once_for_a_preview_its_preparation_and_its_answer(
    served: Any,
) -> None:
    search, retriever = served
    with search.previewing("what was revenue"):
        retriever._text_candidates(["what was revenue"])
    search.prepare("what was revenue")
    until(lambda: "what was revenue" in search._kept)
    search.find("what was revenue")
    assert retriever.first_stages == [("what was revenue",)]


def test_the_first_stage_is_shared_while_it_runs_and_a_failure_is_not_kept() -> None:
    gate, calls = threading.Event(), []

    def stage(queries: Sequence[str]) -> list[Any]:
        calls.append(tuple(queries))
        assert gate.wait(5)
        if len(calls) == 1:
            raise RuntimeError("the store went away")
        return ["a", "b"]

    first = FirstStage(stage)
    got: list[Any] = []

    def ask() -> None:
        try:
            got.append(first(["q"]))
        except RuntimeError as e:
            got.append(str(e))

    threads = [threading.Thread(target=ask) for _ in range(3)]
    for t in threads:
        t.start()
    until(lambda: calls)
    gate.set()
    for t in threads:
        t.join(5)
    # the caller that ran it sees the error; the others ran it again, once
    assert sorted(got, key=str) == [["a", "b"], ["a", "b"], "the store went away"]
    assert calls == [("q",)] * 2
    kept = first(["q"])
    kept.append("mine")
    assert first(["q"]) == ["a", "b"]

"""The served search, shared by previews, preparation and answers (PROGRESS.md D80).

An answer starts with the served retrieval, which reranks 20 candidates: about 3 s on a T4. When
the typing pauses, the demo page sends the text to ``POST /prepare`` and that same retrieval runs
in the background. If the question then asked is that text, ``find`` returns the finished result,
or waits for the running one instead of starting again. Any other question is retrieved as before.

What it never does:

* It never changes a result. A prepared search is ``Retriever.retrieve`` on the same text, run
  earlier: same ids, order and scores.
* It never pays. With a query transform (a model call), nothing is prepared.
* It never holds up a preview or another answer. One text is prepared at a time and the newest
  wins. It starts only while no preview or answer runs. The reranker stops between two of its
  layers for as long as one does. A preview or question for another text ends the preparation; it
  starts over once no preview has run for a moment, unless a newer text has taken its place.

Evaluation never uses this module.
"""

from __future__ import annotations

import functools
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from docrag.retrieve.router import RetrievalOutput, Retriever
from docrag.schemas import RetrievedItem
from docrag.utils.logging import get_logger

log = get_logger("docrag.api")

KEEP = 32  # prepared searches kept, and first stages; the oldest go first
REST_S = 0.4  # without a preview before an interrupted preparation starts over


class Superseded(Exception):
    """Raised inside a preparation whose text is no longer the newest."""


@dataclass
class Found:
    output: RetrievalOutput
    how: str  # "fresh": retrieved now; "ready": prepared before; "joined": waited for the rest
    search_ms: float  # how long that retrieval took, whenever it ran


@dataclass
class _Run:
    question: str
    done: threading.Event = field(default_factory=threading.Event)
    found: Found | None = None
    answers: int = 0  # answers waiting for it: from then on it is part of them
    stop: bool = False
    paused_s: float = 0.0  # while previews and other answers ran


class FirstStage:
    """``Retriever._text_candidates``, remembered for the last texts. The preview of a text, its
    preparation and its answer all start with this same search, so it runs once; a second caller
    meanwhile waits for the first."""

    def __init__(
        self, search: Callable[[Sequence[str]], list[RetrievedItem]], keep: int = KEEP
    ) -> None:
        self._search = search
        self._keep = keep
        self._kept: OrderedDict[tuple[str, ...], list[RetrievedItem]] = OrderedDict()
        self._running: dict[tuple[str, ...], threading.Event] = {}
        self._lock = threading.Lock()

    def __call__(self, queries: Sequence[str]) -> list[RetrievedItem]:
        key = tuple(queries)
        while True:
            with self._lock:
                if key in self._kept:
                    self._kept.move_to_end(key)
                    return list(self._kept[key])
                running = self._running.get(key)
                if running is None:
                    mine = self._running[key] = threading.Event()
                    break
            running.wait()  # then it is kept, or it failed and this caller tries itself
        try:
            out = self._search(queries)
            with self._lock:
                self._kept[key] = out
                while len(self._kept) > self._keep:
                    self._kept.popitem(last=False)
            return list(out)
        finally:
            with self._lock:
                self._running.pop(key, None)
            mine.set()


class ServedSearch:
    def __init__(self, retriever: Retriever, keep: int = KEEP) -> None:
        self.retriever = retriever
        self.can_prepare = retriever.cfg.retrieval.query_transform == "none"
        self._keep = keep
        self._cv = threading.Condition()
        self._kept: OrderedDict[str, Found] = OrderedDict()
        self._next: str | None = None
        self._again = False  # ``_next`` was interrupted: it waits for ``_rest_until``
        self._rest_until = 0.0
        self._run: _Run | None = None
        self._previews = 0
        self._answers = 0
        self._closing = False
        self._worker: threading.Thread | None = None
        self._preparing = threading.local()  # .run is set in the thread that prepares
        self._loading = threading.Lock()
        self._hooked: Any = None
        if not isinstance(retriever._text_candidates, FirstStage):
            retriever._text_candidates = FirstStage(  # type: ignore[method-assign]
                retriever._text_candidates, keep
            )
        reranker: Any = retriever.reranker
        if hasattr(reranker, "_load"):  # the real one; scores in the cache need no model
            reranker._load = functools.partial(self._load_reranker, reranker._load)

    # -- who is running ----------------------------------------------------------------
    @contextmanager
    def previewing(self, question: str) -> Iterator[None]:
        """Around a preview: preparation waits, and starts over later if it is for another text."""
        with self._cv:
            self._previews += 1
            self._interrupt(unless=question)
        try:
            yield
        finally:
            with self._cv:
                self._previews -= 1
                self._rest_until = time.monotonic() + REST_S
                self._cv.notify_all()

    @contextmanager
    def answering(self) -> Iterator[None]:
        """Around a whole answer: nothing is prepared meanwhile."""
        with self._cv:
            self._answers += 1
        try:
            yield
        finally:
            with self._cv:
                self._answers -= 1
                self._cv.notify_all()

    def _stop_run(self, unless: str) -> _Run | None:
        run = self._run
        if run is None or run.question == unless or run.answers or run.stop:
            return None
        run.stop = True
        self._cv.notify_all()
        return run

    def _interrupt(self, unless: str) -> None:
        """Stop a preparation for another text. That text may still be asked, by this visitor or
        by another one, so it goes back in the queue if nothing newer waits there."""
        stopped = self._stop_run(unless)
        if stopped is not None and self._next is None:
            self._next, self._again = stopped.question, True

    # -- preparing ---------------------------------------------------------------------
    def prepare(self, question: str) -> bool:
        """Retrieve ``question`` in the background as soon as nothing else runs. False if this
        configuration cannot (its query transform would call a model)."""
        if not self.can_prepare:
            return False
        with self._cv:
            self._stop_run(unless=question)
            run = self._run
            if question in self._kept or (run and run.question == question and not run.stop):
                self._next = None
                return True
            self._next, self._again = question, False
            self._cv.notify_all()
            if self._worker is None or not self._worker.is_alive():
                self._closing = False
                self._worker = threading.Thread(
                    target=self._work, name="search-preparer", daemon=True
                )
                self._worker.start()
        return True

    def _work(self) -> None:
        while True:
            with self._cv:
                while not self._closing and (wait := self._wait_s()) != 0:
                    self._cv.wait(wait)
                if self._closing or self._next is None:
                    return
                run = self._run = _Run(self._next)
                self._next = None
            self._preparing.run = run
            try:
                t0 = time.perf_counter()
                out = self.retriever.retrieve(run.question)
                took = time.perf_counter() - t0 - run.paused_s
                run.found = Found(out, "ready", took * 1000)
            except Superseded:
                log.debug("preparation stopped: the text has changed")
            except Exception:  # an answer to this text retrieves for itself and reports it
                log.warning("preparing a search failed", exc_info=True)
            finally:
                self._preparing.run = None
                with self._cv:
                    if run.found is not None:
                        self._kept[run.question] = run.found
                        while len(self._kept) > self._keep:
                            self._kept.popitem(last=False)
                    self._run = None
                    self._cv.notify_all()
                run.done.set()

    def _wait_s(self) -> float | None:
        """How long the worker still waits: 0 to start now, None until something changes."""
        if self._next is None or self._previews or self._answers:
            return None
        return max(0.0, self._rest_until - time.monotonic()) if self._again else 0.0

    def _load_reranker(self, load: Callable[[], Any]) -> Any:
        """The reranker's own ``_load``, once, whoever needs it first. A preparation can then stop
        between its layers. The hook does nothing in any other thread, and changes no number."""
        with self._loading:
            model = load()
            if model is not self._hooked:
                layers = _layers(model)
                for layer in layers:
                    layer.register_forward_pre_hook(self._between_layers)
                self._hooked = model
                log.info("a prepared search can stop between %d reranker layers", len(layers))
            return model

    def _between_layers(self, *_: Any) -> None:
        run: _Run | None = getattr(self._preparing, "run", None)
        if run is None or run.answers:
            return
        _finish_gpu_work()
        with self._cv:
            t0 = time.perf_counter()
            self._cv.wait_for(
                lambda: run.stop or run.answers or not (self._previews or self._answers)
            )
            run.paused_s += time.perf_counter() - t0
            if run.stop and not run.answers:
                raise Superseded

    # -- answering ---------------------------------------------------------------------
    def find(self, question: str) -> Found:
        """The served retrieval of ``question``: prepared, being prepared, or done now."""
        with self._cv:
            if self._next == question:
                self._next = None
            found = self._kept.get(question)
            if found is not None:
                self._kept.move_to_end(question)
                return found
            run = self._run
            if run is not None and run.question == question and not run.stop:
                run.answers += 1
                self._cv.notify_all()
            else:
                self._interrupt(unless=question)
                run = None
        if run is not None:
            run.done.wait()
            if run.found is not None:
                return Found(run.found.output, "joined", run.found.search_ms)
        t0 = time.perf_counter()
        out = self.retriever.retrieve(question)
        return Found(out, "fresh", (time.perf_counter() - t0) * 1000)

    def close(self, timeout_s: float = 5.0) -> None:
        """Stop preparing (server shutdown). ``find`` still works."""
        with self._cv:
            self._closing = True
            self._next = None
            self._stop_run(unless="")
            self._cv.notify_all()
            worker = self._worker
        if worker is not None:
            worker.join(timeout_s)


def _layers(model: Any) -> list[Any]:
    """The model's longest list of layers (a transformer's encoder), or the model itself."""
    import torch

    lists: list[list[Any]] = [
        list(m) for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m)
    ]
    return max(lists, key=len) if lists else [model]


def _finish_gpu_work() -> None:
    """Wait until the GPU has done what was sent to it. Its work is queued far ahead of the
    Python code, so without this a preview would wait behind a whole batch, not one layer."""
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()

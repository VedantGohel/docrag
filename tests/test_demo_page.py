"""How the demo page previews while someone types (PROGRESS.md D79) and how it asks (D80), in
headless Chromium with no server: the throttle, late results, the final text's own request,
the search prepared in a pause, the streamed answer, and the motion.

The page's own HTML is served from the test, `/retrieve` is answered by hand (each request waits
until the test answers it) and time stands still unless the test moves it, so nothing here
depends on how fast the machine is. CI's `e2e` job runs it with DOCRAG_E2E=1.
"""

from __future__ import annotations

import base64
import os
import urllib.parse
from collections.abc import Callable, Iterator
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("DOCRAG_E2E") != "1",
    reason="headless-browser test: set DOCRAG_E2E=1 (needs `playwright install chromium`)",
)

HTML = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
# Every /retrieve request waits in window.calls until window.answer; the texts sent to /prepare
# and /query are in window.prepared and window.asked. window.send adds an event to the answer
# stream and window.end ends it. window.motions has every animation the script started.
FAKE_FETCH = """
(() => {
  window.calls = [];
  window.asked = [];
  window.prepared = [];
  window.prepareStatus = 202;
  window.motions = [];
  const animate = Element.prototype.animate;
  Element.prototype.animate = function (frames, timing) {
    const a = animate.call(this, frames, timing);
    window.motions.push([this.dataset.key || this.className, a.effect.getComputedTiming().endTime]);
    return a;
  };
  let queue = [], reader = null;
  const push = (r) => { if (reader) { const go = reader; reader = null; go(r); } else queue.push(r); };
  window.send = (ev, d) => push({ done: false, value: new TextEncoder().encode(`event: ${ev}\ndata: ${JSON.stringify(d)}\n\n`) });
  window.end = () => push({ done: true });
  const read = () => queue.length ? Promise.resolve(queue.shift()) : new Promise((go) => { reader = go; });
  window.fetch = (url, opts) => {
    if (url.startsWith('/health')) return Promise.resolve(new Response(JSON.stringify({ ready: true, run_hash: 'x' })));
    if (url.startsWith('/query')) {
      window.asked.push(JSON.parse(opts.body).question); queue = []; reader = null;
      return Promise.resolve({ ok: true, body: { getReader: () => ({ read }) } });
    }
    if (url.startsWith('/prepare')) {
      window.prepared.push(JSON.parse(opts.body).question);
      return Promise.resolve({ ok: window.prepareStatus < 400, status: window.prepareStatus });
    }
    const q = new URL(url, location.href).searchParams.get('q');
    return new Promise((resolve, reject) => window.calls.push({ q, at: performance.now(), resolve, reject }));
  };
  window.answer = (i, pages) => {
    const c = window.calls[i];
    const d = { q: c.q, latency_ms: 5, pages: pages.map(([doc_id, page], k) => ({
      doc_id, page, rank: k + 1, score: 1 / (k + 1), chunk_id: `${doc_id}${page}`,
      element: { element_id: `${doc_id}:p${page}:t0`, type: 'table', bbox: { l: .1, t: .4, r: .9, b: .6 } } })) };
    // not a Response: its body is read at a moment of the browser's choosing; this is done
    // before the test's next step
    c.resolve({ ok: true, json: () => Promise.resolve(d) });
  };
  window.type = (text) => { const q = document.getElementById('q'); q.value = text; q.dispatchEvent(new Event('input')); };
})();
"""


class Page:
    """The demo page with the fake /retrieve and a clock that only the test moves."""

    def __init__(self, page: Any) -> None:
        self.page = page

    def type(self, text: str) -> None:
        self.page.evaluate("(t) => window.type(t)", text)

    def wait(self, ms: int) -> None:
        self.page.clock.run_for(ms)

    def sent(self) -> list[str]:
        return list(self.page.evaluate("() => window.calls.map((c) => c.q)"))

    def answer(self, i: int, *pages: tuple[str, int]) -> None:
        self.page.evaluate("([i, p]) => window.answer(i, p)", [i, [list(p) for p in pages]])

    def prepared(self) -> list[str]:
        return list(self.page.evaluate("() => window.prepared"))

    def enter(self) -> None:
        self.page.press("#q", "Enter")

    def send(self, event: str, **data: Any) -> None:
        self.page.evaluate("([ev, d]) => window.send(ev, d)", [event, data])

    def finish(self, *cited: tuple[str, int], **data: Any) -> None:
        """The last events of an answer that cites one table on each of these pages."""
        box = {"l": 0.2, "t": 0.5, "r": 0.8, "b": 0.7}
        ids = [f"{doc}:p{page}:t1" for doc, page in cited]
        answer: dict[str, Any] = {
            "answer": "$50,567 million",
            "is_refusal": False,
            "citations": ids,
            "ungrounded_citations": [],
            "cited_elements": [
                {"element_id": i, "doc_id": d, "page": n, "type": "table", "bbox": box}
                for i, (d, n) in zip(ids, cited, strict=True)
            ],
            "latency_ms": 7800,
            "retrieve_ms": 3100,
            "search": "fresh",
            "search_ms": 3100,
            "generate_ms": 4700,
            "model": {"output_tokens": 84},
            "cost_usd": 0.0004,
            "run_hash": "x",
        }
        self.send("answer", **{**answer, **data})
        self.send("done")
        self.page.evaluate("() => window.end()")

    def text(self, selector: str) -> str:
        return str(self.page.text_content(selector))

    def boxes(self) -> list[str]:
        """The classes of the boxes on the page in the viewer."""
        return list(
            self.page.evaluate(
                "() => [...document.querySelectorAll('.viewer:not(.under) rect')]"
                ".map((r) => r.getAttribute('class').replace(' draw', ''))"
            )
        )

    def marks(self) -> list[str]:
        return list(
            self.page.evaluate(
                "() => performance.getEntriesByType('mark').map((m) => m.name.split(':')[1])"
                ".filter((n) => n !== 'preview')"
            )
        )

    def motions(self) -> dict[str, float]:
        """What moved since the last call, and how long each takes, its delay included."""
        moved: dict[str, float] = {}
        for what, ms in self.page.evaluate("() => window.motions.splice(0)"):
            moved[what] = max(ms, moved.get(what, 0))  # a page and its card have the same key
        return moved

    def cards(self) -> list[str]:
        return list(
            self.page.evaluate(
                "() => [...document.querySelectorAll('.card')].map((c) => c.dataset.key)"
            )
        )

    def shown_page(self) -> str:
        """The page in the viewer once it has turned."""
        self.page.wait_for_function(
            "() => document.getElementById('viewerwrap').getAttribute('aria-busy') === 'false'"
        )
        return str(self.page.eval_on_selector("#viewerwrap .viewer", "(v) => v.dataset.key"))


Open = Callable[..., Page]


@pytest.fixture
def open_page() -> Iterator[Open]:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()

        def _open(motion: str = "no-preference", images: Any = None, still: bool = True) -> Page:
            page = browser.new_page(viewport={"width": 1280, "height": 800}, reduced_motion=motion)

            def serve(route: Any) -> None:
                path = urllib.parse.urlparse(route.request.url).path
                if path == "/":
                    route.fulfill(content_type="text/html", body=HTML.read_text(encoding="utf-8"))
                elif images is not None and "/page/" in path:
                    images(route, path)
                else:
                    route.fulfill(content_type="image/png", body=PNG)

            page.route("**/*", serve)
            page.add_init_script(FAKE_FETCH)
            if still:
                page.clock.install(time=0)
            page.goto("http://demo.test/")
            if still:
                page.clock.pause_at(10_000)
            return Page(page)

        yield _open
        browser.close()


A, B, C, D, E, F = (
    ("DOC_A", 1),
    ("DOC_B", 2),
    ("DOC_C", 3),
    ("DOC_D", 4),
    ("DOC_E", 5),
    ("DOC_F", 6),
)

CONTEXT = {
    "chunk_id": "c1",
    "doc_id": "DOC_A",
    "pages": [1],
    "kind": "table",
    "score": 0.5,
    "rank": 1,
    "element_ids": ["DOC_A:p1:t1"],
    "text_preview": "Unearned revenue",
}


def test_typing_asks_every_250_ms_and_always_for_the_final_text(open_page: Open) -> None:
    p = open_page()
    question = "what was the total unearned revenue in 2025"
    p.type("what was")
    p.wait(1000)
    assert p.sent() == []  # fewer than 3 words
    typed = [question[: i + 1] for i in range(len("what was "), len(question))]
    for text in typed:  # a key every 50 ms; each request comes back at once
        p.type(text)
        for n in range(len(p.sent())):
            p.answer(n, A, B)
        p.wait(50)
    seconds = 0.05 * len(typed)
    at = p.page.evaluate("() => window.calls.map((c) => c.at)")
    gaps = [b - a for a, b in pairwise(at)]
    assert all(250 <= g <= 300 for g in gaps), gaps  # while the typing goes on, not after it
    assert len(at) == pytest.approx(seconds / 0.25, abs=1.5)
    assert p.sent()[0] == "what was t"  # at the third word's first letter
    p.wait(5000)
    assert p.sent()[-1] == question and p.sent().count(question) == 1
    assert len(p.sent()) == len(set(p.sent()))  # no text is asked for twice


def test_one_request_at_a_time_then_only_the_newest_text(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    for text in ("one two three f", "one two three fo", "one two three four"):
        p.wait(400)
        p.type(text)
    assert p.sent() == ["one two three"]  # still in flight, however long it takes
    p.answer(0, A, B)
    # it was not cancelled: it shows though the text has moved on, and only the newest text follows
    assert p.cards() == ["DOC_A:1", "DOC_B:2"]
    assert p.sent() == ["one two three", "one two three four"]
    p.answer(1, C, B)
    assert p.cards() == ["DOC_C:3", "DOC_B:2"] and p.shown_page() == "DOC_C:3"
    p.type("one two three four ")  # the same question: nothing to ask or to show again
    p.wait(5000)
    assert len(p.sent()) == 2 and "5 ms" in p.text("#previewnote")


def test_a_late_result_never_replaces_a_newer_one(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A)
    assert p.cards() == ["DOC_A:1"]
    p.wait(300)
    p.type("one two three four")  # in flight...
    p.type("one two three")  # ...while the text goes back to one the page has in its cache
    p.answer(1, B)
    assert p.cards() == ["DOC_A:1"] and p.shown_page() == "DOC_A:1"
    p.type("one two three four")  # the late result was kept: no second request
    assert p.cards() == ["DOC_B:2"] and len(p.sent()) == 2

    p.wait(300)
    p.type("one two three four five")
    p.type("one")  # too short to preview: nothing that is still on its way may show
    p.answer(2, C)
    p.wait(1000)
    assert p.cards() == ["DOC_B:2"] and len(p.sent()) == 3
    assert p.page.text_content("#previewnote") == "type 3 words or more"


def test_enter_stops_every_preview_but_the_questions_own(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.type("one two three four")
    p.enter()
    p.answer(0, A)  # for a text that is not the question
    assert p.cards() == [] and p.page.evaluate("() => window.asked") == ["one two three four"]
    # the question's own goes as soon as the one before it is back, answer or no answer
    assert p.sent() == ["one two three", "one two three four"]
    p.answer(1, B)
    assert p.cards() == ["DOC_B:2"] and p.shown_page() == "DOC_B:2"

    q = open_page()
    q.type("one two three")
    q.enter()  # its own preview is on the way already
    q.wait(5000)
    q.answer(0, A)
    assert q.cards() == ["DOC_A:1"] and q.sent() == ["one two three"]

    r = open_page()
    r.type("one two three")
    r.answer(0, A)
    r.type("one two three four")  # due in 250 ms
    assert r.page.get_attribute("#previewnote", "aria-busy") == "true"
    r.enter()  # the question does not wait for its turn
    assert r.sent() == ["one two three", "one two three four"]
    r.answer(1, C)
    r.wait(5000)
    assert len(r.sent()) == 2 and r.cards() == ["DOC_C:3"]
    assert r.page.get_attribute("#previewnote", "aria-busy") == "false"
    r.type("one")  # nothing is on its way: a screen reader is told so
    assert r.page.get_attribute("#previewnote", "aria-busy") == "false"


def test_an_example_is_asked_once_and_gets_its_preview(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")  # in flight when the example is clicked
    example = p.page.locator("#examples button").first
    question = example.text_content()
    example.click()
    assert p.page.evaluate("() => window.asked") == [question]
    p.answer(0, A)
    assert p.cards() == [] and p.sent() == ["one two three", question]
    p.answer(1, B)
    assert p.cards() == ["DOC_B:2"]
    # while it is answered no other question can start
    assert p.page.locator("#examples button:not([disabled])").count() == 0
    p.page.evaluate("() => document.querySelectorAll('#examples button')[1].click()")
    p.enter()
    assert p.page.evaluate("() => window.asked") == [question]
    p.finish(B)
    p.page.wait_for_selector("#examples button:not([disabled])")
    p.enter()
    assert len(p.page.evaluate("() => window.asked")) == 2


def test_a_pause_in_the_typing_prepares_that_text_once(open_page: Open) -> None:
    p = open_page()
    question = "what was revenue in 2025"
    for i in range(1, len(question) + 1):  # 5 keys a second: no pause
        p.type(question[:i])
        p.wait(200)
    assert p.prepared() == []
    p.wait(199)
    assert p.prepared() == []
    p.wait(2)  # 400 ms after the last key
    assert p.prepared() == [question]
    p.type(question + " ")  # the same question
    p.wait(1000)
    assert p.prepared() == [question]
    p.type("what was")  # fewer than 3 words
    p.wait(1000)
    assert p.prepared() == [question]
    p.type(question)  # back again: the server may have dropped it meanwhile
    p.wait(1000)
    assert p.prepared() == [question] * 2
    p.type(question + " and 2024")
    p.wait(300)
    p.enter()  # asked before the pause was over: the answer searches for itself
    p.wait(1000)
    assert p.prepared() == [question] * 2
    assert p.page.evaluate("() => window.asked") == [question + " and 2024"]


def test_a_server_that_cannot_prepare_is_not_asked_again(open_page: Open) -> None:
    p = open_page()
    p.page.evaluate("() => { window.prepareStatus = 503; }")  # not ready yet: worth another try
    p.type("one two three")
    p.wait(500)
    p.type("one two three ")
    p.wait(500)
    assert p.prepared() == ["one two three"] * 2
    p.page.evaluate("() => { window.prepareStatus = 409; }")  # it would pay a model
    p.type("one two three four")
    p.wait(500)
    p.type("one two three four five")
    p.wait(500)
    assert p.prepared() == ["one two three"] * 2 + ["one two three four"]
    assert p.text("#err") == ""


def test_the_answer_shows_as_it_is_written(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.enter()
    p.send("status", stage="retrieving")
    p.send("retrieved", context=[], search="fresh", queries=[])
    p.send("status", stage="generating")
    assert p.text("#answer") == "" and "generating" in p.text("#stage")
    for piece in ("$50,", "56"):
        p.send("answer_delta", text=piece)
    assert p.text("#answer") == "$50,56"
    p.send("answer_delta", text="", reset=True)  # the reply broke off and starts again
    assert p.text("#answer") == ""
    p.send("answer_delta", text="$50,567 mill")
    assert p.text("#answer") == "$50,567 mill" and p.page.locator(".chip").count() == 0
    p.finish(A)
    assert p.text("#answer") == "$50,567 million" and p.text(".chip") == "DOC_A:p1:t1"


@pytest.mark.parametrize(
    ("search", "waited", "says"),
    [
        ("fresh", 3100, "(search 3.1 s, model 4.7 s)"),
        ("ready", 0.1, "(search done while typing, 3.1 s, model 4.7 s)"),
        ("joined", 1200, "(search 1.2 s of 3.1 s, begun while typing, model 4.7 s)"),
    ],
)
def test_the_times_say_what_was_done_before_enter(
    open_page: Open, search: str, waited: float, says: str
) -> None:
    p = open_page()
    p.type("one two three")
    p.enter()
    p.finish(A, search=search, retrieve_ms=waited, latency_ms=waited + 4700)
    whole = {"fresh": "7.8 s", "ready": "4.7 s", "joined": "5.9 s"}[search]
    assert p.text("#meta").startswith(f"{whole} {says}")


def test_the_last_answers_page_and_box_do_not_outlive_it(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.finish(B)
    assert p.shown_page() == "DOC_B:2" and p.boxes() == ["cited active"]
    assert "cites DOC_B page 2" in p.text("#viewnote") and "DOC_A page 1" in p.text("#viewnote")

    p.type("one two three four")
    p.enter()  # its preview has not come back yet
    assert p.boxes() == [] and p.text("#pages") == ""
    p.answer(1, C)  # now it has: the page shows the search's best match, still without an answer
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["preview"]
    assert p.text(".box-label") == "best match so far (search only)"
    p.finish()
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["preview"]
    assert p.text("#viewnote") == (
        "The answer cites no page region. The search preview's best match was DOC_C page 3."
    )
    p.enter()  # the same question again: from the cited page back to its preview, then the answer
    p.finish(C)
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["cited active"]
    assert "best match, DOC_C page 3" in p.text("#viewnote")


def test_the_last_box_goes_even_if_the_next_page_is_slow(open_page: Open) -> None:
    held: list[Any] = []

    def images(route: Any, path: str) -> None:
        if "DOC_C" in path:
            held.append(route)
        else:
            route.fulfill(content_type="image/png", body=PNG)

    p = open_page(images=images)
    p.type("one two three")
    p.enter()
    p.answer(0, A)
    p.wait(300)
    p.type("another question entirely")  # its preview comes while the first is answered
    p.answer(1, C)
    p.finish(B)
    assert p.shown_page() == "DOC_B:2" and p.boxes() == ["cited active"]
    p.enter()
    assert p.boxes() == []  # its page's image is not here yet, and the old box is not its own
    p.page.wait_for_timeout(50)
    for route in held:
        route.fulfill(content_type="image/png", body=PNG)
    p.page.wait_for_selector(".viewer[data-key='DOC_C:3']")
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["preview"]


def test_the_comparison_is_with_the_question_not_the_text_typed_since(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.wait(300)
    p.type("another question entirely")  # while the answer is written
    p.answer(1, C)
    assert p.cards() == ["DOC_C:3"] and p.shown_page() == "DOC_A:1"  # its page waits
    p.finish(A)
    assert "best match, DOC_A page 1" in p.text("#viewnote")

    q = open_page()
    q.type("one two three")
    q.enter()
    q.finish(B)
    q.answer(0, A)  # the question's own preview, after its answer: only the comparison is new
    assert q.shown_page() == "DOC_B:2" and q.boxes() == ["cited active"]
    assert "best match was DOC_A page 1" in q.text("#viewnote")


def test_a_failed_answer_leaves_the_search_on_the_page(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.enter()
    p.send("status", stage="generating")
    p.send("answer_delta", text="$50,")  # never checked, so it must not pass for an answer
    p.send("error", status=502, error="the model call failed")
    p.page.evaluate("() => window.end()")
    p.answer(0, A)
    assert p.text("#err") == "the model call failed" and p.shown_page() == "DOC_A:1"
    assert p.text("#answer") == "" and p.text("#stage") == ""
    assert p.page.is_hidden("#viewnote") and p.page.is_enabled("#go")

    p.enter()  # and once more, while the next question is typed: its pages are the ones that stay
    p.wait(300)
    p.type("another question entirely")
    p.answer(1, C)
    assert p.cards() == ["DOC_C:3"] and p.shown_page() == "DOC_A:1"
    p.page.evaluate("() => window.end()")  # the stream just stops
    p.page.wait_for_selector(".viewer[data-key='DOC_C:3']")
    assert "ended without an answer" in p.text("#err") and p.boxes() == ["preview"]


def test_a_question_with_no_preview_shows_nothing_of_the_last_one(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.finish(B)
    assert p.shown_page() == "DOC_B:2"
    p.type("Apple revenue")  # two words: no preview will come
    p.enter()
    assert p.page.locator(".viewer").count() == 0 and p.text("#pagetitle") == "Source page"
    assert p.page.is_hidden("#previewwrap")
    p.finish(answer="not in the pages", is_refusal=True)
    assert p.page.locator(".viewer").count() == 0
    assert p.text("#viewnote") == "The answer cites no page region."

    p.type("one two three four")
    p.enter()
    p.page.evaluate("() => window.calls[1].reject(new Error('offline'))")
    p.page.wait_for_selector("#viewerwrap .empty")
    assert "no search preview" in p.text("#viewerwrap")


def test_the_questions_preview_shows_even_if_an_older_text_came_between(open_page: Open) -> None:
    p = open_page()
    p.type("one two thre")
    p.answer(0, A)
    p.wait(300)
    p.type("one two three")  # in flight...
    p.type("one two thre")  # ...a key back: from the page's cache, and newer
    p.type("one two three")  # ...and forth
    p.enter()
    assert p.cards() == ["DOC_A:1"]
    p.answer(1, B)
    assert p.cards() == ["DOC_B:2"] and p.shown_page() == "DOC_B:2"
    p.wait(1000)
    assert p.sent() == ["one two thre", "one two three"]  # without asking twice


def test_a_lower_ranked_card_is_not_called_the_best_match(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A, B)
    p.shown_page()
    p.page.click(".card[data-key='DOC_B:2']")
    p.page.wait_for_selector(".viewer[data-key='DOC_B:2']")
    assert p.shown_page() == "DOC_B:2" and p.text(".box-label") == "match 2 (search only)"


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_the_steps_of_a_question_are_marked_in_order(open_page: Open, motion: str) -> None:
    """`docrag demo-record` reads these marks. On the real clock: the test's own has no marks."""
    p = open_page(motion=motion, still=False)
    steps = ["enter", "request-received", "retrieval-done", "first-text", "answer-shown"]
    p.type("one two three")
    p.enter()
    p.send("status", stage="retrieving")
    p.send("retrieved", context=[{**CONTEXT}], search="ready", queries=[])
    p.send("answer_delta", text="$50")
    p.finish(A, search="ready")
    p.page.wait_for_function(
        "() => performance.getEntriesByName('docrag:box-drawn').length", timeout=5000
    )
    assert p.marks() == [*steps, "box-drawn"]
    detail = "(n) => performance.getEntriesByName('docrag:' + n)[0].detail"
    assert p.page.evaluate(detail, "retrieval-done") == {
        "search": "ready",
        "context": [["c1", 0.5]],
    }
    shown = p.page.evaluate(detail, "answer-shown")
    assert (shown["search"], shown["search_ms"], shown["model"]["output_tokens"]) == (
        "ready",
        3100,
        84,
    )

    # a question asked while the last one's box is still being drawn: that box is not its own
    p.enter()
    p.finish(A)
    p.enter()
    p.page.wait_for_timeout(1000)
    assert p.marks() == ["enter"]


def test_a_failed_preview_says_so_and_the_next_one_still_goes(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.type("one two three four")
    p.page.evaluate("() => window.calls[0].reject(new Error('offline'))")
    assert p.page.text_content("#previewnote") == "preview unavailable (offline)"
    p.wait(300)
    p.answer(1, A)
    assert p.cards() == ["DOC_A:1"] and "1 pages" in p.text("#previewnote")


def test_the_motion_takes_200_ms_and_unchanged_parts_do_not_move(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A, B, C, D, E)
    p.shown_page()
    moved = p.motions()
    assert set(moved) == {"DOC_A:1", "DOC_B:2", "DOC_C:3", "DOC_D:4", "DOC_E:5"}
    assert min(moved.values()) >= 100 and max(moved.values()) <= 200, moved
    p.page.wait_for_function("() => document.getAnimations().length === 0")
    p.page.evaluate(
        "() => { window.kept = [...document.querySelectorAll('.card, .viewer, .viewer rect')]; }"
    )

    p.wait(300)
    p.type("one two three four")
    p.answer(1, A, B, C, D, E)  # the same pages: nothing is redrawn and nothing moves
    assert p.motions() == {}
    assert p.page.evaluate(
        "() => { const now = [...document.querySelectorAll('.card, .viewer, .viewer rect')];"
        " return now.length === window.kept.length && now.every((n, i) => n === window.kept[i]); }"
    )

    p.wait(300)
    p.type("one two three four five")
    p.answer(2, B, A, C, D, F)  # two swap, one is new, the best page turns
    assert p.shown_page() == "DOC_B:2"
    moved = p.motions()
    assert set(moved) == {"DOC_B:2", "DOC_A:1", "DOC_F:6"} and max(moved.values()) <= 200, moved
    assert p.page.locator("#viewerwrap .viewer").count() == 1  # the page under it is gone


def test_reduced_motion_changes_the_page_at_once(open_page: Open) -> None:
    p = open_page(motion="reduce")
    p.type("one two three")
    p.answer(0, A, B, C)
    p.wait(300)
    p.type("one two three four")
    p.answer(1, B, D, A)
    assert p.motions() == {}
    assert p.cards() == ["DOC_B:2", "DOC_D:4", "DOC_A:1"] and p.shown_page() == "DOC_B:2"


def test_the_old_page_stays_until_the_new_one_is_ready(open_page: Open) -> None:
    held: dict[str, Any] = {}

    def images(route: Any, path: str) -> None:
        if "DOC_A" in path:
            route.fulfill(content_type="image/png", body=PNG)
        else:
            held[path.split("/")[2]] = route

    p = open_page(images=images)
    p.type("one two three")
    p.answer(0, A)
    assert p.shown_page() == "DOC_A:1"
    for i, (text, page) in enumerate((("one two three four", B), ("one two three four five", C))):
        p.wait(300)
        p.type(text)
        p.answer(i + 1, page)
    p.page.wait_for_function("() => document.querySelectorAll('.card').length === 1")
    p.page.wait_for_timeout(100)
    key = "() => [...document.querySelectorAll('.viewer')].map((v) => v.dataset.key)"
    assert p.page.evaluate(key) == ["DOC_A:1"]  # neither image is here yet: no blank page
    held["DOC_C"].fulfill(content_type="image/png", body=PNG)
    p.page.wait_for_selector(".viewer[data-key='DOC_C:3']")
    held["DOC_B"].fulfill(content_type="image/png", body=PNG)  # the older page, too late
    assert p.shown_page() == "DOC_C:3"
    assert "DOC_C · page 3" in str(p.page.text_content("#pagetitle"))


def test_two_updates_for_one_loading_page_turn_it_once(open_page: Open) -> None:
    held: list[Any] = []
    p = open_page(images=lambda route, path: held.append(route))
    p.type("one two three")
    p.answer(0, A)
    p.wait(300)
    p.type("one two three four")
    p.answer(1, A, B)
    p.page.wait_for_function("() => document.querySelectorAll('.card').length === 2")
    p.page.evaluate(
        "() => { window.turned = 0; new MutationObserver((ms) => { for (const m of ms)"
        " for (const n of m.addedNodes) window.turned += n.classList.contains('viewer') ? 1 : 0; })"
        ".observe(document.getElementById('viewerwrap'), { childList: true }); }"
    )
    p.page.wait_for_timeout(100)
    for route in held:
        route.fulfill(content_type="image/png", body=PNG)
    assert p.shown_page() == "DOC_A:1"
    assert p.page.evaluate("() => window.turned") == 1


def test_a_page_still_loading_at_enter_does_not_turn_in_later(open_page: Open) -> None:
    held: dict[str, Any] = {}

    def images(route: Any, path: str) -> None:
        if "DOC_A" in path:
            held["DOC_A"] = route
        else:
            route.fulfill(content_type="image/png", body=PNG)

    p = open_page(images=images)
    p.type("one two three")
    p.answer(0, A)
    p.page.wait_for_function("() => document.querySelectorAll('.card').length === 1")
    p.type("a different question")
    p.enter()  # asked before that page could show
    p.page.wait_for_timeout(100)
    held["DOC_A"].fulfill(content_type="image/png", body=PNG)
    p.page.wait_for_function(
        "() => document.getElementById('viewerwrap').getAttribute('aria-busy') === 'false'"
    )
    assert p.page.locator(".viewer").count() == 0

"""How the demo page previews while someone types (PROGRESS.md D79) and how it asks (D80), in
headless Chromium with no server: the throttle, late results, the final text's own request,
the search prepared in a pause, the streamed answer, the motion, and how the page looks and
reads in every state (D81).

The page's own files are served from the test, `/retrieve` is answered by hand (each request waits
until the test answers it) and time stands still unless the test moves it, so nothing here
depends on how fast the machine is. CI's `e2e` job runs it with DOCRAG_E2E=1.
"""

from __future__ import annotations

import base64
import json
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

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
TYPES = {".js": "text/javascript", ".css": "text/css", ".woff2": "font/woff2"}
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
  window.drawn = [];
  const animate = Element.prototype.animate;
  Element.prototype.animate = function (frames, timing) {
    const a = animate.call(this, frames, timing);
    const t = a.effect.getComputedTiming(), of = this.closest('.box') ? 'box' : '';
    window.motions.push([this.dataset.key || this.className || of, t.endTime]);
    window.drawn.push({ of, tag: this.tagName + this.className, from: t.delay, to: t.endTime,
      props: frames.flatMap((f) => Object.keys(f)).filter((k) => k !== 'offset') });
    return a;
  };
  let queue = [], reader = null;
  const push = (r) => { if (reader) { const go = reader; reader = null; go(r); } else queue.push(r); };
  window.send = (ev, d) => push({ done: false, value: new TextEncoder().encode(`event: ${ev}\ndata: ${JSON.stringify(d)}\n\n`) });
  window.end = () => push({ done: true });
  const read = () => queue.length ? Promise.resolve(queue.shift()) : new Promise((go) => { reader = go; });
  window.fetch = (url, opts) => {
    if (window.health === 'offline') return Promise.reject(new TypeError('Failed to fetch'));
    if (url.startsWith('/config')) return Promise.resolve(new Response(JSON.stringify({ config: { retrieval: { rerank: window.rerank !== false } } })));
    if (url.startsWith('/health')) return Promise.resolve(new Response(JSON.stringify(window.health || { ready: true, run_hash: 'x' })));
    if (url.startsWith('/documents')) {
      const doc = (doc_id, ticker, company) => ({ doc_id, ticker, company, fiscal_year: 2024, form_type: '10-K', n_pages: 90 });
      return Promise.resolve(new Response(JSON.stringify([
        ...'ABCDEF'.split('').map((x) => doc(`DOC_${x}`, x, `Doc ${x}, Inc.`)),
        doc('ACME_2024', 'ACME', 'Acme'), doc('BOLT_2024', 'BOLT', 'Bolt Corp')])));
    }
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


def _answer(*cited: tuple[str, int]) -> dict[str, Any]:
    box = {"l": 0.2, "t": 0.5, "r": 0.8, "b": 0.7}
    ids = [f"{doc}:p{page}:t1" for doc, page in cited]
    return {
        "answer": "$50,567 million",
        "is_refusal": False,
        "citations": ids,
        "ungrounded_citations": [],
        "cited_elements": [
            {
                "element_id": i,
                "doc_id": d,
                "page": n,
                "type": "table",
                "bbox": box,
                "text_preview": "Unearned revenue",
            }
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
        self.send("answer", **{**_answer(*cited), **data})
        self.send("done")
        self.page.evaluate("() => window.end()")

    def text(self, selector: str) -> str:
        return str(self.page.text_content(selector)).replace("\xa0", " ")

    def boxes(self) -> list[str]:
        """The classes of the boxes on the page in the viewer."""
        return list(
            self.page.evaluate(
                "() => [...document.querySelectorAll('.viewer:not(.under) .box')]"
                ".map((b) => b.className.replace('box ', ''))"
            )
        )

    def details(self) -> dict[str, str]:
        """The rows of the collapsed "Details"."""
        return dict(
            self.page.evaluate(
                "() => [...document.querySelectorAll('#meta div')]"
                ".map((r) => [r.querySelector('dt').textContent, r.querySelector('dd').textContent])"
            )
        )

    def state(self) -> str:
        return str(self.page.evaluate("() => document.body.dataset.state"))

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
        errors: list[str] = []

        def _open(
            motion: str = "no-preference",
            images: Any = None,
            still: bool = True,
            size: tuple[int, int] = (1280, 800),
            theme: str = "light",
            health: dict[str, Any] | str | None = None,
        ) -> Page:
            page = browser.new_page(
                viewport={"width": size[0], "height": size[1]},
                reduced_motion=motion,
                color_scheme=theme,
            )
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)

            def serve(route: Any) -> None:
                path = urllib.parse.urlparse(route.request.url).path
                file = FRONTEND / ("index.html" if path == "/" else path.lstrip("/"))
                if path == "/":
                    route.fulfill(content_type="text/html", body=file.read_text(encoding="utf-8"))
                elif path.startswith("/assets/"):
                    route.fulfill(content_type=TYPES[file.suffix], body=file.read_bytes())
                elif images is not None and "/page/" in path:
                    images(route, path)
                else:
                    route.fulfill(content_type="image/png", body=PNG)

            page.route("**/*", serve)
            page.add_init_script(FAKE_FETCH)
            page.add_init_script(f"window.health = {json.dumps(health)}")
            if still:
                page.clock.install(time=0)
            page.goto("http://demo.test/")
            if still:
                page.clock.pause_at(10_000)
            if health is None:
                page.wait_for_function("() => document.body.dataset.server === 'ready'")
            page.evaluate("() => { window.motions.length = 0; }")
            return Page(page)

        yield _open
        browser.close()
        assert errors == []  # no test may leave an error in the browser's console


A, B, C, D, E, F = (
    ("DOC_A", 1),
    ("DOC_B", 2),
    ("DOC_C", 3),
    ("DOC_D", 4),
    ("DOC_E", 5),
    ("DOC_F", 6),
)


def place(page: tuple[str, int]) -> str:
    """How the page names a filing's page."""
    return f"Doc {page[0][-1]}, fiscal 2024 10-K, page {page[1]}"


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
    assert len(p.sent()) == 2
    assert p.text("#previewnote") == "The 2 closest pages so far, by search only."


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
    assert p.page.text_content("#previewnote") == "Type 3 words or more."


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
    p.page.wait_for_selector("#examples button:not([disabled])", state="attached")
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
    assert p.text("#answer") == "" and p.text("#stage") == "Writing the answer"
    for piece in ("$50,", "56"):
        p.send("answer_delta", text=piece)
    assert p.text("#answer") == "$50,56"
    p.send("answer_delta", text="", reset=True)  # the reply broke off and starts again
    assert p.text("#answer") == ""
    p.send("answer_delta", text="$50,567 mill")
    assert p.text("#answer") == "$50,567 mill" and p.page.locator(".cite").count() == 0
    p.finish(A)
    assert p.text("#answer") == "$50,567 million" and p.text(".cite") == f"{place(A)} (table)"
    assert p.text("#stage") == "" and p.state() == "answered"


@pytest.mark.parametrize(
    ("search", "waited", "says"),
    [
        ("fresh", 3100, "3.1 s"),
        ("ready", 0.1, "3.1 s, done while typing"),
        ("joined", 1200, "1.2 s waited of 3.1 s, begun while typing"),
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
    rows = p.details()
    assert rows["Time"] == f"{whole} from the request to the answer" and rows["Search"] == says
    assert rows["Model"] == "4.7 s, 84 tokens written" and rows["Cost"] == "$0.0004"
    assert p.page.is_hidden("#meta")  # ids, times and cost are there for who opens "Details"
    p.page.click("summary")
    assert p.page.is_visible("#meta")


@pytest.mark.parametrize(
    ("client_ms", "connect_ms", "says"),
    [
        (5100.0, 90.0, " (5.1 s loading the client, 90 ms connecting, 2.5 s the provider)"),
        (0.1, 70.0, ""),  # nothing worth telling: the wait was the provider's
        (None, None, ""),  # not known: the offline sample
    ],
)
def test_the_details_say_what_the_first_words_waited_for(
    open_page: Open, client_ms: float | None, connect_ms: float | None, says: str
) -> None:
    p = open_page()
    p.type("one two three")
    p.enter()
    rest = None if client_ms is None else 2480.0
    parts = {"client_ms": client_ms, "connect_ms": connect_ms, "provider_ms": rest}
    p.finish(A, model={"output_tokens": 84, "first_token_ms": 7670.0, **parts})
    said = p.details()["Model"]
    assert said == f"4.7 s, first words after 7.7 s{says}, 84 tokens written"


def test_the_last_answers_page_and_box_do_not_outlive_it(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.finish(B)
    assert p.shown_page() == "DOC_B:2" and p.boxes() == ["cited active"]
    assert p.text("#pagetitle") == f"{place(B)} of 90 cited page"
    assert p.text("#viewnote") == (
        f"The search preview\u2019s best match was a different page: {place(A)}."
        " The full search reranks the candidates before the answer is written."
    )

    p.type("one two three four")
    p.enter()  # its preview has not come back yet
    assert p.boxes() == [] and p.page.locator(".card.cited, .cite").count() == 0
    p.answer(1, C)  # now it has: the page shows the search's best match, still without an answer
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["preview"]
    assert p.text(".box-label") == "best match so far (search only)"
    p.finish()
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["preview"]
    assert p.text("#viewnote") == (
        f"The answer cites no page. {place(C)}, is only the search preview\u2019s best match."
    )
    p.enter()  # the same question again: from the cited page back to its preview, then the answer
    p.finish(C)
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["cited active"]
    assert p.text("#viewnote") == f"{place(C)}, is also the search preview\u2019s best match."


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
    assert p.text("#viewnote") == f"{place(A)}, is also the search preview\u2019s best match."
    assert p.text("#about") == "You asked: one two three"  # the field says something else by now

    q = open_page()
    q.type("one two three")
    q.enter()
    q.finish(B)
    q.answer(0, A)  # the question's own preview, after its answer: only the comparison is new
    assert q.shown_page() == "DOC_B:2" and q.boxes() == ["cited active"]
    assert f"best match was a different page: {place(A)}." in q.text("#viewnote")


def test_a_failed_answer_leaves_the_search_on_the_page(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.enter()
    p.send("status", stage="generating")
    p.send("answer_delta", text="$50,")  # never checked, so it must not pass for an answer
    p.send("error", status=502, error="the model call failed")
    p.page.evaluate("() => window.end()")
    p.answer(0, A)
    assert p.text("#err") == "The model call failed." and p.shown_page() == "DOC_A:1"
    assert p.text("#answer") == "" and p.text("#stage") == "" and p.state() == "error"
    assert p.page.is_visible("#failure") and p.page.is_visible("#retry")
    assert p.page.is_hidden("#viewnote") and p.page.is_enabled("#go")

    p.enter()  # and once more, while the next question is typed: its pages are the ones that stay
    p.wait(300)
    p.type("another question entirely")
    p.answer(1, C)
    assert p.cards() == ["DOC_C:3"] and p.shown_page() == "DOC_A:1"
    p.page.evaluate("() => window.end()")  # the stream just stops
    p.page.wait_for_selector(".viewer[data-key='DOC_C:3']")
    assert "ended without an answer" in p.text("#err") and p.boxes() == ["preview"]
    assert p.text("#about") == "You asked: one two three"
    p.page.click("#retry")  # asks that question, not the one typed since: the field says so
    assert p.page.input_value("#q") == "one two three" and p.page.is_hidden("#about")
    assert p.page.evaluate("() => window.asked") == ["one two three"] * 3


def test_a_question_with_no_preview_shows_nothing_of_the_last_one(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.finish(B)
    assert p.shown_page() == "DOC_B:2"
    p.type("Apple revenue")  # two words: no preview will come
    p.enter()
    assert p.page.locator(".viewer").count() == 0 and p.text("#pagetitle") == "Filing page"
    assert p.page.is_hidden("#previewwrap")
    p.finish(answer="not in the pages", is_refusal=True)
    assert p.page.locator(".viewer").count() == 0
    assert p.text("#viewnote") == "The answer cites no page."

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
    lost = "The connection to the server failed. Check that it is still running."
    assert p.text("#previewnote") == f"The search preview is not available. {lost}"
    assert p.page.is_visible("#previewnote")
    p.wait(300)
    p.answer(1, A)
    assert p.cards() == ["DOC_A:1"] and "The closest page so far" in p.text("#previewnote")


def test_the_motion_takes_200_ms_and_unchanged_parts_do_not_move(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A, B, C, D, E)
    p.shown_page()
    moved = p.motions()
    moved.pop("cover", None)  # the opening's sheets, if their images came late
    # the first preview also moves the question to its place on the desk, once
    assert moved.pop("slip") <= 200 and moved.pop("strip") <= 200 and moved.pop("stage") <= 200
    assert set(moved) == {"DOC_A:1", "DOC_B:2", "DOC_C:3", "DOC_D:4", "DOC_E:5"}
    assert min(moved.values()) >= 100 and max(moved.values()) <= 200, moved
    p.page.wait_for_function("() => document.getAnimations().length === 0")
    p.page.evaluate(
        "() => { window.kept = [...document.querySelectorAll('.card, .viewer, .viewer .box')]; }"
    )

    p.wait(300)
    p.type("one two three four")
    p.answer(1, A, B, C, D, E)  # the same pages: nothing is redrawn and nothing moves
    assert p.motions() == {}
    assert p.page.evaluate(
        "() => { const now = [...document.querySelectorAll('.card, .viewer, .viewer .box')];"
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
    assert p.text("#pagetitle") == f"{place(C)} of 90 search preview"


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


# ---- the look and the reading of it, in every state (D81) ----

STATES = (
    "loading",
    "offline",
    "opening",
    "preview",
    "nomatch",
    "searching",
    "writing",
    "answered",
    "refused",
    "ungrounded",
    "error",
)
HEALTH: dict[str, Any] = {"loading": {"ready": False, "error": None}, "offline": "offline"}
PARAGRAPH = "Unearned revenue rose with the commercial cloud and is described in the notes. " * 5


def bring_to(p: Page, state: str) -> None:
    if state in HEALTH:
        p.page.wait_for_function("(s) => document.body.dataset.server === s", arg=state)
        return
    if state == "opening":
        return
    p.type("one two three")
    if state == "nomatch":
        p.answer(0)
        p.page.wait_for_selector("#viewerwrap .empty")
        return
    p.answer(0, A, B, C, D, E)
    p.shown_page()
    if state == "preview":
        return
    p.enter()
    if state == "searching":
        p.send("status", stage="retrieving")
        return
    p.send("status", stage="generating")
    p.send("retrieved", context=[CONTEXT], search="fresh", queries=[])
    if state == "writing":
        p.send("answer_delta", text="$50,5")
    elif state == "answered":
        p.finish(B, A)
    elif state == "refused":
        p.finish(answer="The provided pages do not state this.", is_refusal=True)
    elif state == "ungrounded":
        p.finish(A, ungrounded_citations=["DOC_A:p9:t9"])
    elif state == "error":
        p.send("error", status=502, error="the model call failed")
        p.page.evaluate("() => window.end()")
        p.page.wait_for_selector("#go:not([disabled])")
    p.shown_page()


# The contrast of every visible text with what lies behind it, opacity included. A disabled
# control is exempt (WCAG 1.4.3), and so is what is hidden from everyone.
CONTRAST = """
() => {
  const rgb = (c) => { const m = c.match(/[\\d.]+/g).map(Number); return [m[0], m[1], m[2], m.length > 3 ? m[3] : 1]; };
  const over = (a, b) => [0, 1, 2].map((i) => a[i] * a[3] + b[i] * (1 - a[3])).concat(1);
  const lum = (c) => { const [r, g, b] = c.map((v) => { v /= 255; return v <= .03928 ? v / 12.92 : ((v + .055) / 1.055) ** 2.4; }); return .2126 * r + .7152 * g + .0722 * b; };
  const behind = (el) => { let stack = []; for (let e = el; e; e = e.parentElement) { stack.push(rgb(getComputedStyle(e).backgroundColor)); if (stack.at(-1)[3] === 1) break; }
    return stack.reverse().reduce((b, a) => over(a, b), [255, 255, 255, 1]); };
  const out = [];
  const look = (el, style, text) => {
    let fade = 1; for (let e = el; e; e = e.parentElement) fade *= Number(getComputedStyle(e).opacity);
    const back = behind(el), ink = rgb(style.color); ink[3] *= fade;
    const [x, y] = [lum(over(ink, back)), lum(back)].sort((a, b) => b - a), ratio = (x + .05) / (y + .05);
    const size = parseFloat(style.fontSize), big = size >= 24 || (size >= 18.66 && Number(style.fontWeight) >= 700);
    out.push([text.trim().slice(0, 40), Math.round(ratio * 100) / 100, big ? 3 : 4.5]);
  };
  const walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (walk.nextNode()) {
    const el = walk.currentNode.parentElement;
    if (!walk.currentNode.textContent.trim() || el.closest('.vh, .skip, noscript, :disabled') || !el.checkVisibility()) continue;
    const r = el.getBoundingClientRect(); if (r.width < 2 || r.height < 2) continue;
    look(el, getComputedStyle(el), walk.currentNode.textContent);
  }
  const q = document.getElementById('q'); if (!q.value) look(q, getComputedStyle(q, '::placeholder'), 'placeholder');
  return out;
}
"""


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_every_text_is_readable_in_every_state(open_page: Open, theme: str) -> None:
    for state in STATES:
        p = open_page(motion="reduce", theme=theme, health=HEALTH.get(state))
        bring_to(p, state)
        if p.page.is_visible("summary"):
            p.page.click("summary")
        seen = p.page.evaluate(CONTRAST)
        assert len(seen) >= 5, (state, seen)
        assert [t for t in seen if t[1] < t[2]] == [], (theme, state)
        p.page.close()
    for length in (15, 60, 200, 390):  # each length has its own size, and small text needs more
        p = open_page(motion="reduce", theme=theme)
        p.type("one two three")
        p.answer(0, A, B)
        p.enter()
        p.finish(A, answer=PARAGRAPH[:length])
        assert [t for t in p.page.evaluate(CONTRAST) if t[1] < t[2]] == [], (theme, length)
        p.type("another one")  # the last answer, once the next question is being typed
        assert p.page.is_visible(".stale #answer")
        assert [t for t in p.page.evaluate(CONTRAST) if t[1] < t[2]] == [], (theme, length, "stale")
        p.page.close()


@pytest.mark.parametrize("size", [(1440, 900), (1024, 768), (390, 844)])
def test_nothing_overflows_or_jumps(open_page: Open, size: tuple[int, int]) -> None:
    for state in STATES:
        p = open_page(motion="reduce", size=size, health=HEALTH.get(state))
        bring_to(p, state)
        over = "() => document.documentElement.scrollWidth - document.documentElement.clientWidth"
        assert p.page.evaluate(over) <= 0, (size, state)
        p.page.close()
    p = open_page(motion="reduce", size=size)
    bring_to(p, "preview")
    where = (
        "() => ['form', 'cards', 'viewerwrap'].map((i) => {"
        " const r = document.getElementById(i).getBoundingClientRect(); return [r.x, r.y, r.width]; })"
    )
    before = p.page.evaluate(where)
    p.enter()
    p.send("answer_delta", text="$50,567")
    p.finish(B)
    assert p.shown_page() == "DOC_B:2"
    after = p.page.evaluate(where)
    # the question stays put; in the wide view so do the pages beside it
    assert after[0] == before[0] and (size[0] < 860 or after == before), (before, after)


def test_the_page_is_usable_by_keyboard_alone(open_page: Open) -> None:
    p = open_page(motion="reduce")
    bring_to(p, "answered")
    p.page.focus("#q")
    seen: list[str] = []
    for _ in range(20):
        p.page.keyboard.press("Tab")
        what, ring = p.page.evaluate(
            "() => { const e = document.activeElement, s = getComputedStyle(e);"
            " return [e.id || e.className || e.tagName.toLowerCase(),"
            " s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 2]; }"
        )
        if what == "body":
            break
        assert ring, f"no visible focus on {what}"
        seen.append(what.split()[0])
    assert seen == [
        "go",
        "cite",
        "cite",
        "summary",
        *["card"] * 5,
        "zoomout",
        "zoomreset",
        "zoomin",
        "viewerwrap",
    ]
    assert p.page.get_attribute(".cite >> nth=0", "aria-current") == "true"
    p.page.focus(".cite >> nth=1")
    p.page.keyboard.press("Enter")  # the second source: its page and its box
    p.page.wait_for_selector(".viewer[data-key='DOC_A:1'] .box.cited.active")
    assert p.page.get_attribute(".cite >> nth=1", "aria-current") == "true"
    assert p.page.locator(".card[aria-current=true]").get_attribute("data-key") == "DOC_A:1"
    p.page.focus("#viewerwrap")
    p.page.keyboard.press("+")
    assert p.text("#zoomreset") == "125%"


def test_zooming_keeps_the_middle_of_the_view(open_page: Open) -> None:
    p = open_page(motion="reduce", images=tall)
    bring_to(p, "answered")
    middle = (
        "() => { const w = document.getElementById('viewerwrap'), v = w.querySelector('.viewer');"
        " return [(w.scrollLeft + w.clientWidth / 2 - v.offsetLeft) / v.offsetWidth,"
        " (w.scrollTop + w.clientHeight / 2 - v.offsetTop) / v.offsetHeight, v.offsetWidth]; }"
    )
    x, y, width = p.page.evaluate(middle)
    for _ in range(3):
        p.page.click("#zoomin")
    x2, y2, width2 = p.page.evaluate(middle)
    assert width2 == pytest.approx(2 * width, abs=2)
    assert x2 == pytest.approx(x, abs=0.01) and y2 == pytest.approx(y, abs=0.01)
    p.page.click("#zoomreset")
    assert p.page.evaluate(middle)[2] == width and p.text("#zoomreset") == "100%"


IN_VIEW = (
    "() => { const r = document.querySelector('.box.active').getBoundingClientRect(),"
    " w = document.getElementById('viewerwrap').getBoundingClientRect();"
    " return r.top >= Math.max(0, w.top) && r.bottom <= Math.min(innerHeight, w.bottom); }"
)


@pytest.mark.parametrize("height", [844, 664])  # a phone, and one with the browser's bars
def test_on_a_phone_the_source_follows_the_answer(open_page: Open, height: int) -> None:
    p = open_page(motion="reduce", size=(390, height), images=tall)
    bring_to(p, "answered")
    # the cited box is there to see: no scrolling, no tap
    assert p.page.evaluate("() => scrollY") == 0 and p.page.evaluate(IN_VIEW)
    tops = p.page.evaluate(
        "() => ['q', 'answer', 'cites', 'viewerwrap', 'unfold', 'viewnote', 'cards', 'details']"
        ".map((i) => document.getElementById(i).getBoundingClientRect().top)"
    )
    assert tops == sorted(tops)
    p.page.click(".cite >> nth=1")  # the other source: the same part of the screen shows it
    assert p.shown_page() == "DOC_A:1" and p.page.evaluate(IN_VIEW)
    p.page.click("summary")
    above = p.page.evaluate(
        "() => { document.getElementById('cards').scrollIntoView();"
        " return document.getElementById('viewerwrap').getBoundingClientRect().top; }"
    )
    assert above < 0
    p.page.click(".card[data-key='DOC_C:3']")  # below the page: it comes back into view
    p.page.wait_for_selector(".viewer[data-key='DOC_C:3'] .box.preview")
    top, bottom = p.page.evaluate(
        "() => { const r = document.getElementById('viewerwrap').getBoundingClientRect();"
        " return [r.top, innerHeight - r.bottom]; }"
    )
    assert top >= 0 and bottom >= 0
    q = open_page(motion="reduce", size=(390, height), images=tall)
    q.type("one two three")
    q.enter()
    q.finish(B)  # with no preview before it: its own box decides which part of the page shows
    assert q.shown_page() == "DOC_B:2" and q.page.evaluate(IN_VIEW)


def test_on_a_phone_the_whole_page_unfolds_around_the_box(open_page: Open) -> None:
    p = open_page(motion="reduce", size=(390, 844), images=tall)
    bring_to(p, "preview")
    size = "() => { const w = document.getElementById('viewerwrap'); return [w.offsetHeight, w.scrollHeight]; }"
    part, page = p.page.evaluate(size)
    assert part < 0.7 * page and p.page.is_hidden("#zoomin")
    p.enter()
    p.finish(B, A)
    assert p.shown_page() == "DOC_B:2" and p.page.evaluate(size)[0] == part  # nothing jumps
    where = "() => document.querySelector('.box.active').getBoundingClientRect().top"
    at = p.page.evaluate(where)
    assert p.text("#unfold") == "Show the whole page"
    p.page.click("#unfold")
    assert p.page.get_attribute("#unfold", "aria-expanded") == "true"
    assert p.page.evaluate(size)[0] == p.page.evaluate(size)[1] > part
    assert p.page.evaluate(where) == pytest.approx(at, abs=1.5)  # it stays where one was reading
    assert p.page.is_visible("#zoomin")
    p.page.click("#zoomin")
    assert p.text("#zoomreset") == "125%"
    p.page.click("#unfold")  # and back: the part with the box, at its own size
    assert p.page.evaluate(size)[0] == part and p.text("#zoomreset") == "100%"
    assert p.page.evaluate(IN_VIEW)
    p.page.click(".viewer")  # a tap on the page does it, too
    assert p.page.get_attribute("#unfold", "aria-expanded") == "true"
    p.type("another question entirely")
    p.enter()  # the next answer has its source right below it again
    assert p.page.evaluate(size)[0] == part


def test_turning_a_phone_keeps_the_box_in_the_part_shown(open_page: Open) -> None:
    p = open_page(motion="reduce", size=(390, 844), images=tall)
    bring_to(p, "answered")
    inside = (
        "() => { const b = document.querySelector('.box.active').getBoundingClientRect(),"
        " w = document.getElementById('viewerwrap').getBoundingClientRect();"
        " return b.top >= w.top && b.top < w.bottom - 60; }"
    )
    assert p.page.evaluate(inside)
    p.page.set_viewport_size({"width": 844, "height": 390})
    p.page.wait_for_function(inside)
    p.page.set_viewport_size({"width": 390, "height": 844})
    p.page.wait_for_function(IN_VIEW)


def test_on_a_phone_nothing_is_offered_or_shown_that_is_not_there(open_page: Open) -> None:
    broken = open_page(
        motion="reduce",
        size=(390, 844),
        images=lambda route, path: route.fulfill(body="", status=200),
    )
    bring_to(broken, "answered")  # no image: the part shown is the one with the message
    seen = (
        "() => { const m = document.querySelector('.viewer p').getBoundingClientRect(),"
        " w = document.getElementById('viewerwrap').getBoundingClientRect();"
        " return m.top >= w.top && m.bottom <= w.bottom; }"
    )
    assert broken.page.evaluate(seen)

    p = open_page(motion="reduce", size=(390, 844), images=tall)
    p.type("one two three")
    p.enter()
    assert not p.page.is_visible("#unfold")  # there is no page yet
    p.finish(answer="The provided pages do not state this.", is_refusal=True)
    assert p.text(".empty") == "The answer cites no page." and not p.page.is_visible("#unfold")

    q = open_page(motion="reduce", size=(390, 844), images=tall)
    bring_to(q, "answered")
    assert q.page.is_visible("summary")
    q.wait(300)
    q.type("another question entirely")  # its pages come first here: the details are not theirs
    q.answer(1, C)
    assert q.shown_page() == "DOC_C:3" and not q.page.is_visible("summary")
    q.type("one two three")
    assert q.page.is_visible("summary")


def test_on_a_phone_the_card_of_the_page_on_show_brings_it_back(open_page: Open) -> None:
    p = open_page(motion="reduce", size=(390, 400), images=tall)
    bring_to(p, "preview")
    p.page.click("#unfold")
    above = p.page.evaluate(
        "() => { document.getElementById('cards').scrollIntoView({ block: 'end' });"
        " return document.querySelector('.box').getBoundingClientRect().top; }"
    )
    assert above < 0
    p.page.click(".card[data-key='DOC_A:1']")
    assert p.page.evaluate("() => document.querySelector('.box').getBoundingClientRect().top") >= 0


def test_the_zoom_of_a_desk_survives_a_narrow_window(open_page: Open) -> None:
    p = open_page(motion="reduce", images=tall)
    bring_to(p, "answered")
    p.page.click("#zoomin")
    p.page.set_viewport_size({"width": 700, "height": 800})
    p.page.wait_for_function("() => document.querySelector('.unfolded')")
    p.page.set_viewport_size({"width": 1280, "height": 800})
    p.type("another question entirely")
    p.enter()
    assert p.text("#zoomreset") == "125%"


def test_on_a_phone_the_keyboard_goes_down_the_page(open_page: Open) -> None:
    p = open_page(motion="reduce", size=(390, 844), images=tall)
    bring_to(p, "answered")
    p.page.focus("#q")
    seen: list[str] = []
    tops: list[float] = []
    for _ in range(20):
        p.page.keyboard.press("Tab")
        what, top = p.page.evaluate(
            "() => { const e = document.activeElement; return [e.id || e.className"
            " || e.tagName.toLowerCase(), e.getBoundingClientRect().top + scrollY]; }"
        )
        if what == "body":
            break
        seen.append(what.split()[0])
        tops.append(round(top))
    assert seen == ["go", "cite", "cite", "viewerwrap", "unfold", *["card"] * 5, "summary"]
    assert tops == sorted(tops)
    # the page's edges fade by a mask, which would cut off the focus ring
    mask = "() => getComputedStyle(document.getElementById('viewerwrap')).maskImage"
    assert p.page.evaluate(mask) != "none"
    p.page.focus("#unfold")
    p.page.keyboard.press("Shift+Tab")
    assert p.page.evaluate("() => document.activeElement.id") == "viewerwrap"
    assert p.page.evaluate(mask) == "none"
    p.page.keyboard.press("+")  # zooming needs the whole page
    assert p.text("#zoomreset") == "125%" and p.page.is_visible("#zoomreset")


@pytest.mark.parametrize("size", [(1440, 900), (390, 844)])
def test_a_box_lies_on_the_element_the_server_names(open_page: Open, size: tuple[int, int]) -> None:
    """One page can have two tables: the box is the element's own, not the page's last or first."""
    drawn = (
        "(kind) => { const b = document.querySelector('.viewer:not(.under) .box.' + kind),"
        " r = b.getBoundingClientRect(), s = getComputedStyle(b), px = (x) => parseFloat(s[x]),"
        " v = b.parentElement.getBoundingClientRect();"
        " return [(r.left + px('borderLeftWidth') + px('paddingLeft') - v.left) / v.width,"
        " (r.top + px('borderTopWidth') + px('paddingTop') - v.top) / v.height,"
        " (r.right - px('borderRightWidth') - px('paddingRight') - v.left) / v.width,"
        " (r.bottom - px('borderBottomWidth') - px('paddingBottom') - v.top) / v.height]; }"
    )
    p = open_page(motion="reduce", size=size, images=tall)
    bring_to(p, "preview")
    assert p.page.evaluate(drawn, "preview") == pytest.approx([0.1, 0.4, 0.9, 0.6], abs=0.003)
    p.enter()
    p.finish(A)  # the same page, another table
    assert p.shown_page() == "DOC_A:1" and p.boxes() == ["cited active"]
    assert p.page.evaluate(drawn, "cited") == pytest.approx([0.2, 0.5, 0.8, 0.7], abs=0.003)


def test_the_outcome_is_announced_once(open_page: Open) -> None:
    says = {
        "preview": "",  # what comes and goes while typing is not read out
        "writing": "",
        "answered": f"Answer: $50,567 million. Source: {place(B)}; {place(A)}.",
        "refused": "Answer: The provided pages do not state this. No source is cited.",
        "ungrounded": f"Answer: $50,567 million. Source: {place(A)}. The answer also names a source"
        " that was not in the passages it was given.",
        "error": "No answer this time. The model call failed.",
    }
    for state, text in says.items():
        p = open_page(motion="reduce")
        assert p.page.get_attribute("#say", "aria-live") == "polite"
        bring_to(p, state)
        assert p.text("#say") == text, state
        busy = "true" if state == "writing" else "false"
        assert p.page.get_attribute("#answer", "aria-busy") == busy, state
        assert p.page.locator("[aria-live], [role=status]").count() == 3  # status, stage, say
        p.page.close()


def test_each_outcome_says_what_it_is(open_page: Open) -> None:
    p = open_page(motion="reduce")
    bring_to(p, "refused")
    assert p.page.is_visible("#refusednote") and p.boxes() == ["preview"]
    assert p.page.locator(".cite").count() == 0
    p.page.close()

    p = open_page(motion="reduce")
    bring_to(p, "ungrounded")  # a source the answer names but was not given is never drawn
    assert p.text(".uncited") == (
        "The answer also names a source that was not in the passages it was given:"
        " Doc A, fiscal 2024 10-K, page 9."
    )
    assert p.boxes() == ["cited active"] and p.page.locator(".cite").count() == 1
    assert p.text(".box.cited .box-label") == "cited by the answer"
    assert p.details()["Sources"] == "1 cited: DOC_A:p1:t1; 1 ungrounded: DOC_A:p9:t9"


def test_the_pages_appear_once_the_models_are_loaded(open_page: Open) -> None:
    p = open_page(health={"ready": False, "error": None})
    p.page.wait_for_function("() => document.body.dataset.server === 'loading'")
    assert p.text("#status") == "Loading the search models" and p.page.is_disabled("#go")
    p.type("one two three")
    p.enter()  # nothing can be asked yet
    p.wait(2000)
    assert p.sent() == [] and p.page.evaluate("() => window.asked") == []
    p.page.evaluate("() => { window.health = null; }")
    p.wait(1000)
    p.page.wait_for_function("() => window.calls.length === 1")
    assert p.sent() == ["one two three"] and p.page.is_enabled("#go")
    assert p.text("#status") == "8 filings, 8 companies"

    p = open_page(health={"ready": False, "error": "no index"})
    p.page.wait_for_function("() => document.body.dataset.server === 'failed'")
    assert "The search could not start: No index. Reload this page" in p.text("#hint")


def test_the_citation_box_is_drawn_after_its_page_has_settled(open_page: Open) -> None:
    p = open_page()
    bring_to(p, "preview")
    p.motions()
    p.enter()
    p.finish(B)
    p.page.wait_for_selector(".viewer[data-key='DOC_B:2'] .box.cited.active", state="attached")
    # as they were started: on a slow machine they may be over by now
    drawn = p.page.evaluate("() => window.drawn")
    timing = [(a["from"], a["to"]) for a in drawn if a["of"] and a["tag"] != "B"]
    page_ends = p.motions()["DOC_B:2"]
    assert len(timing) == 5 and timing[0][0] >= page_ends * 0.75
    # edge after edge, then the label; all of it within about a second
    assert all(b[0] >= a[1] - 1 for a, b in pairwise(timing)) and timing[-1][1] <= 1200, timing
    # a pencil's speed: the long edges take longer than the short ones
    assert timing[0][1] - timing[0][0] > 1.5 * (timing[1][1] - timing[1][0])
    # only transform and opacity move, anywhere on the page
    assert {prop for a in drawn for prop in a["props"]} == {"transform", "opacity"}


def test_the_cited_pages_card_opens_the_citation(open_page: Open) -> None:
    p = open_page(motion="reduce")
    bring_to(p, "answered")  # cites B, then A
    cited = "() => [...document.querySelectorAll('.card.cited')].map((c) => c.dataset.key)"
    assert p.page.evaluate(cited) == ["DOC_A:1", "DOC_B:2"]
    current = p.page.locator(".card[aria-current=true]")
    assert current.get_attribute("data-key") == "DOC_B:2"
    assert (
        current.get_attribute("aria-label") == "Doc B 2024, p.\xa02, match 2, cited by the answer"
    )
    p.page.click(".card[data-key='DOC_A:1']")
    assert p.shown_page() == "DOC_A:1" and p.boxes() == ["cited active"]
    assert p.text(".box-label") == "cited by the answer"
    assert p.page.get_attribute(".cite >> nth=1", "aria-current") == "true"
    p.page.click(".card[data-key='DOC_C:3']")  # not cited: a match of the search, and no more
    p.page.wait_for_selector(".viewer[data-key='DOC_C:3']")
    assert p.boxes() == ["preview"] and p.text(".box-label") == "match 3 (search only)"
    assert p.page.locator(".cite[aria-current=true]").count() == 0
    assert current.get_attribute("data-key") == "DOC_C:3"
    assert p.page.evaluate(cited) == ["DOC_A:1", "DOC_B:2"]


def test_a_finished_answer_stays_until_the_next_question_is_asked(open_page: Open) -> None:
    p = open_page(motion="reduce")
    bring_to(p, "answered")
    p.type("one two three ")  # still the same question: nothing changes
    assert p.state() == "answered" and p.boxes() == ["cited active"]
    assert p.page.is_hidden("#about")

    p.wait(300)
    p.type("another question entirely")
    p.answer(1, C)
    assert p.shown_page() == "DOC_C:3" and p.boxes() == ["preview"] and p.state() == "preview"
    assert p.text("#answer") == "$50,567 million" and p.page.is_visible(".stale #answer")
    assert p.text("#about") == "You asked: one two three" and p.page.is_visible("#about")
    assert p.page.is_disabled(".cite >> nth=0") and p.page.locator(".card.cited").count() == 0

    p.type("One two three")  # back to it: the answer, its page and its box are there again
    assert p.shown_page() == "DOC_B:2" and p.boxes() == ["cited active"]
    assert p.state() == "answered" and p.page.is_hidden("#about")
    assert p.page.is_enabled(".cite >> nth=0") and p.page.locator(".card.cited").count() == 2

    p.type("another question entirely")
    p.enter()
    assert p.text("#answer") == "" and p.page.locator(".cite").count() == 0


def test_the_next_question_typed_early_does_not_hide_the_answer(open_page: Open) -> None:
    p = open_page(motion="reduce")
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.wait(300)
    p.type("another question entirely")
    assert p.text("#about") == "You asked: one two three"
    # the answer is complete, the stream is not over yet, and a key comes in between
    p.send("answer", **_answer(B))
    p.type("another question entirely x")
    p.type("another question entirely")
    p.page.evaluate("() => window.end()")
    p.page.wait_for_selector("#go:not([disabled])")
    p.answer(1, C)
    assert p.page.is_hidden("#failure") and p.text("#answer") == "$50,567 million"
    assert p.cards() == ["DOC_C:3"] and p.shown_page() == "DOC_C:3"


def test_after_a_failure_the_next_text_is_followed_again(open_page: Open) -> None:
    p = open_page(motion="reduce")
    bring_to(p, "error")
    p.wait(300)
    p.type("another question entirely")
    assert p.page.is_hidden("#failure") and p.state() == "preview"
    p.page.evaluate("() => window.calls[1].reject(new TypeError('Failed to fetch'))")
    p.page.wait_for_function("() => document.getElementById('previewnote').textContent")
    assert p.page.is_visible("#previewnote") and "not available" in p.text("#previewnote")


def test_a_preview_that_comes_after_the_answer_leaves_its_page_alone(open_page: Open) -> None:
    held: list[Any] = []
    p = open_page(images=lambda route, path: held.append(route), motion="reduce")
    p.type("one two three")
    p.enter()
    p.finish(B)
    p.page.wait_for_selector(".cite")
    p.page.evaluate("() => window.calls[0].reject(new TypeError('Failed to fetch'))")
    p.page.wait_for_timeout(50)
    for route in held:
        route.fulfill(content_type="image/png", body=PNG)
    p.page.wait_for_selector(".box.cited.active")  # the cited page still turns in
    assert p.shown_page() == "DOC_B:2"

    q = open_page(motion="reduce")
    q.type("one two three")
    q.enter()
    q.finish(B)
    q.answer(0, A, B)  # late, and it brings the cited page's card
    assert q.page.locator(".card.cited").get_attribute("data-key") == "DOC_B:2"


def test_the_keyboard_never_loses_its_place(open_page: Open) -> None:
    focus = "() => document.activeElement.id || document.activeElement.className"
    p = open_page(motion="reduce")
    p.page.locator("#examples button").first.press("Enter")
    assert p.page.evaluate(focus) == "reply"
    p.send("error", status=502, error="the model call failed")
    p.page.evaluate("() => window.end()")
    p.page.wait_for_selector("#go:not([disabled])")
    p.page.press("#retry", "Enter")
    assert p.page.evaluate(focus) == "reply"
    p.finish(A)
    p.page.wait_for_selector("#go:not([disabled])")
    p.page.press("#go", "Enter")
    assert p.page.evaluate(focus) == "reply"
    for _ in range(10):
        if p.page.is_enabled("#zoomin"):
            p.page.press("#zoomin", "Enter")
    assert p.page.is_disabled("#zoomin") and p.page.evaluate(focus) == "zoomreset"


def test_asking_nothing_says_what_to_do(open_page: Open) -> None:
    p = open_page(motion="reduce")
    p.page.click("#go")
    assert p.text("#hint") == "Type a question first, or choose one below."
    assert p.text("#say") == p.text("#hint")
    p.page.fill("#q", "a?")
    assert p.text("#hint").startswith("The closest pages appear while you type.")
    p.enter()
    assert p.text("#hint") == "Type at least 3 characters."
    assert p.page.evaluate("() => window.asked") == []


def test_the_closest_pages_are_announced_once_when_the_typing_rests(open_page: Open) -> None:
    p = open_page(motion="reduce")
    bring_to(p, "preview")
    assert p.text("#say") == ""
    p.wait(450)
    assert p.text("#say") == "5 closest pages found by search. Press Enter for the answer."
    p.page.evaluate("() => { document.getElementById('say').textContent = ''; }")
    p.type("one two three four")
    p.answer(1, B)
    p.wait(1000)
    assert p.text("#say") == ""  # once per question


def test_a_reranker_that_is_off_is_not_claimed(open_page: Open) -> None:
    p = open_page(motion="reduce", still=False, health={"ready": False, "error": None})
    p.page.evaluate("() => { window.rerank = false; window.health = null; }")
    p.page.wait_for_function("() => document.body.dataset.server === 'ready'")
    p.type("one two three")
    p.answer(0, A)
    p.enter()
    p.finish(B)
    p.page.wait_for_selector("#viewnote:not([hidden])")
    assert p.text("#viewnote").endswith(f"different page: {place(A)}.")


def test_a_page_without_an_image_says_so_and_gets_no_box(open_page: Open) -> None:
    p = open_page(motion="reduce", images=lambda route, path: route.fulfill(body="", status=200))
    bring_to(p, "answered")
    assert p.text(".viewer") == "The image of this page is not available."
    assert p.boxes() == [] and p.page.locator(".cite").count() == 2


TALL = (
    "<svg xmlns='http://www.w3.org/2000/svg' width='1224' height='1584'>"
    "<rect width='1224' height='1584' fill='#fff'/></svg>"
)


def tall(route: Any, path: str) -> None:
    route.fulfill(content_type="image/svg+xml", body=TALL)


def test_on_a_phone_the_box_is_drawn_when_it_is_seen(open_page: Open) -> None:
    p = open_page(size=(390, 320), images=tall)  # held sideways, say: the page is below the screen
    bring_to(p, "preview")
    p.enter()
    p.finish(B)
    p.page.wait_for_selector(".viewer[data-key='DOC_B:2'] .box.cited.active", state="attached")
    moves = (
        "() => [...document.querySelectorAll('.box.active i')]"
        ".flatMap((e) => e.getAnimations()).map((a) => a.playState)"
    )
    p.page.wait_for_timeout(1500)  # it would be over by now
    assert p.page.evaluate(moves) == ["paused"] * 4
    p.page.evaluate("() => document.querySelector('.box.active').scrollIntoView()")
    p.page.wait_for_function(
        "() => !document.querySelector('.box.active i').getAnimations().length"
    )


def test_turning_a_tablet_keeps_the_box_in_view(open_page: Open) -> None:
    p = open_page(motion="reduce", size=(1024, 600), images=tall)
    bring_to(p, "answered")
    where = "() => document.getElementById('viewerwrap').scrollTop"
    at = p.page.evaluate(where)
    assert at > 0
    p.page.set_viewport_size({"width": 700, "height": 1024})
    p.page.wait_for_timeout(50)
    p.page.set_viewport_size({"width": 1024, "height": 600})
    p.page.wait_for_function(
        "(at) => document.getElementById('viewerwrap').scrollTop === at", arg=at
    )


def test_zoomed_in_a_wide_box_still_shows_its_label(open_page: Open) -> None:
    p = open_page(motion="reduce", images=tall)
    bring_to(p, "preview")
    for _ in range(3):
        p.page.click("#zoomin")
    p.enter()
    p.finish(B)
    assert p.shown_page() == "DOC_B:2"
    seen = (
        "() => { const l = document.querySelector('.box.active .box-label').getBoundingClientRect(),"
        " w = document.getElementById('viewerwrap').getBoundingClientRect();"
        " return l.left >= w.left && l.right <= w.right && l.top >= w.top && l.bottom <= w.bottom; }"
    )
    assert p.page.evaluate(seen)

"""How the demo page previews while someone types (PROGRESS.md D79), in headless Chromium with
no server: the throttle, late results, the final text's own request, and the preview's motion.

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
# every /retrieve request waits in window.calls; /query and the rest answer as set below
FAKE_FETCH = """
(() => {
  window.calls = [];
  window.asked = [];
  window.fetch = (url, opts) => {
    if (url.startsWith('/health')) return Promise.resolve(new Response(JSON.stringify({ ready: true, run_hash: 'x' })));
    if (url.startsWith('/query')) { window.asked.push(JSON.parse(opts.body).question); return new Promise(() => {}); }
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

        def _open(motion: str = "no-preference", images: Any = None) -> Page:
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
            page.clock.install(time=0)
            page.goto("http://demo.test/")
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
    assert len(p.sent()) == 2 and "5 ms" in str(p.page.text_content("#previewnote"))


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


def test_enter_stops_the_preview_except_the_questions_own(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.type("one two three four")
    p.page.press("#q", "Enter")
    p.answer(0, A)  # for a text that is not the question
    p.wait(5000)
    assert p.sent() == ["one two three"] and p.cards() == []
    assert p.page.evaluate("() => window.asked") == ["one two three four"]

    q = open_page()
    q.type("one two three")
    q.page.press("#q", "Enter")
    q.answer(0, A)
    assert q.cards() == ["DOC_A:1"] and q.page.evaluate("() => window.asked") == ["one two three"]

    r = open_page()
    r.type("one two three")
    r.answer(0, A)
    r.type("one two three four")  # due in 250 ms
    assert r.page.get_attribute("#previewnote", "aria-busy") == "true"
    r.page.press("#q", "Enter")
    r.wait(5000)
    assert r.sent() == ["one two three"]  # the answer took its place
    assert r.page.get_attribute("#previewnote", "aria-busy") == "false"


def test_a_failed_preview_says_so_and_the_next_one_still_goes(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.type("one two three four")
    p.page.evaluate("() => window.calls[0].reject(new Error('offline'))")
    assert p.page.text_content("#previewnote") == "preview unavailable (offline)"
    p.wait(300)
    p.answer(1, A)
    assert p.cards() == ["DOC_A:1"] and "1 pages" in str(p.page.text_content("#previewnote"))


# every animation now running in the page: how long it lasts, delay included
RUNNING = """() => document.getAnimations().map((a) => a.effect.getComputedTiming().endTime)"""


def test_the_motion_takes_200_ms_and_unchanged_parts_do_not_move(open_page: Open) -> None:
    p = open_page()
    p.type("one two three")
    p.answer(0, A, B, C, D, E)
    ends = p.page.evaluate(RUNNING)
    assert len(ends) >= 5 and max(ends) <= 200, ends
    p.shown_page()
    p.page.wait_for_function("() => document.getAnimations().length === 0")
    p.page.evaluate(
        "() => { window.kept = [...document.querySelectorAll('.card, .viewer, .viewer rect')]; }"
    )

    p.wait(300)
    p.type("one two three four")
    p.answer(1, A, B, C, D, E)  # the same pages: nothing is redrawn and nothing moves
    assert p.page.evaluate(RUNNING) == []
    assert p.page.evaluate(
        "() => { const now = [...document.querySelectorAll('.card, .viewer, .viewer rect')];"
        " return now.length === window.kept.length && now.every((n, i) => n === window.kept[i]); }"
    )

    p.wait(300)
    p.type("one two three four five")
    p.answer(2, B, A, C, D, F)  # two swap, one is new, the best page turns
    ends = p.page.evaluate(RUNNING)
    assert ends and max(ends) <= 200, ends
    moving = p.page.evaluate(
        "() => [...document.querySelectorAll('.card')].filter((c) => c.getAnimations().length)"
        ".map((c) => c.dataset.key)"
    )
    assert moving == ["DOC_B:2", "DOC_A:1", "DOC_F:6"]
    assert p.shown_page() == "DOC_B:2"
    assert p.page.locator("#viewerwrap .viewer").count() == 1  # the page under it is gone


def test_reduced_motion_changes_the_page_at_once(open_page: Open) -> None:
    p = open_page(motion="reduce")
    p.type("one two three")
    p.answer(0, A, B, C)
    p.wait(300)
    p.type("one two three four")
    p.answer(1, B, D, A)
    assert p.page.evaluate(RUNNING) == []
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

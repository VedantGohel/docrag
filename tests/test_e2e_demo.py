"""The demo page end to end in headless Chromium (PROGRESS.md D76).

Type a question key by key, see the search preview follow it (page cards and the dashed "best
match so far" box), wait without answering, press Enter, and end on a grounded citation drawn on its
page with the solid "cited by the answer" box. A second pass does the same with reduced motion.

It serves the offline sample with the stub models (no key, no download). CI runs it in its own
job after `playwright install`, with DOCRAG_E2E=1; elsewhere it is skipped.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
import yaml

from docrag.config import SAMPLE_CONFIG
from docrag.demo_record import PAGE_READY_JS
from docrag.demo_shot import PAGE_JS, READY_JS, wait_ready

pytestmark = pytest.mark.skipif(
    os.environ.get("DOCRAG_E2E") != "1",
    reason="headless-browser test: set DOCRAG_E2E=1 (needs `playwright install chromium`)",
)

QUESTION = "How many manufacturing plants does Bolt operate?"
KEY_DELAY_MS = 50  # steady typing; the page asks for a preview about every 250 ms meanwhile


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture
def demo_url(tmp_path: Path) -> Iterator[str]:
    """`docrag serve` on the offline sample, built under the test's own data folders."""
    from docrag.index.store import reset_qdrant
    from docrag.sample import prepare_sample

    manifest = tmp_path / "sample" / "manifest.json"
    reset_qdrant()
    try:
        prepare_sample(manifest)
    finally:
        reset_qdrant()
    overlay = yaml.safe_load(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    overlay["corpus"] = {**overlay.get("corpus", {}), "manifest": manifest.as_posix()}
    overlay_path = tmp_path / "e2e_sample.yaml"
    overlay_path.write_text(yaml.safe_dump(overlay), encoding="utf-8")

    port = _free_port()
    env = {**os.environ, "DOCRAG_STUB": "1", "DOCRAG_CONFIG": str(overlay_path)}
    env.pop("DOCRAG_ARM", None)
    cmd = [sys.executable, "-m", "docrag", "serve", "--host", "127.0.0.1", "--port", str(port)]
    server = subprocess.Popen(cmd, env=env)
    url = f"http://127.0.0.1:{port}"
    try:
        wait_ready(url, timeout_s=180, poll_s=1.0)
        yield url
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


def _type_preview_enter(page, url: str) -> dict[str, object]:  # type: ignore[no-untyped-def]
    requests: list[str] = []
    prepared: list[str] = []
    page.on("request", lambda r: requests.append(r.url))
    page.on(
        "request",
        lambda r: (
            prepared.append(r.post_data_json["question"]) if r.url.endswith("/prepare") else None
        ),
    )
    page.goto(url)
    page.wait_for_function(PAGE_READY_JS)
    page.click("#q")
    page.keyboard.type(QUESTION, delay=KEY_DELAY_MS)
    while_typing = len([u for u in requests if "/retrieve?" in u])

    # the search preview: page cards, the best one marked, its dashed box on the page
    page.wait_for_selector("#cards .card.best", timeout=15_000)
    page.wait_for_selector("#viewerwrap .box.preview", timeout=15_000)
    page.wait_for_function(PAGE_JS, timeout=15_000)
    page.wait_for_function(
        "() => { const i = document.querySelector('#cards .card.best img');"
        " return i && i.complete && i.naturalWidth > 0; }",
        timeout=15_000,
    )
    preview_label = page.text_content(".box.preview .box-label")
    best_card = page.text_content("#cards .card.best .where") or ""
    thumb_width = page.eval_on_selector("#cards .card.best img", "i => i.naturalWidth")

    # a pause never answers: only Enter does
    page.wait_for_timeout(1500)
    asked_before_enter = [u for u in requests if u.endswith("/query")]
    previews = [u for u in requests if "/retrieve?" in u]
    answer_before_enter = page.text_content("#answer")

    page.keyboard.press("Enter")
    page.wait_for_function(READY_JS, timeout=60_000)
    page.wait_for_selector("#viewerwrap .box.cited.active", timeout=15_000)
    page.wait_for_function(PAGE_JS, timeout=15_000)
    return {
        "preview_label": preview_label,
        "best_card": best_card,
        "thumb_width": thumb_width,
        "asked_before_enter": asked_before_enter,
        "previews": previews,
        "while_typing": while_typing,
        "prepared": prepared,
        "answer_before_enter": answer_before_enter,
        "asked": [u for u in requests if u.endswith("/query")],
        "error": (page.text_content("#err") or "").strip(),
        "answer": (page.text_content("#answer") or "").strip(),
        "meta": page.text_content("#meta") or "",
        "cited_label": page.text_content(".box.cited .box-label"),
        "title": (page.text_content("#pagetitle") or "").replace("\xa0", " "),
        "cites": page.eval_on_selector_all(
            ".cite", "cs => cs.map(c => c.textContent.replaceAll('\\u00a0', ' '))"
        ),
        "note_shown": page.is_visible("#viewnote"),
        "preview_boxes_left": page.eval_on_selector_all(
            "#viewerwrap .box.preview", "bs => bs.length"
        ),
    }


def test_type_preview_then_enter_ends_on_a_drawn_citation(demo_url: str) -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            for motion in ("no-preference", "reduce"):
                ctx = browser.new_context(
                    viewport={"width": 1280, "height": 860}, reduced_motion=motion
                )
                got = _type_preview_enter(ctx.new_page(), demo_url)
                ctx.close()

                assert got["preview_label"] == "best match so far (search only)", motion
                assert "2024, p." in str(got["best_card"]) and got["thumb_width"] == 300, got
                assert got["asked_before_enter"] == [] and got["answer_before_enter"] == "", got
                # previews during the typing, at most one per 250 ms and not one per key; the
                # last is for the whole question (D79)
                previews = [
                    parse_qs(urlparse(u).query)["q"][0]
                    for u in got["previews"]  # type: ignore[attr-defined]
                ]
                assert got["while_typing"] >= 2, got  # type: ignore[operator]
                assert len(previews) < len(QUESTION) / 2 and previews[-1] == QUESTION, previews
                assert len(previews) == len(set(previews)), previews

                assert got["error"] == "" and got["answer"], got
                assert len(got["asked"]) == 1, got["asked"]
                # the question's search ran once, in the pause, and the answer used it (D80)
                assert got["prepared"][-1] == QUESTION, got["prepared"]  # type: ignore[index]
                assert got["prepared"].count(QUESTION) == 1  # type: ignore[attr-defined]
                assert "done while typing" in str(got["meta"]), got["meta"]
                assert "0 ungrounded" in str(got["meta"]) and got["cites"], got
                assert got["cited_label"] == "cited by the answer", got
                assert got["preview_boxes_left"] == 0 and got["note_shown"] is True, got
                assert str(got["title"]).startswith(f"{got['cites'][0]} of "), got  # type: ignore[index]
                assert str(got["title"]).endswith(" cited page"), got
        finally:
            browser.close()

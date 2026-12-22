"""A screenshot of the demo answering one question (``docrag demo-screenshot``), for the README.

Starts ``docrag serve`` on a local port with the base config, waits until the pipeline is
ready, opens the demo page in headless Chromium (Playwright), asks the question, waits for the
answer and its citations (the first cited region is drawn on its page), and saves a PNG. The
server is stopped afterwards. One real answer is generated, so it costs one generator call.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_QUESTION = "What was Apple's total net sales in fiscal 2024?"
READY_JS = (
    "() => document.getElementById('meta').textContent.length > 0"
    " || document.getElementById('err').textContent.length > 0"
)
# the viewer is aria-busy from the request for a page until that page lies flat (D79)
PAGE_JS = (
    "() => { const w = document.getElementById('viewerwrap'), i = w.querySelector('img');"
    " return w.getAttribute('aria-busy') !== 'true' && (!i || (i.complete && i.naturalWidth > 0)); }"
)


def install_browser() -> None:
    """Chromium for Playwright, with its system libraries (needs root, as on Kaggle)."""
    subprocess.run(
        [sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True
    )


def wait_ready(url: str, timeout_s: float, poll_s: float = 3.0) -> dict[str, Any]:
    end = time.time() + timeout_s
    last: dict[str, Any] = {}
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=10) as r:
                last = json.loads(r.read().decode("utf-8"))
            if last.get("ready"):
                return last
            if last.get("error"):
                raise RuntimeError(f"the pipeline did not load: {last['error']}")
        except OSError:
            pass  # not listening yet
        time.sleep(poll_s)
    raise TimeoutError(f"the demo was not ready after {timeout_s:.0f} s: {last}")


@contextmanager
def served(
    port: int, arm: str | None = None, ready_timeout_s: float = 900, warm_up: bool = False
) -> Iterator[tuple[str, dict[str, Any]]]:
    """``docrag serve`` on a local port until the block ends: (its URL, its ready /health).
    With ``warm_up`` it retrieves once and loads the answer model's API client before it reports
    ready (``DOCRAG_WARM_UP``, D78, D84)."""
    url = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "docrag", "serve", "--host", "127.0.0.1", "--port", str(port)]
    if arm:
        cmd += ["--arm", arm]
    env = {**os.environ, "DOCRAG_WARM_UP": "1"} if warm_up else None
    server = subprocess.Popen(cmd, env=env)
    try:
        yield url, wait_ready(url, ready_timeout_s)
    finally:
        server.terminate()
        try:
            server.wait(timeout=30)
        except subprocess.TimeoutExpired:
            server.kill()


def capture(
    out: Path,
    question: str = DEFAULT_QUESTION,
    port: int = 8765,
    arm: str | None = None,
    ready_timeout_s: float = 900,
    answer_timeout_s: float = 300,
    viewport: tuple[int, int] = (1440, 900),
) -> dict[str, Any]:
    from playwright.sync_api import sync_playwright

    with served(port, arm, ready_timeout_s) as (url, health), sync_playwright() as pw:
        browser = pw.chromium.launch()
        # reduced motion: nothing is half drawn when the picture is taken
        page = browser.new_page(
            viewport={"width": viewport[0], "height": viewport[1]}, reduced_motion="reduce"
        )
        page.goto(url)
        page.fill("#q", question)
        page.click("#go")
        page.wait_for_function(READY_JS, timeout=answer_timeout_s * 1000)
        page.wait_for_function(PAGE_JS, timeout=60_000)
        error = page.text_content("#err") or ""
        answer = page.text_content("#answer") or ""
        meta = page.text_content("#meta") or ""
        out.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out))
        browser.close()
    if error.strip():
        raise RuntimeError(f"the demo showed an error: {error.strip()}")
    return {
        "path": str(out),
        "question": question,
        "answer": answer.strip(),
        "meta": meta.strip(),
        "run_hash": health.get("run_hash"),
    }

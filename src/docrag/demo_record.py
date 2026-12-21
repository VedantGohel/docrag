"""A short recording of the demo for the README (``docrag demo-record``, PROGRESS.md D77).

It serves the demo as ``docrag demo-screenshot`` does (the serving default unless an arm is
given), then:

1. times the search preview on the served index (``docrag.preview_latency``: the typing
   prefixes of the given questions; no model call) -> ``preview_latency.{json,md}``;
2. records headless Chromium (Playwright's video) while it types the question a phrase at a
   time, waits after each phrase until that phrase's preview has come back, then presses Enter
   and holds on the answer's cited region;
3. cuts the video to the typing and the answer and converts it with ffmpeg into a GIF under the
   size limit, lowering the frame rate and the width until it fits -> ``demo.gif``, with
   ``demo_record.json`` saying what was shown.

One answer is generated, so it costs one generator call; the previews cost nothing.
"""

from __future__ import annotations

import functools
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from docrag.demo_shot import PAGE_JS, READY_JS

MAX_GIF_BYTES = 8_000_000  # the README's limit for the animation
VIEWPORT = (1280, 800)
# (frames per second, width in pixels), tried in order until the GIF fits
GIF_STEPS: tuple[tuple[int, int], ...] = ((12, 960), (10, 960), (10, 800), (8, 800), (8, 640))
WORDS_PER_PHRASE = 5  # when no phrases are given; the first phrase needs 3 words to preview
TYPE_DELAY_MS = 45  # between keystrokes; well under the page's 300 ms pause
PAUSE_MS = 800  # after a phrase's preview arrives: the cards flip in and settle
HOLD_MS = 2500  # on the cited region at the end
LEAD_S = 0.4  # of the ready page kept before the first keystroke
STATUS_READY_JS = "() => document.getElementById('status').textContent.includes('ready')"
LATENCY_KEYS = ("requests", "client_p50_ms", "client_p95_ms", "server_p50_ms", "server_p95_ms")


def phrases(question: str, words: int = WORDS_PER_PHRASE) -> list[str]:
    """The question in groups of ``words`` words, as typed: every group after the first starts
    with its space, so the field never ends in a space while the preview shows."""
    if words < 3:
        raise ValueError("a phrase needs at least 3 words: the page previews from 3 words on")
    ws = question.split()
    groups = [" ".join(ws[i : i + words]) for i in range(0, len(ws), words)]
    return groups[:1] + [" " + g for g in groups[1:]]


def preview_query(url: str) -> str | None:
    """The question of a ``/retrieve`` request, or None for any other URL."""
    parts = urllib.parse.urlparse(url)
    if not parts.path.endswith("/retrieve"):
        return None
    return urllib.parse.parse_qs(parts.query).get("q", [""])[0]


def preview_for(want: str) -> Callable[[Any], bool]:
    """A response predicate: the ``/retrieve`` answer for exactly ``want``."""
    return lambda r: preview_query(r.url) == want


def find_ffmpeg(
    install: bool = False, run: Callable[..., Any] = subprocess.run, platform: str = sys.platform
) -> str:
    """ffmpeg on the PATH; with ``install`` on Linux (Kaggle, as root) it is installed first."""
    exe = shutil.which("ffmpeg")
    if exe is None and install and platform.startswith("linux"):
        run(["apt-get", "update", "-qq"], check=True)
        run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)
        exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError(
            "ffmpeg is not installed: install it (apt-get install ffmpeg) or pass --install"
        )
    return exe


def gif_command(
    ffmpeg: str, src: Path, dst: Path, start_s: float, duration_s: float, fps: int, width: int
) -> list[str]:
    """One pass: a palette made from the clip itself, then the clip drawn with it."""
    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=128:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle"
    )
    return [
        ffmpeg, "-y", "-loglevel", "error",
        "-ss", f"{start_s:.2f}", "-t", f"{duration_s:.2f}", "-i", str(src),
        "-vf", vf, "-loop", "0", str(dst),
    ]  # fmt: skip


def to_gif(
    ffmpeg: str,
    src: Path,
    dst: Path,
    start_s: float,
    duration_s: float,
    max_bytes: int = MAX_GIF_BYTES,
    steps: tuple[tuple[int, int], ...] = GIF_STEPS,
    run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """The first of ``steps`` whose GIF is at most ``max_bytes``; raises if none is."""
    tried: list[dict[str, int]] = []
    for fps, width in steps:
        run(gif_command(ffmpeg, src, dst, start_s, duration_s, fps, width), check=True)
        size = dst.stat().st_size
        tried.append({"fps": fps, "width": width, "bytes": size})
        if size <= max_bytes:
            return {"fps": fps, "width": width, "bytes": size, "tried": tried}
    dst.unlink(missing_ok=True)
    raise RuntimeError(f"no GIF under {max_bytes:,} bytes: {tried}")


def record_video(
    url: str,
    typed: list[str],
    out_webm: Path,
    viewport: tuple[int, int] = VIEWPORT,
    type_delay_ms: int = TYPE_DELAY_MS,
    pause_ms: int = PAUSE_MS,
    hold_ms: int = HOLD_MS,
    answer_timeout_s: float = 300,
) -> dict[str, Any]:
    """Type ``typed`` phrase by phrase, waiting for each phrase's preview, press Enter, hold on
    the answer; the video goes to ``out_webm``. Times are seconds into the video."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import ViewportSize, sync_playwright

    size: ViewportSize = {"width": viewport[0], "height": viewport[1]}
    shown: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=size, record_video_dir=tmp, record_video_size=size)
        t0 = time.monotonic()  # the video starts with the page
        page = ctx.new_page()
        page.goto(url)
        page.wait_for_function(STATUS_READY_JS, timeout=60_000)
        page.click("#q")
        page.wait_for_timeout(600)
        start = time.monotonic() - t0
        so_far = ""
        for ph in typed:
            so_far += ph
            want = so_far.strip()
            with page.expect_response(preview_for(want), timeout=30_000) as resp:
                page.locator("#q").press_sequentially(ph, delay=type_delay_ms)
            d = resp.value.json()
            best = d["pages"][0] if d.get("pages") else None
            shown.append(
                {
                    "q": want,
                    "at_s": round(time.monotonic() - t0, 2),
                    "best": f"{best['doc_id']} p{best['page']}" if best else None,
                    "latency_ms": d.get("latency_ms"),
                }
            )
            page.wait_for_timeout(pause_ms)
        asked = time.monotonic() - t0
        page.keyboard.press("Enter")
        page.wait_for_function(READY_JS, timeout=answer_timeout_s * 1000)
        answered = time.monotonic() - t0
        page.wait_for_function(PAGE_JS, timeout=60_000)
        cited = page.locator("#viewerwrap rect.cited.active")
        try:
            cited.first.wait_for(timeout=15_000)
            drawn = True
        except PlaywrightTimeout:  # no grounded citation to draw: recorded and reported
            drawn = False
        page.wait_for_timeout(hold_ms)
        end = time.monotonic() - t0
        texts = {
            k: (page.text_content(sel) or "").strip()
            for k, sel in (
                ("answer", "#answer"),
                ("meta", "#meta"),
                ("error", "#err"),
                ("note", "#viewnote"),
                ("page", "#pagetitle"),
            )
        }
        video = page.video
        ctx.close()  # writes the video
        if video is None:
            raise RuntimeError("Playwright recorded no video")
        out_webm.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(video.path(), out_webm)
        browser.close()
    if texts["error"]:
        raise RuntimeError(f"the demo showed an error: {texts['error']}")
    return {
        "start_s": round(start, 2),
        "asked_s": round(asked, 2),
        "answered_s": round(answered, 2),
        "end_s": round(end, 2),
        "previews": shown,
        "cited_box_drawn": drawn,
        **texts,
    }


def typed_phrases(question: str | None, given: list[str] | None, default: str) -> list[str]:
    """``given`` phrases as typed (each after the first starts with its space), or the
    question in groups of words."""
    if given:
        if question:
            raise ValueError("give the question or its phrases, not both")
        if len(given[0].split()) < 3:
            raise ValueError("the first phrase needs at least 3 words: the page previews from 3")
        return [given[0].strip()] + [" " + p.strip() for p in given[1:]]
    return phrases(question or default)


def record(
    out_dir: Path,
    typed: list[str],
    port: int = 8765,
    arm: str | None = None,
    latency_questions: list[str] | None = None,
    latency_n: int = 0,
    latency_label: str = "",
    max_bytes: int = MAX_GIF_BYTES,
    ffmpeg: str = "ffmpeg",
    ready_timeout_s: float = 900,
) -> dict[str, Any]:
    """Serve, time the preview (if ``latency_n``), record, convert; writes ``demo.webm``,
    ``demo.gif``, ``demo_record.json`` and ``preview_latency.{json,md}`` to ``out_dir``."""
    from docrag.demo_shot import served
    from docrag.offload.common import write_json
    from docrag.preview_latency import get_json, markdown, measure

    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"question": "".join(typed), "phrases": [p.strip() for p in typed]}
    # The server retrieves once before it reports ready (no model call), so neither the timed
    # previews nor the recorded answer wait for the embedder or reranker to load (D78).
    with served(port, arm, ready_timeout_s, warm_up=True) as (url, health):
        run_hash = health.get("run_hash")
        info["run_hash"] = run_hash
        info["warm_up_s"] = health.get("warm_up_s")
        if latency_n > 0 and latency_questions:
            warm_get = functools.partial(get_json, timeout=ready_timeout_s)
            lat = {
                **measure(url, latency_questions, n=latency_n, warm_get=warm_get),
                "label": latency_label,
            }
            write_json(out_dir / "preview_latency.json", {**lat, "run_hash": run_hash})
            (out_dir / "preview_latency.md").write_text(
                markdown(lat, latency_label, run_hash), encoding="utf-8"
            )
            info["preview_latency"] = {k: lat[k] for k in LATENCY_KEYS}
        webm = out_dir / "demo.webm"
        video = record_video(url, typed, webm)
    start = max(0.0, video["start_s"] - LEAD_S)
    duration = video["end_s"] - start
    info["video"] = video
    # written before the conversion too: if no GIF fits, the record and demo.webm remain
    write_json(out_dir / "demo_record.json", info)
    gif = to_gif(ffmpeg, webm, out_dir / "demo.gif", start, duration, max_bytes)
    info["gif"] = {**gif, "path": str(out_dir / "demo.gif"), "duration_s": round(duration, 2)}
    write_json(out_dir / "demo_record.json", info)
    return info

"""A short recording of the demo for the README (``docrag demo-record``, PROGRESS.md D77).

It serves the demo as ``docrag demo-screenshot`` does (the serving default unless an arm is
given), then:

1. times the search preview on the served index (``docrag.preview_latency``: the typing
   prefixes of the given questions; no model call) -> ``preview_latency.{json,md}``;
2. records headless Chromium at 1440 px, the page's full layout, while it types the question at a
   steady speed, without stops, as the page's previews follow it; it presses Enter a fixed second
   after the last key, whatever the server has done by then, and holds on the answer's cited
   region -> ``demo.mov`` (lossless), and a still of that last view -> ``demo_answered.png``;
3. trims the video's start and end to the typing and the answer and converts it with ffmpeg into
   a GIF under the size limit, lowering the frame rate and the width until it fits ->
   ``demo.gif``. Nothing in between is cut or sped up.

The video is made of the browser's own frames, each shown for as long as it was on screen (D82).
Playwright's recorder compresses them to a low bit rate: small text blurs, and the noise makes a
GIF about three times as large.

``demo_record.json`` says what was shown and when (D79): each preview, and the six steps of the
answer the page marks (Enter, request received, retrieval done, first text, answer shown, box
drawn), next to the times the app reported for the same answer: what it waited for the search,
how much of that search ran while the question was typed (D80), and the model.

One answer is generated, so it costs one generator call; the previews and the prepared search cost
nothing. With ``unprepared`` the same question is asked once more without a prepared search, not
recorded, to compare the two times: a second generator call.
"""

from __future__ import annotations

import base64
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from docrag.demo_shot import PAGE_JS, READY_JS
from docrag.utils.logging import get_logger

log = get_logger(__name__)

MAX_GIF_BYTES = 8_000_000  # the README's limit for the animation
VIEWPORT = (1440, 900)
VIDEO_FPS = 60  # the GIF's rates divide it (all but the slowest), so its motion is even
FRAMES_FILE = "frames.json"  # the frames' times, next to the frames
# (frames per second, width in pixels), tried in order until the GIF fits
GIF_STEPS: tuple[tuple[int, int], ...] = (
    (20, 1440),
    (15, 1440),
    (15, 1200),
    (12, 1200),
    (10, 1080),
    (10, 960),
    (8, 960),
    (8, 800),
)
TYPE_DELAY_MS = 60  # between keystrokes, steady: a fast typist
PAUSE_MS = 1000  # between the last key and Enter: a fixed glance at the page, never a wait
HOLD_MS = 2000  # on the cited region once it is drawn
LEAD_S = 0.4  # of the ready page kept before the first keystroke
PAGE_READY_JS = "() => document.body.dataset.server === 'ready'"
# the page's User Timing marks (frontend/assets/app.js), and the names they get in the record
PREVIEW_MARK = "docrag:preview"
TIMELINE = {
    "enter": "docrag:enter",
    "request_received": "docrag:request-received",  # the server's first event is on the page
    "retrieval_done": "docrag:retrieval-done",  # search and reranking
    "first_text": "docrag:first-text",  # the reply streams: the answer's first words
    "answer_shown": "docrag:answer-shown",
    "box_drawn": "docrag:box-drawn",
}
BOX_DRAWN_JS = f"() => performance.getEntriesByName('{TIMELINE['box_drawn']}').length > 0"
MARKS_JS = (
    "() => performance.getEntriesByType('mark').filter((m) => m.name.startsWith('docrag:'))"
    ".map((m) => ({ name: m.name, epoch_ms: performance.timeOrigin + m.startTime,"
    " detail: m.detail }))"
)
RECORDING_ANSWERS = 2  # generator calls of a recording with ``unprepared``, at most
LATENCY_KEYS = ("requests", "client_p50_ms", "client_p95_ms", "server_p50_ms", "server_p95_ms")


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
    """One pass: a palette made from the clip itself, then the clip drawn with it. The page has
    few colours and flat areas, so there is no dithering: it would be noise, and larger."""
    vf = (
        f"fps={fps},scale={width}:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=128:stats_mode=full[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    return [
        ffmpeg, "-y", "-loglevel", "error",
        "-ss", f"{start_s:.2f}", "-t", f"{duration_s:.2f}", "-i", str(src),
        "-vf", vf, "-loop", "0", str(dst),
    ]  # fmt: skip


class Screencast:
    """The frames the browser paints, exact and each with its time (DevTools
    ``Page.startScreencast``). One comes when the page changes and none while it stands still; a
    busy machine skips some. They are kept as PNG files in ``folder``, and ``stop`` writes their
    times next to them: the folder is all ``make_video`` needs."""

    def __init__(self, cdp: Any, folder: Path) -> None:
        self.cdp, self.folder = cdp, folder
        self.frames: list[tuple[float, str]] = []  # (seconds since the epoch, file name)
        self.stopped = False
        cdp.on("Page.screencastFrame", self._keep)
        cdp.send("Page.startScreencast", {"format": "png"})

    def _keep(self, event: dict[str, Any]) -> None:
        if self.stopped:  # it was on its way
            return
        name = f"{len(self.frames):06d}.png"
        (self.folder / name).write_bytes(base64.b64decode(event["data"]))
        self.frames.append((event["metadata"]["timestamp"], name))
        self.cdp.send("Page.screencastFrameAck", {"sessionId": event["sessionId"]})

    def stop(self, end: float) -> float:
        """Ends the recording at ``end``; returns the time of its first frame."""
        self.stopped = True
        self.cdp.send("Page.stopScreencast")
        if not self.frames:
            raise RuntimeError("the browser sent no frames")
        # the browser encodes several at once, so two can arrive in the wrong order
        self.frames.sort()
        record = {"end": end, "frames": self.frames}
        (self.folder / FRAMES_FILE).write_text(json.dumps(record), encoding="utf-8")
        return self.frames[0][0]


def on_screen(frames: list[tuple[float, str]], end: float, fps: int = VIDEO_FPS) -> list[str]:
    """The frame that was on screen at each tick of a steady clock, from the first frame to
    ``end``: the newest one painted by then. ``frames`` are in the order of their times."""
    t0 = frames[0][0]
    shown, i = [], 0
    for tick in range(round((end - t0) * fps)):
        while i + 1 < len(frames) and frames[i + 1][0] <= t0 + tick / fps + 1e-6:
            i += 1
        shown.append(frames[i][1])
    return shown


def video_command(ffmpeg: str, pattern: Path, dst: Path) -> list[str]:
    """Numbered pictures as a lossless video, with an encoder every ffmpeg has built in: x264 is
    a library some builds lack, and that would show only after the answer was paid for."""
    return [
        ffmpeg, "-y", "-loglevel", "error", "-framerate", str(VIDEO_FPS), "-i", str(pattern),
        "-c:v", "qtrle", "-pix_fmt", "rgb24", "-g", "600", str(dst),
    ]  # fmt: skip


def make_video(
    ffmpeg: str,
    folder: Path,
    out_video: Path,
    out_still: Path,
    run: Callable[..., Any] = subprocess.run,
) -> None:
    """The frames a ``Screencast`` left in ``folder`` as a video that shows each for as long as it
    was on screen, and the last of them as a still."""
    cast = json.loads((folder / FRAMES_FILE).read_text(encoding="utf-8"))
    shown = on_screen([(t, name) for t, name in cast["frames"]], cast["end"])
    shutil.copyfile(folder / shown[-1], out_still)
    with tempfile.TemporaryDirectory(dir=folder) as clock:
        for i, name in enumerate(shown):
            tick = Path(clock) / f"{i:06d}.png"
            try:
                os.link(folder / name, tick)
            except OSError:  # a file system without hard links
                shutil.copyfile(folder / name, tick)
        run(video_command(ffmpeg, Path(clock) / "%06d.png", out_video), check=True)


def check_ffmpeg(ffmpeg: str, run: Callable[..., Any] = subprocess.run) -> None:
    """Both conversions, on two small pictures. An ffmpeg that cannot do them has to show before
    the answer is paid for, not after."""
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name, colour in (("a.png", "white"), ("b.png", "red")):
            Image.new("RGB", (64, 40), colour).save(folder / name)
        record = {"end": 1.0, "frames": [[0.0, "a.png"], [0.5, "b.png"]]}
        (folder / FRAMES_FILE).write_text(json.dumps(record), encoding="utf-8")
        video, still, gif = (folder / f"check.{kind}" for kind in ("mov", "png", "gif"))
        make_video(ffmpeg, folder, video, still, run=run)
        to_gif(ffmpeg, video, gif, 0.1, 0.8, steps=((20, 64),), run=run)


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


def on_video(marks: list[dict[str, Any]], t0_epoch_s: float) -> dict[str, Any]:
    """The page's timing marks as seconds into the video that started at ``t0_epoch_s``: the
    previews it showed, the steps of the answer, and what the app itself reported. Browser and
    recorder run on one machine, so they share a clock."""

    def at(m: dict[str, Any]) -> float:
        return round(m["epoch_ms"] / 1000 - t0_epoch_s, 2)

    by_name = {m["name"]: m for m in marks}
    timeline = {
        key: at(by_name[name]) if name in by_name else None for key, name in TIMELINE.items()
    }
    enter = timeline["enter"]

    def since_enter(step: str) -> float | None:
        t = timeline[step]
        return None if enter is None or t is None else round(t - enter, 2)

    retrieved = by_name.get(TIMELINE["retrieval_done"], {}).get("detail") or {}
    return {
        "previews": [{**m["detail"], "at_s": at(m)} for m in marks if m["name"] == PREVIEW_MARK],
        "timeline_s": timeline,
        "enter_to_first_text_s": since_enter("first_text"),
        "enter_to_answer_s": since_enter("answer_shown"),
        "app_reported": by_name.get(TIMELINE["answer_shown"], {}).get("detail"),
        "context": retrieved.get("context"),  # [chunk id, score] of each item, in order
    }


def ask_unprepared(
    url: str, question: str, context: list[Any] | None, timeout_s: float = 300
) -> dict[str, Any]:
    """The streamed answer to ``question`` when nothing was prepared for it, timed from the request
    (D80). A second space after the first word makes it a text the server has not seen: no kept
    search and no cached reply, while the models read the same words. ``same_context`` says
    whether its search gave what the recorded question's gave: ids, order and scores."""
    first, rest = question.split(" ", 1)
    body = json.dumps({"question": f"{first}  {rest}", "stream": True}).encode()
    req = urllib.request.Request(
        f"{url}/query", data=body, headers={"content-type": "application/json"}
    )
    at: dict[str, float] = {}
    events: dict[str, Any] = {}
    event = ""
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as reply:
        for raw in reply:
            line = raw.decode("utf-8").strip()
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = json.loads(line[5:])
                if event == "answer_delta" and not data.get("text"):
                    continue
                at.setdefault(event, round(time.perf_counter() - t0, 2))
                events[event] = data
    if "answer" not in events:
        raise RuntimeError(f"no answer: {events.get('error', {}).get('error', 'the stream ended')}")
    answer = events["answer"]
    found = [[c["chunk_id"], c["score"]] for c in events["retrieved"]["context"]]
    pairs = list(zip(found, context or [], strict=False))
    same_ids = context is not None and [c for c, _ in found] == [c for c, _ in context]
    parts = ("latency_ms", "retrieve_ms", "search", "search_ms", "generate_ms", "model")
    return {
        "request_to_first_text_s": at.get("answer_delta"),
        "request_to_answer_s": at["answer"],
        "app_reported": {k: answer[k] for k in parts},
        "answer": answer["answer"],
        "citations": answer["citations"],
        "cost_usd": answer["cost_usd"],
        "same_context": found == context,
        "largest_score_difference": max((abs(a[1] - b[1]) for a, b in pairs), default=0.0)
        if same_ids
        else None,
    }


def record_video(
    url: str,
    question: str,
    frames_dir: Path,
    viewport: tuple[int, int] = VIEWPORT,
    type_delay_ms: int = TYPE_DELAY_MS,
    pause_ms: int = PAUSE_MS,
    hold_ms: int = HOLD_MS,
    answer_timeout_s: float = 300,
) -> dict[str, Any]:
    """Type ``question`` at a steady speed while the page previews it, press Enter ``pause_ms``
    after the last key, and hold on the answer; the frames go to ``frames_dir`` for ``make_video``.
    Nothing is waited for before Enter, so what the page had ready by then is what a visitor would
    have. Times are seconds into the video, which is never sped up or cut inside."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout
    from playwright.sync_api import ViewportSize, sync_playwright

    size: ViewportSize = {"width": viewport[0], "height": viewport[1]}
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        ctx = browser.new_context(viewport=size)
        page = ctx.new_page()
        page.goto(url)
        page.wait_for_function(PAGE_READY_JS, timeout=60_000)
        page.wait_for_load_state("networkidle")  # the sheets behind the question
        cast = Screencast(ctx.new_cdp_session(page), frames_dir)
        page.click("#q")
        page.wait_for_timeout(1200)  # the caret blinks: there is a frame before the first key
        start = time.time()
        page.locator("#q").press_sequentially(question, delay=type_delay_ms, timeout=120_000)
        typed = time.time()
        page.wait_for_timeout(pause_ms)
        page.keyboard.press("Enter")
        page.wait_for_function(READY_JS, timeout=answer_timeout_s * 1000)
        try:
            page.wait_for_function(PAGE_JS, timeout=60_000)
            page.wait_for_function(BOX_DRAWN_JS, timeout=15_000)
            drawn = True
        except PlaywrightTimeout:  # no grounded citation to draw: recorded and reported
            drawn = False
        page.wait_for_timeout(hold_ms)
        end = time.time()
        t0 = cast.stop(end)  # the video starts with the first frame
        marks = page.evaluate(MARKS_JS)
        texts = {
            k: (page.text_content(sel) or "").replace("\u00a0", " ").strip()
            for k, sel in (
                ("answer", "#answer"),
                ("meta", "#meta"),
                ("error", "#err"),
                ("note", "#viewnote"),
                ("page", "#pagetitle"),
            )
        }
        browser.close()
    if texts["error"]:
        raise RuntimeError(f"the demo showed an error: {texts['error']}")
    return {
        "start_s": round(start - t0, 2),
        "typed_s": round(typed - t0, 2),
        "pause_before_enter_s": pause_ms / 1000,
        "end_s": round(end - t0, 2),
        "frames": len(cast.frames),
        **on_video(marks, t0),
        "cited_box_drawn": drawn,
        **texts,
    }


def record(
    out_dir: Path,
    question: str,
    port: int = 8765,
    arm: str | None = None,
    latency_questions: list[str] | None = None,
    latency_n: int = 0,
    latency_label: str = "",
    max_bytes: int = MAX_GIF_BYTES,
    ffmpeg: str = "ffmpeg",
    ready_timeout_s: float = 900,
    unprepared: bool = False,
) -> dict[str, Any]:
    """Serve, time the preview (if ``latency_n``), record, ask once more (if ``unprepared``),
    convert; writes ``demo.mov``, ``demo_answered.png``, ``demo.gif``, ``demo_record.json`` and
    ``preview_latency.{json,md}`` to ``out_dir``. An answer costs money, so whatever fails after
    it leaves the record and the frames, or the video made of them, in ``out_dir``."""
    from docrag.demo_shot import served
    from docrag.offload.common import write_json
    from docrag.preview_latency import get_json, markdown, measure

    check_ffmpeg(ffmpeg)
    out_dir.mkdir(parents=True, exist_ok=True)
    info: dict[str, Any] = {"question": question}
    # The server retrieves once and loads its API client before it reports ready (nothing is
    # generated), so neither the timed previews nor the recorded answer wait for them (D78, D84).
    with served(port, arm, ready_timeout_s, warm_up=True) as (url, health):
        run_hash = health.get("run_hash")
        info["run_hash"] = run_hash
        info["warm_up_s"] = health.get("warm_up_s")
        info["client_warm_up"] = health.get("client_warm_up")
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
        frames_dir = Path(tempfile.mkdtemp(prefix="frames-", dir=out_dir))
        video = record_video(url, question, frames_dir)
        info["video"] = video
        write_json(out_dir / "demo_record.json", info)
        if unprepared:
            try:
                info["unprepared"] = ask_unprepared(url, question, video.get("context"))
            except Exception as e:  # the recording is what matters: keep it, say what failed
                log.warning("the unprepared comparison failed: %s", e)
                info["unprepared"] = {"error": str(e)}
    start = max(0.0, video["start_s"] - LEAD_S)
    duration = video["end_s"] - start
    write_json(out_dir / "demo_record.json", info)
    video_file = out_dir / "demo.mov"
    make_video(ffmpeg, frames_dir, video_file, out_dir / "demo_answered.png")
    shutil.rmtree(frames_dir)  # the video holds every one of them
    gif = to_gif(ffmpeg, video_file, out_dir / "demo.gif", start, duration, max_bytes)
    info["gif"] = {**gif, "path": str(out_dir / "demo.gif"), "duration_s": round(duration, 2)}
    write_json(out_dir / "demo_record.json", info)
    return info

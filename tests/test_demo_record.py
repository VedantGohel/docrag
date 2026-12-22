"""The README animation's recorder (``docrag demo-record``, D77) without a browser, a server
or ffmpeg: the times it reads from the page (D79), the GIF's size steps, and the recording
session's definition."""

from __future__ import annotations

import base64
import itertools
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

import docrag.demo_record as dr
import docrag.demo_shot as ds
import docrag.preview_latency as pl
from docrag.remote import runner
from docrag.remote.sessions import load_remote_config


def _mark(step: str, at_s: float, detail: Any = None) -> dict[str, Any]:
    return {"name": f"docrag:{step}", "epoch_ms": (1000.0 + at_s) * 1000, "detail": detail}


def test_the_pages_marks_become_times_in_the_video() -> None:
    app = {"latency_ms": 7750.0, "retrieve_ms": 3050.0, "generate_ms": 4690.0, "search": "fresh"}
    context = [["MSFT_2025:c1", 0.98], ["MSFT_2025:c2", 0.4]]
    p1 = {"q": "a b c", "best": "X_2024 p1", "latency_ms": 360.0, "cached": False}
    p2 = {"q": "a b c d", "best": "X_2024 p2", "latency_ms": 380.0, "cached": False}
    marks = [
        _mark("preview", 2.0, p1),
        _mark("preview", 2.5, p2),
        _mark("enter", 9.0),
        _mark("request-received", 9.02),
        _mark("retrieval-done", 12.07, {"search": "fresh", "context": context}),
        _mark("first-text", 16.76),
        _mark("answer-shown", 16.78, app),
        _mark("box-drawn", 17.8),
    ]
    got = dr.on_video(marks, t0_epoch_s=1000.0)
    assert got["previews"] == [{**p1, "at_s": 2.0}, {**p2, "at_s": 2.5}]
    assert got["timeline_s"] == {
        "enter": 9.0,
        "request_received": 9.02,
        "retrieval_done": 12.07,
        "first_text": 16.76,
        "answer_shown": 16.78,
        "box_drawn": 17.8,
    }
    assert got["enter_to_answer_s"] == 7.78 and got["app_reported"] == app
    assert got["enter_to_first_text_s"] == 7.76 and got["context"] == context
    # an answer without a grounded citation draws no box
    assert dr.on_video(marks[:-1], 1000.0)["timeline_s"]["box_drawn"] is None
    empty = dr.on_video([], 1000.0)
    assert empty["enter_to_answer_s"] is empty["enter_to_first_text_s"] is empty["context"] is None


def test_the_recorder_reads_the_marks_the_page_makes() -> None:
    script = Path(__file__).resolve().parents[1] / "frontend" / "assets" / "app.js"
    js = script.read_text(encoding="utf-8")
    steps = js.split("const STEPS = [", 1)[1].split("]", 1)[0]
    assert [f"docrag:{x.strip().strip(chr(39))}" for x in steps.split(",")] == list(
        dr.TIMELINE.values()
    )
    for step in dr.TIMELINE.values():
        assert f"mark('{step.removeprefix('docrag:')}'" in js, step
    assert f"performance.mark('{dr.PREVIEW_MARK}'" in js
    assert "body.dataset.server = what" in js and "body.dataset.server" in dr.PAGE_READY_JS


def _fake_ffmpeg(sizes: list[int], calls: list[list[str]]) -> Any:
    it = iter(sizes)

    def run(cmd: list[str], check: bool) -> None:
        assert check
        calls.append(cmd)
        Path(cmd[-1]).write_bytes(b"G" * next(it))

    return run


def test_the_gif_gets_smaller_until_it_fits(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    dst = tmp_path / "demo.gif"
    run = _fake_ffmpeg([950, 820, 710], calls)
    info = dr.to_gif("ffmpeg", tmp_path / "v.mov", dst, 1.6, 17.8, max_bytes=800, run=run)
    assert (info["fps"], info["width"], info["bytes"]) == (*dr.GIF_STEPS[2], 710)
    assert [t["bytes"] for t in info["tried"]] == [950, 820, 710]
    first = calls[0]
    assert first[first.index("-ss") + 1] == "1.60" and first[first.index("-t") + 1] == "17.80"
    assert [c[c.index("-vf") + 1].split(",")[:2] for c in calls] == [
        [f"fps={fps}", f"scale={w}:-1:flags=lanczos"] for fps, w in dr.GIF_STEPS[:3]
    ]
    assert dst.stat().st_size == 710
    # the page's full layout first (D82); never faster or wider than the step before
    assert dr.VIEWPORT[0] == dr.GIF_STEPS[0][1] == 1440
    assert all(a[0] >= b[0] and a[1] >= b[1] for a, b in itertools.pairwise(dr.GIF_STEPS))


def test_the_video_shows_each_frame_for_as_long_as_the_page_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Cdp:
        """A DevTools session that sends what the test tells it to."""

        def __init__(self) -> None:
            self.sent: list[tuple[str, Any]] = []

        def on(self, event: str, handler: Any) -> None:
            assert event == "Page.screencastFrame"
            self.handler = handler

        def send(self, method: str, params: Any = None) -> None:
            self.sent.append((method, params))

        def frame(self, at: float, picture: bytes, n: int) -> None:
            data = base64.b64encode(picture).decode()
            self.handler({"data": data, "metadata": {"timestamp": at}, "sessionId": n})

    cdp = Cdp()
    cast = dr.Screencast(cdp, tmp_path)
    assert cdp.sent == [("Page.startScreencast", {"format": "png"})]  # exact, not JPEG
    # the third and fourth arrive in the wrong order: the browser encodes several at once
    for i, at in enumerate([100.0, 100.5, 103.0, 100.516, 107.0]):
        cdp.frame(at, f"picture {i}".encode(), i)
        # without this the browser sends no more frames
        assert cdp.sent[-1] == ("Page.screencastFrameAck", {"sessionId": i})
    assert cast.stop(end=106.0) == 100.0
    assert cdp.sent[-1] == ("Page.stopScreencast", None)

    cdp.frame(108.0, b"too late", 9)
    assert len(cast.frames) == 5 and cdp.sent[-1] == ("Page.stopScreencast", None)

    # each tick of a steady clock shows what was on screen then, up to the end and not past it
    shown = dr.on_screen(cast.frames, end=106.0, fps=10)
    assert [(name, len(list(ticks))) for name, ticks in itertools.groupby(shown)] == [
        ("000000.png", 5),
        ("000001.png", 1),
        ("000003.png", 24),
        ("000002.png", 30),
    ]

    # the folder alone is enough to make the video, with or without hard links
    def no_links(src: Path, dst: Path) -> None:
        raise OSError("not on this file system")

    video, still = tmp_path / "demo.mov", tmp_path / "still.png"
    for link in (dr.os.link, no_links):
        monkeypatch.setattr(dr.os, "link", link)
        pictures: list[bytes] = []

        def run(cmd: list[str], check: bool, pictures: list[bytes] = pictures) -> None:
            assert check is True and cmd[-1] == str(video)
            clock = Path(cmd[cmd.index("-i") + 1])
            pictures += [f.read_bytes() for f in sorted(clock.parent.iterdir())]

        dr.make_video("ffmpeg", tmp_path, video, still, run=run)
        assert len(pictures) == 6 * dr.VIDEO_FPS
        assert [p for p, _ in itertools.groupby(pictures)] == [
            b"picture 0", b"picture 1", b"picture 3", b"picture 2"
        ]  # fmt: skip
        assert still.read_bytes() == b"picture 2"  # what the video ends on
    assert not [f for f in tmp_path.iterdir() if f.is_dir()]

    empty = dr.Screencast(Cdp(), tmp_path)
    with pytest.raises(RuntimeError, match="no frames"):
        empty.stop(end=1.0)
    # all but the slowest GIF take every nth tick, so their motion is even
    assert all(dr.VIDEO_FPS % fps == 0 for fps, _ in dr.GIF_STEPS if fps != 8)
    cmd = dr.video_command("ffmpeg", tmp_path / "%06d.png", tmp_path / "demo.mov")
    assert cmd[cmd.index("-framerate") + 1] == "60"
    # lossless, and part of ffmpeg itself: Kaggle's build need not have x264
    assert (cmd[cmd.index("-c:v") + 1], cmd[cmd.index("-pix_fmt") + 1]) == ("qtrle", "rgb24")


def test_no_gif_that_fits_is_an_error_and_none_is_left(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    dst = tmp_path / "demo.gif"
    run = _fake_ffmpeg([1000] * len(dr.GIF_STEPS), calls)
    with pytest.raises(RuntimeError, match="no GIF under 800 bytes"):
        dr.to_gif("ffmpeg", tmp_path / "v.mov", dst, 0.0, 10.0, max_bytes=800, run=run)
    assert len(calls) == len(dr.GIF_STEPS) and not dst.exists()
    assert dr.MAX_GIF_BYTES == 8_000_000


def test_ffmpeg_is_found_or_installed_on_linux_only(monkeypatch: pytest.MonkeyPatch) -> None:
    state = {"installed": False}
    monkeypatch.setattr(
        dr.shutil, "which", lambda name: "/usr/bin/ffmpeg" if state["installed"] else None
    )
    calls: list[list[str]] = []

    def run(cmd: list[str], check: bool) -> None:
        calls.append(cmd)
        if "install" in cmd:
            state["installed"] = True

    with pytest.raises(RuntimeError, match="ffmpeg is not installed"):
        dr.find_ffmpeg(install=False, run=run, platform="linux")
    with pytest.raises(RuntimeError, match="ffmpeg is not installed"):
        dr.find_ffmpeg(install=True, run=run, platform="win32")
    assert calls == []
    assert dr.find_ffmpeg(install=True, run=run, platform="linux") == "/usr/bin/ffmpeg"
    assert calls == [["apt-get", "update", "-qq"], ["apt-get", "install", "-y", "-qq", "ffmpeg"]]


@pytest.fixture
def no_ffmpeg(monkeypatch: pytest.MonkeyPatch) -> None:
    """``record`` without ffmpeg's part."""
    monkeypatch.setattr(dr, "check_ffmpeg", lambda ffmpeg: None)
    monkeypatch.setattr(dr, "make_video", lambda *a: None)


@pytest.mark.usefixtures("no_ffmpeg")
def test_record_times_the_preview_then_cuts_the_video_to_the_typing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def served(
        port: int, arm: str | None, ready_timeout_s: float, warm_up: bool = False
    ) -> Iterator[Any]:
        # D78: the server warms up before it is ready, so nothing recorded waits for a load
        assert warm_up is True
        yield (
            "http://127.0.0.1:1",
            {
                "ready": True,
                "run_hash": "abc123",
                "warm_up_s": 41.5,
                "client_warm_up": {"load_s": 4.0, "request_s": 0.1, "error": None},
            },
        )

    def measure(url: str, questions: list[str], n: int, warm_get: Any = None) -> dict[str, Any]:
        assert (questions, n) == (["a b c d"], 7)
        # the untimed previews may load a model: they wait as long as the server's start
        assert warm_get.keywords == {"timeout": 900}
        return {
            "requests": 7,
            "distinct_queries": 2,
            "questions": 1,
            "client_p50_ms": 40.0,
            "client_p95_ms": 61.0,
            "client_max_ms": 70.0,
            "server_previews": 10,
            "server_p50_ms": 35.0,
            "server_p95_ms": 55.0,
        }

    video = {"start_s": 2.0, "asked_s": 9.0, "answered_s": 14.0, "end_s": 19.4, "meta": "m"}
    cut: dict[str, float] = {}

    def to_gif(ffmpeg: str, src: Path, dst: Path, start: float, dur: float, mb: int) -> Any:
        cut.update(start=start, dur=dur)
        return {"fps": 12, "width": 960, "bytes": 5, "tried": []}

    monkeypatch.setattr(ds, "served", served)
    monkeypatch.setattr(pl, "measure", measure)
    monkeypatch.setattr(dr, "record_video", lambda url, q, frames: {**video, "typed": q})
    monkeypatch.setattr(dr, "to_gif", to_gif)
    info = dr.record(
        tmp_path, "a b c d", latency_questions=["a b c d"], latency_n=7, latency_label="L"
    )
    assert not list(tmp_path.glob("frames-*"))  # the video holds them
    assert cut == pytest.approx({"start": 2.0 - dr.LEAD_S, "dur": 19.4 - 2.0 + dr.LEAD_S})
    saved = json.loads((tmp_path / "demo_record.json").read_text(encoding="utf-8"))
    assert saved == info
    assert saved["question"] == "a b c d" and saved["video"]["typed"] == "a b c d"
    assert saved["run_hash"] == "abc123"
    assert saved["warm_up_s"] == 41.5 and saved["client_warm_up"]["load_s"] == 4.0
    assert saved["preview_latency"] == {
        "requests": 7,
        "client_p50_ms": 40.0,
        "client_p95_ms": 61.0,
        "server_p50_ms": 35.0,
        "server_p95_ms": 55.0,
    }
    lat = json.loads((tmp_path / "preview_latency.json").read_text(encoding="utf-8"))
    assert lat["label"] == "L" and lat["run_hash"] == "abc123"
    assert "Search preview latency (GET /retrieve; L)" in (
        tmp_path / "preview_latency.md"
    ).read_text(encoding="utf-8")


CONTEXT = [["MSFT_2025:c1", 0.98], ["MSFT_2025:c2", 0.4]]
PARTS = {
    "latency_ms": 7700.0,
    "retrieve_ms": 3000.0,
    "search": "fresh",
    "search_ms": 3000.0,
    "generate_ms": 4700.0,
    "model": {"output_tokens": 84, "first_token_ms": 600.0},
}


@contextmanager
def _answering(events: list[tuple[str, dict[str, Any]]], asked: list[Any]) -> Iterator[str]:
    """A server whose /query streams these events."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            asked.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["content-length"]))))
            )
            self.send_response(200)
            self.end_headers()
            for name, data in events:
                self.wfile.write(f"event: {name}\ndata: {json.dumps(data)}\n\n".encode())

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_comparison_asks_the_same_words_as_a_text_the_server_has_not_seen() -> None:
    context = [{"chunk_id": c, "score": s, "rank": i} for i, (c, s) in enumerate(CONTEXT)]
    reply = {**PARTS, "answer": "$50,567 million", "citations": ["x"], "cost_usd": 0.0004}
    events = [
        ("status", {"stage": "retrieving"}),
        ("retrieved", {"context": context}),
        ("answer_delta", {"text": "", "reset": True}),
        ("answer_delta", {"text": "$50,567 million"}),
        ("answer", reply),
        ("done", {}),
    ]
    asked: list[Any] = []
    with _answering(events, asked) as url:
        got = dr.ask_unprepared(url, "What is the total?", CONTEXT)
        other = dr.ask_unprepared(url, "What is the total?", [*CONTEXT[:1], ["MSFT_2025:c2", 0.41]])
        third = dr.ask_unprepared(url, "What is the total?", CONTEXT[::-1])
    assert asked[0] == ("/query", {"question": "What  is the total?", "stream": True})
    assert got["same_context"] is True and got["largest_score_difference"] == 0
    assert other["same_context"] is third["same_context"] is False
    assert other["largest_score_difference"] == pytest.approx(0.01)
    assert third["largest_score_difference"] is None  # not the same items: nothing to compare
    assert got["app_reported"] == PARTS
    assert 0 <= got["request_to_first_text_s"] <= got["request_to_answer_s"] < 5
    assert (got["answer"], got["citations"], got["cost_usd"]) == ("$50,567 million", ["x"], 0.0004)

    failed = [("error", {"status": 502, "error": "the model call failed"}), ("done", {})]
    with (
        _answering(failed, asked) as url,
        pytest.raises(RuntimeError, match="the model call failed"),
    ):
        dr.ask_unprepared(url, "What is the total?", CONTEXT)


@pytest.mark.usefixtures("no_ffmpeg")
def test_a_failed_comparison_keeps_the_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def served(
        port: int, arm: str | None, ready_timeout_s: float, warm_up: bool = False
    ) -> Iterator[Any]:
        yield "http://127.0.0.1:1", {"ready": True, "run_hash": "abc123", "warm_up_s": 1.0}

    calls: list[Any] = []

    def ask(url: str, question: str, context: Any) -> dict[str, Any]:
        calls.append((question, context))
        if len(calls) == 1:
            raise RuntimeError("no answer: the spend ceiling is reached")
        return {"same_context": True}

    video = {"start_s": 1.0, "end_s": 9.0, "context": CONTEXT}
    gif = {"fps": 12, "width": 960, "bytes": 5, "tried": []}
    monkeypatch.setattr(ds, "served", served)
    monkeypatch.setattr(dr, "record_video", lambda url, q, frames: video)
    monkeypatch.setattr(dr, "to_gif", lambda *a: gif)
    monkeypatch.setattr(dr, "ask_unprepared", ask)
    info = dr.record(tmp_path, "a b c", unprepared=True)
    assert info["unprepared"] == {"error": "no answer: the spend ceiling is reached"}
    assert info["gif"]["bytes"] == 5 and info["video"] == video
    assert dr.record(tmp_path, "a b c", unprepared=True)["unprepared"] == {"same_context": True}
    assert "unprepared" not in dr.record(tmp_path, "a b c")  # only when asked for: it is paid
    assert calls == [("a b c", CONTEXT)] * 2


@pytest.mark.usefixtures("no_ffmpeg")
@pytest.mark.parametrize("step", ["make_video", "to_gif"])
def test_a_failed_conversion_leaves_what_was_paid_for(
    step: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def served(
        port: int, arm: str | None, ready_timeout_s: float, warm_up: bool = False
    ) -> Iterator[Any]:
        yield "http://127.0.0.1:1", {"ready": True, "run_hash": "abc123", "warm_up_s": 1.0}

    def fails(*args: Any) -> Any:
        raise RuntimeError("ffmpeg failed")

    video = {"start_s": 1.0, "end_s": 9.0, "cited_box_drawn": True}

    def record_video(url: str, question: str, frames_dir: Path) -> dict[str, Any]:
        (frames_dir / "000000.png").write_bytes(b"a frame")
        return video

    monkeypatch.setattr(ds, "served", served)
    monkeypatch.setattr(dr, "record_video", record_video)
    monkeypatch.setattr(dr, "ask_unprepared", lambda *a: {"same_context": True})
    monkeypatch.setattr(dr, step, fails)
    with pytest.raises(RuntimeError, match="ffmpeg failed"):
        dr.record(tmp_path, "a b c", unprepared=True)
    saved = json.loads((tmp_path / "demo_record.json").read_text(encoding="utf-8"))
    assert saved["video"] == video and "gif" not in saved
    assert saved["unprepared"] == {"same_context": True}
    # the frames stay until the video is made of them
    frames = [f.read_bytes() for f in tmp_path.glob("frames-*/*.png")]
    assert frames == ([b"a frame"] if step == "make_video" else [])


def test_an_ffmpeg_that_cannot_convert_stops_before_anything_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def served(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the demo was served: an answer could be paid for")

    cmds: list[list[str]] = []

    def run(cmd: list[str], check: bool) -> None:
        cmds.append(cmd)
        Path(cmd[-1]).write_bytes(b"x")

    monkeypatch.setattr(ds, "served", served)
    with pytest.raises(FileNotFoundError):
        dr.record(tmp_path, "a b c", ffmpeg=str(tmp_path / "no-ffmpeg"))
    # the check runs both conversions as the recording does
    dr.check_ffmpeg("ffmpeg", run=run)
    assert "qtrle" in cmds[0] and "paletteuse" in cmds[1][cmds[1].index("-vf") + 1]
    assert len(cmds) == 2


def test_the_recording_session_is_minimal_and_types_c0216() -> None:
    """Session R (D77): base's text index, the thumbnails, then one recording of the serving
    default answering goldset c0216, and one more answer to compare the times (D80); one key,
    its own output."""
    cfg = load_remote_config()
    r = cfg.session("R")
    assert [s[0] for s in r.steps] == ["index", "thumbs", "demo-record"]
    rec = r.steps[2]
    # the screenshot's question (Session D, D69), word for word
    assert rec[rec.index("--question") + 1] == cfg.session("D").steps[1][3]
    assert rec[rec.index("--latency-goldset") + 1] == "data/eval/goldset.jsonl"
    assert int(rec[rec.index("--latency-n") + 1]) > 0 and "--install" in rec
    assert "--unprepared" in rec and dr.RECORDING_ANSWERS == 2  # what `docrag gate --record` costs
    assert {"index", "thumbs"} <= runner.KEYLESS_COMMANDS  # those two steps get no key
    assert r.required_secrets == ["MISTRAL_API_KEY"] and r.gpu and r.scratch
    assert r.sources == ["A", "A2", "A3"] and not r.page_sources
    assert runner.carried_sources(cfg, r) == {"A": "A2", "A2": "A3"}  # copied in once
    assert r.datasets == ["raw", "state", "eval"]
    assert {
        "results/demo/demo.gif",
        "results/demo/demo_answered.png",
        "results/demo/demo_record.json",
        "results/demo/preview_latency.json",
        "results/demo/preview_latency.md",
    } <= set(r.summary_files)
    assert "results/demo/demo.png" not in r.summary_files  # Session D's screenshot stays
    assert r.time_budget_hours is not None and r.time_budget_hours <= 2.0

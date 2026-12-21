"""The README animation's recorder (``docrag demo-record``, D77) without a browser, a server
or ffmpeg: the phrases it types, the requests it waits for, the GIF's size steps, and the
recording session's definition."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

import docrag.demo_record as dr
import docrag.demo_shot as ds
import docrag.preview_latency as pl
from docrag.remote import runner
from docrag.remote.sessions import load_remote_config


def test_phrases_split_the_question_and_keep_its_spaces() -> None:
    q = "In Microsoft's fiscal 2025 Form 10-K: What is the total unearned revenue"
    ph = dr.phrases(q, words=5)
    assert ph == [
        "In Microsoft's fiscal 2025 Form",
        " 10-K: What is the total",
        " unearned revenue",
    ]
    assert "".join(ph) == q
    with pytest.raises(ValueError, match="3 words"):
        dr.phrases(q, words=2)


def test_given_phrases_are_typed_in_order() -> None:
    assert dr.typed_phrases(None, ["a b c", "d e", " f "], "x") == ["a b c", " d e", " f"]
    assert dr.typed_phrases(None, None, "one two three four five six") == [
        "one two three four five",
        " six",
    ]
    with pytest.raises(ValueError, match="not both"):
        dr.typed_phrases("a b c", ["a b c"], "x")
    with pytest.raises(ValueError, match="3 words"):
        dr.typed_phrases(None, ["a b", "c d e"], "x")


def test_only_retrieve_requests_are_previews() -> None:
    url = "http://127.0.0.1:8765/retrieve?q=In%20Microsoft%27s%20fiscal&n=5"
    assert dr.preview_query(url) == "In Microsoft's fiscal"
    assert dr.preview_query("http://127.0.0.1:8765/query") is None
    assert dr.preview_query("http://127.0.0.1:8765/docs/X/thumb/1.webp") is None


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
    info = dr.to_gif("ffmpeg", tmp_path / "v.webm", dst, 1.6, 17.8, max_bytes=800, run=run)
    assert (info["fps"], info["width"], info["bytes"]) == (*dr.GIF_STEPS[2], 710)
    assert [t["bytes"] for t in info["tried"]] == [950, 820, 710]
    first = calls[0]
    assert first[first.index("-ss") + 1] == "1.60" and first[first.index("-t") + 1] == "17.80"
    assert [c[c.index("-vf") + 1].split(",")[:2] for c in calls] == [
        [f"fps={fps}", f"scale={w}:-1:flags=lanczos"] for fps, w in dr.GIF_STEPS[:3]
    ]
    assert dst.stat().st_size == 710


def test_no_gif_that_fits_is_an_error_and_none_is_left(tmp_path: Path) -> None:
    calls: list[list[str]] = []
    dst = tmp_path / "demo.gif"
    run = _fake_ffmpeg([1000] * len(dr.GIF_STEPS), calls)
    with pytest.raises(RuntimeError, match="no GIF under 800 bytes"):
        dr.to_gif("ffmpeg", tmp_path / "v.webm", dst, 0.0, 10.0, max_bytes=800, run=run)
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


def test_record_times_the_preview_then_cuts_the_video_to_the_typing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def served(
        port: int, arm: str | None, ready_timeout_s: float, warm_up: bool = False
    ) -> Iterator[Any]:
        # D78: the server warms up before it is ready, so nothing recorded waits for a load
        assert warm_up is True
        yield "http://127.0.0.1:1", {"ready": True, "run_hash": "abc123", "warm_up_s": 41.5}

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
    monkeypatch.setattr(dr, "record_video", lambda url, typed, webm: {**video, "typed": typed})
    monkeypatch.setattr(dr, "to_gif", to_gif)
    info = dr.record(
        tmp_path, ["a b c", " d"], latency_questions=["a b c d"], latency_n=7, latency_label="L"
    )
    assert cut == pytest.approx({"start": 2.0 - dr.LEAD_S, "dur": 19.4 - 2.0 + dr.LEAD_S})
    saved = json.loads((tmp_path / "demo_record.json").read_text(encoding="utf-8"))
    assert saved == info
    assert saved["question"] == "a b c d" and saved["phrases"] == ["a b c", "d"]
    assert saved["run_hash"] == "abc123" and saved["video"]["typed"] == ["a b c", " d"]
    assert saved["warm_up_s"] == 41.5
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


def test_a_gif_that_does_not_fit_leaves_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def served(
        port: int, arm: str | None, ready_timeout_s: float, warm_up: bool = False
    ) -> Iterator[Any]:
        yield "http://127.0.0.1:1", {"ready": True, "run_hash": "abc123", "warm_up_s": 1.0}

    def to_gif(*args: Any) -> Any:
        raise RuntimeError("no GIF under 8000000 bytes")

    video = {"start_s": 1.0, "end_s": 9.0, "cited_box_drawn": True}
    monkeypatch.setattr(ds, "served", served)
    monkeypatch.setattr(dr, "record_video", lambda url, typed, webm: video)
    monkeypatch.setattr(dr, "to_gif", to_gif)
    with pytest.raises(RuntimeError, match="no GIF"):
        dr.record(tmp_path, ["a b c"])
    saved = json.loads((tmp_path / "demo_record.json").read_text(encoding="utf-8"))
    assert saved["video"] == video and "gif" not in saved


def test_the_recording_session_is_minimal_and_types_c0216() -> None:
    """Session R (D77): base's text index, the thumbnails, then one recording of the serving
    default answering goldset c0216, typed in three phrases; one key, its own output."""
    cfg = load_remote_config()
    r = cfg.session("R")
    assert [s[0] for s in r.steps] == ["index", "thumbs", "demo-record"]
    rec = r.steps[2]
    given = [rec[i + 1] for i, a in enumerate(rec) if a == "--phrase"]
    assert len(given) == 3
    # the screenshot's question (Session D, D69), word for word
    assert "".join(dr.typed_phrases(None, given, "")) == cfg.session("D").steps[1][3]
    assert rec[rec.index("--latency-goldset") + 1] == "data/eval/goldset.jsonl"
    assert int(rec[rec.index("--latency-n") + 1]) > 0 and "--install" in rec
    assert {"index", "thumbs"} <= runner.KEYLESS_COMMANDS  # those two steps get no key
    assert r.required_secrets == ["MISTRAL_API_KEY"] and r.gpu and r.scratch
    assert r.sources == ["A", "A2", "A3"] and not r.page_sources
    assert runner.carried_sources(cfg, r) == {"A": "A2", "A2": "A3"}  # copied in once
    assert r.datasets == ["raw", "state", "eval"]
    assert {
        "results/demo/demo.gif",
        "results/demo/demo_record.json",
        "results/demo/preview_latency.json",
        "results/demo/preview_latency.md",
    } <= set(r.summary_files)
    assert "results/demo/demo.png" not in r.summary_files  # Session D's screenshot stays
    assert r.time_budget_hours is not None and r.time_budget_hours <= 2.0

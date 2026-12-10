"""The demo screenshot's readiness wait, against a tiny local /health server (no models, no
browser)."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from docrag.demo_shot import wait_ready


def _serve(answers: list[dict[str, Any]]) -> Iterator[str]:
    calls = {"n": 0}

    class Health(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = answers[min(calls["n"], len(answers) - 1)]
            calls["n"] += 1
            data = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Health)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()


def test_waits_until_the_pipeline_is_ready() -> None:
    answers = [{"ready": False}, {"ready": True, "run_hash": "abc"}]
    for url in _serve(answers):
        assert wait_ready(url, timeout_s=10, poll_s=0.05)["run_hash"] == "abc"


def test_a_pipeline_that_failed_to_load_stops_the_wait() -> None:
    for url in _serve([{"ready": False, "error": "FileNotFoundError: no index"}]):
        with pytest.raises(RuntimeError, match="no index"):
            wait_ready(url, timeout_s=10, poll_s=0.05)


def test_no_server_times_out() -> None:
    with pytest.raises(TimeoutError):
        wait_ready("http://127.0.0.1:9", timeout_s=0.3, poll_s=0.1)

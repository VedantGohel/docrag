"""Latency of the search preview (``GET /retrieve``, PROGRESS.md D76) against a running server.

It replays what the demo page sends while someone types: every prefix of each question with at
least three words, then the whole question, one request at a time. It reports p50 / p95 / max as
timed by this client (HTTP on the same machine) and by the server itself (``/metrics``). CI
runs it against the offline sample with the stub models (``docrag preview-latency``); the
recording session runs it against the real corpus and models before it records the demo.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

from docrag.eval.metrics import percentile

SAMPLE_QUESTIONS = [
    "How many manufacturing plants does Bolt operate?",
    "What was Acme's total net sales in fiscal 2024?",
    "What share of Core Health's revenue is generated outside the United States?",
    "How much free cash flow did Core Health generate in fiscal 2024?",
    "Who is Bolt's auditor?",
]
MIN_WORDS = 3  # the page previews only from three words on


def typing_queries(questions: list[str]) -> list[str]:
    """What the page would ask while each question is typed: its prefixes of three or more
    words, then the question itself. A question under three words is never previewed."""
    out: list[str] = []
    for q in questions:
        words = q.split()
        if len(words) >= MIN_WORDS:
            out += [" ".join(words[:k]) for k in range(MIN_WORDS, len(words))] + [q]
    return out


def get_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read().decode("utf-8"))
    return data


def measure(
    url: str,
    questions: list[str],
    n: int = 200,
    warmup: int = 3,
    get: Callable[[str], dict[str, Any]] = get_json,
    clock: Callable[[], float] = time.perf_counter,
    warm_get: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Time ``n`` previews (the typed queries, repeated as needed) after ``warmup`` untimed
    ones. Raises if an answer is not a search-only preview or the server counted fewer.

    The untimed ones go through ``warm_get`` (default ``get``): give it a long timeout, since
    on a server started without its warm-up the first preview loads the embedder (D78)."""
    queries = list(dict.fromkeys(typing_queries(questions)))  # questions can start alike
    if not queries or n < 1:
        raise ValueError("nothing to time: no question with three or more words, or n < 1")

    def one(q: str, fetch: Callable[[str], dict[str, Any]] = get) -> float:
        t0 = clock()
        d = fetch(f"{url}/retrieve?" + urllib.parse.urlencode({"q": q}))
        dt = (clock() - t0) * 1000
        if not d.get("search_only") or "pages" not in d:
            raise RuntimeError(f"unexpected /retrieve answer for {q!r}: {d}")
        return dt

    for q in queries[:warmup]:
        one(q, warm_get or get)
    before = get(f"{url}/metrics")
    # The server remembers the last 32 searches (D80). Going on from the untimed ones, through more
    # distinct queries than that, no timed preview is a remembered one.
    client = [one(queries[(warmup + i) % len(queries)]) for i in range(n)]
    after = get(f"{url}/metrics")
    counted = int(after["previews"]) - int(before["previews"])
    if counted < n:
        raise RuntimeError(f"the server counted {counted} previews, not {n}")
    return {
        "requests": n,
        "distinct_queries": len(queries),
        "questions": len(questions),
        "client_p50_ms": round(percentile(client, 0.5), 1),
        "client_p95_ms": round(percentile(client, 0.95), 1),
        "client_max_ms": round(max(client), 1),
        "server_previews": int(after["previews"]),
        "server_p50_ms": after.get("preview_p50_ms"),
        "server_p95_ms": after.get("preview_p95_ms"),
    }


def markdown(res: dict[str, Any], label: str, run_hash: str | None) -> str:
    return "\n".join(
        [
            f"### Search preview latency (GET /retrieve; {label})",
            "",
            f"Run `{run_hash}`; {res['distinct_queries']} distinct queries from "
            f"{res['questions']} questions, as typed (prefixes of {MIN_WORDS}+ words).",
            "",
            "| timed by | requests | p50 ms | p95 ms | max ms |",
            "|---|---|---|---|---|",
            f"| client (HTTP, one at a time) | {res['requests']} | {res['client_p50_ms']:.1f} "
            f"| {res['client_p95_ms']:.1f} | {res['client_max_ms']:.1f} |",
            f"| server (`/metrics`, last 1,000) | {res['server_previews']} "
            f"| {res['server_p50_ms']} | {res['server_p95_ms']} | - |",
            "",
        ]
    )

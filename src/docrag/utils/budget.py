"""The time budget of a Kaggle session (``DOCRAG_DEADLINE_TS``, set by the runner).

Long steps call ``check_deadline`` between blocks of work; once the budget is used up they stop
with ``TimeBudgetStop`` (exit code 4), keeping everything cached so far, instead of being cut
off by Kaggle's 12-hour limit (which would lose the session's output).
"""

from __future__ import annotations

import os
import time

EXIT_CODE_TIME_BUDGET = 4


class TimeBudgetStop(RuntimeError):
    """The session's time budget is used up; the work done so far is kept."""


def deadline() -> float | None:
    raw = os.environ.get("DOCRAG_DEADLINE_TS")
    return float(raw) if raw else None


def check_deadline(what: str) -> None:
    end = deadline()
    if end is not None and time.time() >= end:
        raise TimeBudgetStop(
            f"time budget used up during {what}; the work done so far is kept (cached), run "
            "the same session again to continue"
        )

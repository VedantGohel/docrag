"""Structured logging with request-id propagation.

``configure_logging`` picks a rich console handler for humans or JSON lines for services.
The request id lives in a :mod:`contextvars` variable so every log line emitted while handling
an API request (or evaluating a question) carries it without threading it through arguments.

Every CLI command additionally writes a plain-text UTF-8 log file
(``results/logs/<command>_<YYYYmmdd-HHMMSS>.log``): log records go through a plain formatter
and everything printed on the shared console (:func:`get_console`) is mirrored without colour
or markup. The console output itself is unchanged.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

from rich.console import Console

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "docrag_request_id", default=None
)

_CONFIGURED = False
_log_stream: IO[str] | None = None
_log_path: Path | None = None
_file_console: Console | None = None

LOG_FILE_FORMAT = "%(asctime)s %(levelname)-7s [%(request_id)s] %(name)s: %(message)s"
LOG_FILE_WIDTH = 160


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get() or "-"
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        for k, v in record.__dict__.items():
            if k.startswith("ctx_"):
                payload[k[4:]] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class TeeConsole(Console):
    """Rich console that mirrors everything it prints into the command log file (plain text)."""

    def print(self, *objects: Any, **kwargs: Any) -> None:
        super().print(*objects, **kwargs)
        if _file_console is not None:
            _file_console.print(*objects, **kwargs)


_console = TeeConsole()


def get_console() -> Console:
    """Process-wide console; use it instead of ``Console()`` so output reaches the log file."""
    return _console


def command_log_path(command: str, logs_dir: Path, now: datetime | None = None) -> Path:
    """``<logs_dir>/<command>_<YYYYmmdd-HHMMSS>.log`` (local time)."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return logs_dir / f"{command}_{stamp}.log"


def current_log_file() -> Path | None:
    return _log_path


def write_log_header(text: str) -> None:
    """Write a ``# ...`` comment line (the invoked command) into the command log, if one is open."""
    if _log_stream is not None:
        _log_stream.write(f"# {text}\n")
        _log_stream.flush()


def close_log_file() -> None:
    """Detach and close the command log file (also used between tests)."""
    global _log_stream, _log_path, _file_console
    root = logging.getLogger()
    for h in list(root.handlers):
        if getattr(h, "docrag_log_file", False):
            root.removeHandler(h)
    _file_console = None
    _log_path = None
    if _log_stream is not None:
        with contextlib.suppress(OSError):
            _log_stream.close()
    _log_stream = None


def _open_log_file(path: Path) -> logging.Handler:
    global _log_stream, _log_path, _file_console
    path.parent.mkdir(parents=True, exist_ok=True)
    _log_stream = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115 (closed in close_log_file)
    _log_path = path
    _file_console = Console(
        file=_log_stream,
        force_terminal=False,
        color_system=None,
        no_color=True,
        emoji=False,
        highlight=False,
        width=LOG_FILE_WIDTH,
    )
    handler = logging.StreamHandler(_log_stream)
    handler.setFormatter(logging.Formatter(LOG_FILE_FORMAT))
    handler.addFilter(RequestIdFilter())
    handler.docrag_log_file = True  # type: ignore[attr-defined]
    return handler


def configure_logging(
    level: str = "INFO",
    json_lines: bool = False,
    force: bool = False,
    log_file: Path | None = None,
) -> None:
    """Install the console handler and, when ``log_file`` is given, the plain-text file log."""
    global _CONFIGURED
    if _CONFIGURED and not force and log_file is None:
        return
    root = logging.getLogger()
    close_log_file()
    for h in list(root.handlers):
        root.removeHandler(h)
    handler: logging.Handler
    if json_lines:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
    else:
        try:
            from rich.logging import RichHandler

            handler = RichHandler(rich_tracebacks=False, show_path=False, markup=False)
            handler.setFormatter(logging.Formatter("[%(request_id)s] %(message)s"))
        except Exception:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s")
            )
    handler.addFilter(RequestIdFilter())
    root.addHandler(handler)
    if log_file is not None:
        root.addHandler(_open_log_file(log_file))
    root.setLevel(level.upper())
    for noisy in ("httpx", "httpx2", "httpcore", "urllib3", "PIL", "docling", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def new_request_id() -> str:
    rid = uuid.uuid4().hex[:12]
    request_id_var.set(rid)
    return rid

"""Every docrag command writes a plain-text UTF-8 log file next to its console output."""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path

from typer.testing import CliRunner

from docrag.cli import app
from docrag.config import get_settings
from docrag.utils.logging import (
    command_log_path,
    configure_logging,
    current_log_file,
    get_console,
    get_logger,
)

ANSI = re.compile(r"\x1b\[")


def test_command_log_path_format(tmp_path: Path) -> None:
    p = command_log_path("eval-candidates", tmp_path, now=datetime(2026, 11, 11, 9, 5, 7))
    assert p == tmp_path / "eval-candidates_20261111-090507.log"


def test_log_file_is_plain_utf8_and_mirrors_console(tmp_path: Path) -> None:
    path = tmp_path / "logs" / "x.log"
    configure_logging("INFO", force=True, log_file=path)
    get_logger("docrag.test").info("layout parse: %d pages, 5.5 s/page — naïve ✓", 61)
    get_console().print("[bold red]resets at[/bold red] 13:30 IST")
    assert current_log_file() == path
    configure_logging("INFO", force=True)  # closes the file
    assert current_log_file() is None
    raw = path.read_bytes()
    assert not raw.startswith(b"\xff\xfe") and b"\x00" not in raw  # not UTF-16
    text = raw.decode("utf-8")
    assert "layout parse: 61 pages, 5.5 s/page — naïve ✓" in text
    assert "INFO" in text and "docrag.test" in text
    assert "resets at 13:30 IST" in text
    assert "[bold red]" not in text and not ANSI.search(text) and "\r" not in text
    # nothing is written to the closed file afterwards
    logging.getLogger("docrag.test").info("after close")
    assert "after close" not in path.read_text(encoding="utf-8")


def test_cli_command_writes_log_file() -> None:
    result = CliRunner().invoke(app, ["config", "arms"])
    assert result.exit_code == 0, result.output
    logs = sorted((get_settings().results_dir / "logs").glob("config_*.log"))
    assert len(logs) == 1 and re.fullmatch(r"config_\d{8}-\d{6}\.log", logs[0].name)
    text = logs[0].read_text(encoding="utf-8")
    assert "chunking_fixed" in text and "Ablation arms" in text
    assert not ANSI.search(text)
    assert "chunking_fixed" in result.output  # console output unchanged

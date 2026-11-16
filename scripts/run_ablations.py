"""Run the full ablation sweep and regenerate the report.

Usage:
    uv run python scripts/run_ablations.py [--only arm ...] [--max-questions N] [--stub] [--dry-run]

Equivalent to ``docrag ablate`` followed by ``docrag report``; kept as a script so the sweep can be
launched with nohup / Task Scheduler; like every docrag command it writes a plain-text UTF-8
log to results/logs/ablate_<YYYYmmdd-HHMMSS>.log.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from docrag.config import DEFAULT_BASE_CONFIG, get_settings
from docrag.eval.report import build_report
from docrag.eval.runner import run_ablations
from docrag.utils.cost import SpendCeilingExceeded
from docrag.utils.logging import command_log_path, configure_logging, write_log_header
from docrag.utils.usage import EXIT_CODE_QUOTA_STOP, QuotaStop


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=DEFAULT_BASE_CONFIG)
    p.add_argument("--only", nargs="*", default=None, help="arm names to run (default: all)")
    p.add_argument("--limit", type=int, default=None, help="documents to include")
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument("--stub", action="store_true", help="offline stub models (no API calls)")
    p.add_argument("--dry-run", action="store_true", help="validate arms and project spend only")
    p.add_argument("--force", action="store_true", help="re-run arms already in the results DB")
    p.add_argument("--no-report", action="store_true")
    args = p.parse_args(argv)
    settings = get_settings()
    configure_logging(
        settings.docrag_log_level,
        settings.docrag_log_json,
        log_file=command_log_path("ablate", settings.results_dir / "logs"),
    )
    write_log_header("scripts/run_ablations.py " + " ".join(sys.argv[1:] if argv is None else argv))
    try:
        run_ablations(
            args.base,
            only=args.only,
            limit=args.limit,
            max_questions=args.max_questions,
            stub=args.stub,
            dry_run=args.dry_run,
            force=args.force,
        )
    except SpendCeilingExceeded as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    except QuotaStop as e:  # free-tier quota used up: finished arms are saved, rerun to continue
        print(str(e), file=sys.stderr)
        return EXIT_CODE_QUOTA_STOP
    if not args.dry_run and not args.no_report:
        for path in build_report():
            print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

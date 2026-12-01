"""qsched-compare: compare batch simulation results.

Reads a timestamped CSV from qsched-batch and generates a comprehensive
Markdown report with PNG comparison charts.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from qsched.analysis.report_generator import run_comparison
from qsched.log import add_quiet_option, apply_quiet_option


def main() -> int:
    """Main CLI entry point for result comparison."""
    parser = argparse.ArgumentParser(
        description="Compare quantum scheduling batch results and generate reports/charts"
    )
    parser.add_argument(
        "csv_file",
        type=Path,
        help="Path to batch results CSV file",
    )
    parser.add_argument(
        "--allow-incompatible",
        action="store_true",
        help="Generate the report even if rows come from different setups",
    )
    add_quiet_option(parser)
    args = parser.parse_args()
    apply_quiet_option(args)

    try:
        run_comparison(args.csv_file, allow_incompatible=args.allow_incompatible)
        return 0
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

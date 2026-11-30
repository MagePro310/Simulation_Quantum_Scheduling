#!/usr/bin/env python3
"""Run one algorithm on one config and write the serialized result as JSON.

run_experiments.py starts this in its own process for every run, so a timeout
or a crash (Aer can segfault) only loses that run. The Gantt chart goes to
--gantt if given, otherwise to a temporary file that is deleted: it never
falls back to results/charts/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument("--json", type=Path, required=True, help="where to write the result")
    parser.add_argument("--gantt", type=Path, default=None, help="keep the Gantt chart here")
    args = parser.parse_args()

    from qsched.pipeline.runner import run_pipeline

    with tempfile.TemporaryDirectory() as scratch:
        gantt = args.gantt or Path(scratch) / "gantt.png"
        result = run_pipeline(args.algorithm, config=args.config, gantt_output_path=gantt)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

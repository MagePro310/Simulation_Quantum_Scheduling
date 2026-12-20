#!/usr/bin/env python3
"""Pick a suite's runs out of the run store and write the runs.csv the analysis reads.

No simulation: run_experiments.py has computed the runs. A run that several experiments
use gets one row in each, with that experiment's coordinates (run_id, scenario, factors, ...).
Run it again after the store has grown or the matrix's suites have changed.

    python experiments/run/collect.py --suite full
    python experiments/analysis/summarize.py experiments/results/full/runs.csv

Writes <out>/runs.csv and <out>/matrix.yaml, a copy of the matrix for the analysis.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from run_experiments import add_selection_arguments, selected_runs
from run_store import HEADERS, RunStore

from qsched.paths import EXPERIMENTS_DIR, MATRIX_PATH

COORDINATES = [
    "run_id",
    "suite",
    "experiment",
    "scenario",
    "benchmark",
    "num_jobs",
    "num_machines",
    "machine_set",
    "min_qubits",
    "max_qubits",
    "factors",
]
# benchmark and num_jobs are both experiment coordinates and result columns: listed once
COLUMNS = COORDINATES + [h for h in HEADERS if h not in COORDINATES]


def collect(runs: list[dict], stored: dict[str, dict]) -> list[dict]:
    """One row per run that the store has: its result with the run's own coordinates."""
    return [
        {**stored[run["run_key"]], **run["coordinates"], "run_id": run["run_id"]}
        for run in runs if run["run_key"] in stored
    ]


def default_out(matrix_path: Path, suite: str) -> Path:
    """results/<suite>, or results/<matrix name>/<suite> for a matrix other than matrix.yaml."""
    results = EXPERIMENTS_DIR / "results"
    if matrix_path.resolve() != MATRIX_PATH:
        results /= matrix_path.stem
    return results / suite


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(parser)
    parser.add_argument("--out", type=Path, default=None,
                        help="default: experiments/results/[<matrix name>/]<suite>")
    parser.add_argument("--mixed-commits", action="store_true", help="accept runs of different code versions")
    args = parser.parse_args()

    _, runs = selected_runs(parser, args)
    rows = collect(runs, RunStore(args.store).rows())
    if not rows:
        print(f"No run of suite {args.suite} in {args.store}: compute them with run_experiments.py")
        return 1
    commits = {row["git_commit"] for row in rows}
    if len(commits) > 1 and not args.mixed_commits:
        print(f"ERROR: these runs come from different commits: {', '.join(sorted(commits))}.\n"
              "Recompute the old ones (run_experiments.py --other-commits rerun), or accept "
              "the mix with --mixed-commits.")
        return 1

    out = args.out or default_out(args.matrix, args.suite)
    out.mkdir(parents=True, exist_ok=True)
    (out / "matrix.yaml").write_text(args.matrix.read_text(encoding="utf-8"), encoding="utf-8")
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    shared = len(rows) - len({row["run_key"] for row in rows})
    print(f"{len(rows)} of {len(runs)} runs ({shared} reuse another experiment's) -> {out / 'runs.csv'}")
    if len(rows) < len(runs):
        print(f"WARNING: {len(runs) - len(rows)} runs are not computed yet")
    for column in ("host", "workers"):
        values = sorted({row[column] for row in rows})
        if len(values) > 1:
            print(f"WARNING: {column} differs between runs ({', '.join(values)}): don't compare their wall-clock timings")
    return 0


if __name__ == "__main__":
    sys.exit(main())

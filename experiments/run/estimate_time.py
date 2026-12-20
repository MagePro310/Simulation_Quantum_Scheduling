#!/usr/bin/env python3
"""Read a finished one-seed `check` suite: what failed, and how long the longer suites will take.

A longer suite's time is the sum of the wall times of the runs the store does not have yet,
each taken from the check run of the same case and algorithm, divided by the workers. Other seeds draw other job widths, so it
is an estimate, and it holds for the number of workers the check suite ran with.

With --gate COMMIT the exit code is 1 unless every run of the check suite succeeded at that
commit; run_full.sh calls it before a longer suite of the same matrix.

    python experiments/run/estimate_time.py --matrix experiments/matrix_traits.yaml --workers 14
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from run_experiments import expand
from run_store import RunStore, succeeded, unique_runs

from qsched.matrix import load_matrix
from qsched.paths import RUN_STORE_DIR

CHECK_SUITE = "check"
SEED = re.compile(r"__s\d+__")  # run ids: <experiment>__<scenario>__<benchmark>__<factors>__s<seed>__<algorithm>


def cell(run_id: str) -> str:
    """A run id without its seed: the same case and algorithm in every suite."""
    return SEED.sub("__", run_id)


def gate_problems(rows: dict[str, dict], expected: list[str], commit: str) -> list[str]:
    """Why the check suite does not clear the longer suites; empty if it does."""
    missing = [r for r in expected if r not in rows]
    failed = [r for r in expected if r in rows and rows[r]["process_status"] != "SUCCESS"]
    other = [
        r for r in expected
        if r in rows and rows[r]["process_status"] == "SUCCESS" and rows[r]["git_commit"] != commit
    ]
    problems = []
    for runs, what in ((missing, "not run"), (failed, "failed"), (other, f"not run at commit {commit}")):
        if runs:
            problems.append(f"{len(runs)} of {len(expected)} check runs {what}, e.g. {runs[0]}")
    return problems


def suite_seconds(rows: dict[str, dict], run_ids: list[str]) -> tuple[float, int]:
    """(summed wall time of these runs, how many have no check run to take it from)."""
    measured = {cell(run_id): float(row["wall_time_s"]) for run_id, row in rows.items()}
    times = [measured.get(cell(run_id)) for run_id in run_ids]
    known = [t for t in times if t is not None]
    return sum(known), len(times) - len(known)


def print_report(rows: dict[str, dict], matrix: dict, stored: dict[str, dict], workers: int) -> None:
    """Failures, time per case, and hours per suite; `rows` are the check runs by run id."""
    failed = [r for r in rows.values() if r["process_status"] != "SUCCESS"]
    print(f"{len(rows)} runs, {len(failed)} failed")
    reasons = Counter((r["algorithm"], r["error_message"].split(";")[0]) for r in failed)
    for (algorithm, reason), count in reasons.most_common():
        print(f"  FAILED {count:4d}  {algorithm:20s} {reason}")

    lost = Counter(
        r["algorithm"] for r in rows.values()
        if int(r["failed_jobs"] or 0) - int(r["rejected_jobs"] or 0) + int(r["blocked_jobs"] or 0) > 0
    )
    if lost:
        print("Finished but lost jobs (these runs rank last): " + ", ".join(f"{a} x{n}" for a, n in lost.most_common()))

    by_case: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for run_id, row in rows.items():
        by_case[cell(run_id).rsplit("__", 1)[0]].append((float(row["wall_time_s"]), row["algorithm"]))
    print(f"\n{'case':55s} {'median s':>9s} {'longest s':>10s}  slowest algorithm")
    for case, times in sorted(by_case.items(), key=lambda item: -max(item[1])[0]):
        longest, algorithm = max(times)
        print(f"{case:55s} {statistics.median(t for t, _ in times):9.1f} {longest:10.1f}  {algorithm}")

    print(f"\nEstimated time with {workers} workers:")
    for suite in matrix["suites"]:
        runs = unique_runs(expand(matrix, suite))
        run_ids = [run["run_id"] for run in runs if not succeeded(stored.get(run["run_key"]))]
        seconds, unknown = suite_seconds(rows, run_ids)
        note = f" (without {unknown} runs the check suite has no time for)" if unknown else ""
        print(f"  {suite:10s} {len(run_ids):6d} of {len(runs):6d} runs left  about {seconds / workers / 3600:6.1f} h{note}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--store", type=Path, default=RUN_STORE_DIR, help="default: experiments/results/store")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gate", metavar="COMMIT", help="only check that the suite is clean at this commit")
    args = parser.parse_args()

    matrix = load_matrix(args.matrix)
    stored = RunStore(args.store).rows()
    check = expand(matrix, CHECK_SUITE)
    rows = {run["run_id"]: stored[run["run_key"]] for run in check if run["run_key"] in stored}
    if args.gate:
        problems = gate_problems(rows, [run["run_id"] for run in check], args.gate)
        for problem in problems:
            print(problem)
        return 1 if problems else 0
    if not rows:
        print("No check runs in", args.store)
        return 1
    print_report(rows, matrix, stored, max(args.workers, 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Read a finished `check` suite (every cell once): what failed, and how long the other suites will take.

A longer suite's time is the sum of the wall times of the runs the store does not have yet,
each taken from the check run of the same cell and algorithm, divided by the workers. Other
seeds draw other job widths, so it is an estimate, and it holds for the number of workers the
check suite ran with. `latency` runs one at a time, in a store of its own.

With --gate the exit code is 1 unless every run of the check suite succeeded with the code,
models and generate.yaml of the current commit (analysis.yaml may have changed: fixing the
predictions comes after the check); run_full.sh calls it before `full` and `latency`.

    python experiments/run/estimate_time.py --workers 14
"""

from __future__ import annotations

import argparse
import re
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from run_experiments import expand
from run_store import RunStore, succeeded, unique_runs

from qsched.matrix import load_matrix
from qsched.paths import PROJECT_ROOT, RUN_STORE_DIR
from qsched.utils.provenance import git_commit

CHECK_SUITE = "check"
ONE_AT_A_TIME = "latency"  # the suite that measures time: one worker, its own store
RESULT_PATHS = ("src", "configs", "checkpoints", "experiments/generate.yaml")  # what a result depends on
SEED = re.compile(r"__s\d+__")  # run ids: <sweep>__<scenario>__<benchmark>__<factors>__s<seed>__<algorithm>


def cell(run_id: str) -> str:
    """A run id without its sweep and seed: the same workload type and algorithm in every suite."""
    return SEED.sub("__", run_id).split("__", 1)[1]


def same_results(old: str, new: str) -> bool:
    """Two commits give the same results: nothing a result depends on differs between them."""
    if old == new:
        return True
    if "dirty" in old + new:
        return False
    return subprocess.run(
        ["git", "diff", "--quiet", old, new, "--", *RESULT_PATHS], cwd=PROJECT_ROOT, capture_output=True
    ).returncode == 0


def gate_problems(
    rows: dict[str, dict], expected: list[str], commit: str, same: Callable[[str, str], bool] = same_results
) -> list[str]:
    """Why the check suite does not clear the other suites; empty if it does."""
    finished = {r for r in expected if r in rows and rows[r]["process_status"] == "SUCCESS"}
    outdated = {c for c in {rows[r]["git_commit"] for r in finished} if not same(c, commit)}
    missing = [r for r in expected if r not in rows]
    failed = [r for r in expected if r in rows and rows[r]["process_status"] != "SUCCESS"]
    other = [r for r in expected if r in finished and rows[r]["git_commit"] in outdated]
    problems = []
    for runs, what in ((missing, "not run"), (failed, "failed"), (other, f"run with other code, models or matrix than {commit}")):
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
    print(f"\n{'cell':55s} {'median s':>9s} {'longest s':>10s}  slowest algorithm")
    for case, times in sorted(by_case.items(), key=lambda item: -max(item[1])[0]):
        longest, algorithm = max(times)
        print(f"{case:55s} {statistics.median(t for t, _ in times):9.1f} {longest:10.1f}  {algorithm}")

    print(f"\nEstimated time with {workers} workers ({ONE_AT_A_TIME}: one at a time):")
    for suite in matrix["suites"]:
        runs = unique_runs(expand(matrix, suite))
        parallel = 1 if suite == ONE_AT_A_TIME else workers
        finished = {} if suite == ONE_AT_A_TIME else stored
        run_ids = [run["run_id"] for run in runs if not succeeded(finished.get(run["run_key"]))]
        seconds, unknown = suite_seconds(rows, run_ids)
        note = f" (without {unknown} runs the check suite has no time for)" if unknown else ""
        print(f"  {suite:10s} {len(run_ids):6d} of {len(runs):6d} runs left  about {seconds / parallel / 3600:6.1f} h{note}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, default=RUN_STORE_DIR, help="default: experiments/results/store")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--gate", action="store_true", help="only check that the suite is clean for the current commit")
    args = parser.parse_args()

    matrix = load_matrix()
    stored = RunStore(args.store).rows()
    check = expand(matrix, CHECK_SUITE)
    rows = {run["run_id"]: stored[run["run_key"]] for run in check if run["run_key"] in stored}
    if args.gate:
        problems = gate_problems(rows, [run["run_id"] for run in check], git_commit())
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

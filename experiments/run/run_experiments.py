#!/usr/bin/env python3
"""Compute the runs a suite of experiments/matrix.yaml needs and add them to the run store.

Each run (one algorithm on one generated workload) gets its own SimulationConfig
file and its own process, with a hard timeout. Results go to the run store (run_store.py,
default experiments/results/store/), where a run is kept once however many experiments
and suites use it. Only runs the store does not have are computed, so re-running the same
command resumes (FAILED runs are retried unless --no-retry). collect.py then writes the
suite's runs.csv for the analysis.

By default (--workers 1) runs execute one after another: a run finishes and its row is
in the store before the next one starts, so schedule_latency is measured with nothing else
of the suite running. --workers N runs N at once: faster, and the simulated outcomes are
the same, but the wall-clock timings are inflated by the shared CPU.

    python experiments/run/run_experiments.py --suite smoke
    python experiments/run/run_experiments.py --suite local --workers 4
    python experiments/run/run_experiments.py --suite full --workers 32 --experiment rq3_scaling
    python experiments/run/run_experiments.py --suite full --dry-run
    python experiments/run/collect.py --suite full
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import yaml
from run_store import RunStore, run_key, succeeded, unique_runs

from qsched.cli.batch import build_result_row
from qsched.matrix import load_matrix, matrix_algorithms, parse_seeds, qubit_bounds, workload_config
from qsched.paths import EXPERIMENTS_DIR, MATRIX_PATH, PROJECT_ROOT, RUN_STORE_DIR
from qsched.utils.provenance import git_commit


def _set_path(config: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = config
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value


def _slug(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", str(value)).strip("-")


def _scenarios(experiment: dict, matrix: dict) -> list[tuple[str, dict]]:
    if "grid" in experiment:
        grid = experiment["grid"]
        return [
            (f"n{n}_{m}", {"num_jobs": n, "machines": m, "qubits": grid["qubits"]})
            for n, m in itertools.product(grid["num_jobs"], grid["machines"])
        ]
    return [(name, matrix["scenarios"][name]) for name in experiment["scenarios"]]


def check_groups(matrix: dict) -> None:
    """Each algorithm in one algorithm_group only (summarize.py ranks by group).

    The groups together are the matrix's algorithms. analysis.extra_groups may overlap
    them, but needs new names and known members.
    """
    groups = matrix.get("algorithm_groups") or {}
    if not groups:
        raise ValueError("the matrix needs algorithm_groups: together they list the algorithms to run")
    listed = matrix_algorithms(matrix)
    duplicates = sorted({a for a in listed if listed.count(a) > 1})
    if duplicates:
        raise ValueError(f"an algorithm may be in one algorithm_group only: in several groups {duplicates}")
    extra_groups = (matrix.get("analysis") or {}).get("extra_groups") or {}
    clashes = sorted(set(extra_groups) & (set(groups) | {"all"}))
    unknown = sorted({
        m for members in extra_groups.values() for m in members
        if m not in groups and m not in listed
    })
    if clashes or unknown:
        raise ValueError(
            f"analysis.extra_groups: names already used {clashes}, "
            f"members that are neither a group nor an algorithm {unknown}"
        )


def expand(matrix: dict, suite: str, only: set[str] | None = None) -> list[dict]:
    """Every run of a suite, as {run_id, run_key, config, algorithm, coordinates}.

    The run_id names the run within its experiment; runs of different experiments that
    compute the same thing share a run_key.
    """
    defaults = matrix["defaults"]
    runs = []
    for experiment in matrix["suites"][suite]:
        if only and experiment["name"] not in only:
            continue
        algorithms = experiment.get("algorithms", matrix_algorithms(matrix))
        vary = experiment.get("vary", {})
        factor_names = list(vary)
        for scenario_name, scenario in _scenarios(experiment, matrix):
            machine_set = scenario["machines"]
            machines = matrix["machine_sets"][machine_set]
            for benchmark in experiment["benchmarks"]:
                low, high = qubit_bounds(scenario, benchmark, matrix)
                for values in itertools.product(*(vary[name] for name in factor_names)) or [()]:
                    factors = dict(zip(factor_names, values, strict=True))
                    for seed in parse_seeds(experiment["seeds"]):
                        config = workload_config(scenario, benchmark, seed, matrix)
                        config["execution"]["timeout"] = defaults["timeout"]
                        for path, value in factors.items():
                            _set_path(config, path, value)
                        factor_tag = "_".join(f"{p.split('.')[-1]}-{_slug(v)}" for p, v in factors.items()) or "base"
                        for algorithm in algorithms:
                            run_config = copy.deepcopy(config)
                            run_config["batch"]["algorithms"] = [algorithm]
                            run_id = "__".join([
                                experiment["name"], scenario_name, benchmark, factor_tag, f"s{seed}", algorithm,
                            ])
                            runs.append({
                                "run_id": run_id,
                                "run_key": run_key(algorithm, run_config),
                                "algorithm": algorithm,
                                "config": run_config,
                                "coordinates": {
                                    "suite": suite,
                                    "experiment": experiment["name"],
                                    "scenario": scenario_name,
                                    "benchmark": benchmark,
                                    "num_jobs": scenario["num_jobs"],
                                    "num_machines": len(machines),
                                    "machine_set": machine_set,
                                    "min_qubits": low,
                                    "max_qubits": high,
                                    "factors": json.dumps(factors, sort_keys=True),
                                    # also the run's execution.seed; set here so that a run
                                    # without a result (timeout, crash) keeps its seed too
                                    "seed": seed,
                                },
                            })
    return runs


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------

def _execute(run: dict, store: RunStore, timeout: int, keep_gantt: bool, on_start: Callable[[dict], None]) -> dict:
    on_start(run)
    key = run["run_key"]
    config_path = store.file("configs", key, ".yaml")
    json_path = store.file("json", key, ".json")
    json_path.unlink(missing_ok=True)  # an earlier attempt's result must not pass for this one's
    log_path = store.file("logs", key, ".log")
    config_path.write_text(yaml.safe_dump(run["config"], sort_keys=False), encoding="utf-8")

    command = [
        sys.executable, str(EXPERIMENTS_DIR / "run" / "run_one.py"),
        "--config", str(config_path), "--algorithm", run["algorithm"], "--json", str(json_path),
    ]
    if keep_gantt:
        command += ["--gantt", str(store.file("gantt", key, ".png"))]

    start = datetime.now(UTC).isoformat()
    began = time.monotonic()
    status, error, data = "FAILED", None, None
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT / "src")}
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            completed = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd=PROJECT_ROOT, env=env,
            )
            if completed.returncode == 0 and json_path.exists():
                data = json.loads(json_path.read_text(encoding="utf-8"))
                status = "SUCCESS"
            else:
                error = f"exit code {completed.returncode}; see logs/{key}.log"
        except subprocess.TimeoutExpired:
            error = f"timeout ({timeout}s)"
    end = datetime.now(UTC).isoformat()

    row = build_result_row(0, run["algorithm"], start, end, status, error, data)
    row["run_key"] = key
    row["wall_time_s"] = round(time.monotonic() - began, 2)
    row["git_commit"] = row["git_commit"] or git_commit()  # a run without a result has none
    return row


# ----------------------------------------------------------------------
# Progress report
# ----------------------------------------------------------------------

RATE_WINDOW_S = 600  # the ETA uses the throughput of the last 10 minutes
LONGEST_SHOWN = 3  # runs in progress listed by each heartbeat
LOW_MEMORY = 0.10  # heartbeat warns below this fraction of RAM available


def _clock(seconds: float) -> str:
    """Seconds as H:MM:SS, with a day count past 24 h."""
    days, rest = divmod(int(seconds), 86400)
    text = f"{rest // 3600}:{rest % 3600 // 60:02d}:{rest % 60:02d}"
    return f"{days}d {text}" if days else text


def _number(value: Any, spec: str) -> str:
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "-"


def _memory_gib() -> tuple[float, float] | None:
    """(available, total) RAM in GiB from /proc/meminfo; None off Linux."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            info = {key: int(value.split()[0]) for key, value in (line.split(":", 1) for line in f)}
        return info["MemAvailable"] / 2**20, info["MemTotal"] / 2**20
    except (OSError, KeyError, ValueError):
        return None


def _host_status() -> str:
    parts = []
    if hasattr(os, "getloadavg"):
        parts.append(f"load {os.getloadavg()[0]:.1f} on {os.cpu_count()} CPUs")
    memory = _memory_gib()
    if memory:
        available, total = memory
        parts.append(f"RAM available {available:.1f}/{total:.1f} GiB")
        if available < LOW_MEMORY * total:
            parts.append("WARNING: low memory, consider fewer --workers")
    return ", ".join(parts)


def _outcome(row: dict) -> str:
    """The run's key results, or its error."""
    if row["process_status"] != "SUCCESS":
        return f"error: {row['error_message']}"
    return (
        f"makespan {_number(row['makespan'], '.4g')}s  fidelity {_number(row['average_fidelity'], '.3f')}  "
        f"jobs ok {row['succeeded_jobs']}/{row['num_jobs']}  latency {_number(row['schedule_latency'], '.3g')}s"
    )


class Progress:
    """Console progress of a suite: a line per finished run, a periodic heartbeat, a final summary.

    A run that several experiments share counts for the first of them.

    Worker threads call `run_started`; the main thread calls `run_finished`; the heartbeat
    thread prints every `heartbeat` seconds, so a long stretch without finished runs (S4 DJ
    runs can take minutes each) still shows that the suite is alive and what it is running.
    """

    def __init__(self, pending: list[dict], timeout: int, heartbeat: float) -> None:
        self.total = len(pending)
        self.timeout = timeout
        self.heartbeat = heartbeat
        self.began = time.monotonic()
        self.lock = threading.Lock()
        self.running: dict[str, float] = {}
        self.finished_at: deque[float] = deque()
        self.done = 0
        self.failed = 0
        self.experiment_total = Counter(run["coordinates"]["experiment"] for run in pending)
        self.experiment_done: Counter[str] = Counter()
        self.experiment_failed: Counter[str] = Counter()
        self.experiment_began: dict[str, float] = {}
        self.failure_reasons: Counter[tuple[str, str]] = Counter()
        self.slowest: list[tuple[float, str]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._beat, name="heartbeat", daemon=True)

    def start(self) -> None:
        if self.heartbeat > 0:
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join()

    def run_started(self, run: dict) -> None:
        experiment = run["coordinates"]["experiment"]
        with self.lock:
            now = time.monotonic()
            self.running[run["run_id"]] = now
            self.experiment_began.setdefault(experiment, now)

    def run_finished(self, run: dict, row: dict) -> None:
        experiment = run["coordinates"]["experiment"]
        ok = row["process_status"] == "SUCCESS"
        with self.lock:
            self.running.pop(run["run_id"], None)
            self.finished_at.append(time.monotonic())
            self.done += 1
            self.experiment_done[experiment] += 1
            if not ok:
                self.failed += 1
                self.experiment_failed[experiment] += 1
                self.failure_reasons[(run["algorithm"], str(row["error_message"]).split(";")[0])] += 1
            self.slowest = sorted([*self.slowest, (row["wall_time_s"], run["run_id"])], reverse=True)[:5]
            print(
                f"{datetime.now():%H:%M:%S} [{self.done:>{len(str(self.total))}}/{self.total} "
                f"{100 * self.done / self.total:5.1f}%] {'OK' if ok else 'FAILED':6s} {row['wall_time_s']:>8.1f}s  "
                f"{run['run_id']}  | {_outcome(row)}",
                flush=True,
            )
            if self.experiment_done[experiment] == self.experiment_total[experiment]:
                self._print_experiment_done(experiment)

    def _print_experiment_done(self, experiment: str) -> None:
        wall = time.monotonic() - self.experiment_began.get(experiment, self.began)
        failed = self.experiment_failed[experiment]
        print(
            f"==== {datetime.now():%F %T} experiment {experiment} finished: "
            f"{self.experiment_total[experiment] - failed} succeeded, {failed} failed, wall {_clock(wall)}",
            flush=True,
        )

    def _rate(self, now: float) -> float:
        """Finished runs per second over the last RATE_WINDOW_S (or since the start)."""
        while self.finished_at and self.finished_at[0] < now - RATE_WINDOW_S:
            self.finished_at.popleft()
        window = min(RATE_WINDOW_S, now - self.began)
        return len(self.finished_at) / window if window > 0 else 0.0

    def _eta(self, now: float) -> str:
        rate = self._rate(now)
        if rate <= 0:
            return "throughput: no run finished in the last 10 min; eta unknown"
        remaining = (self.total - self.done) / rate
        finish = datetime.now() + timedelta(seconds=remaining)
        return (
            f"throughput {60 * rate:.1f} runs/min (last 10 min); "
            f"eta ~{_clock(remaining)} (around {finish:%a %H:%M})"
        )

    def _longest_running(self, now: float) -> str:
        longest = sorted(self.running.items(), key=lambda item: item[1])[:LONGEST_SHOWN]
        if not longest:
            return "none"
        return "; ".join(
            f"{_clock(now - began)}{' (>50% of timeout)' if now - began > self.timeout / 2 else ''} {run_id}"
            for run_id, began in longest
        )

    def report(self) -> None:
        """Print one heartbeat block."""
        with self.lock:
            now = time.monotonic()
            per_experiment = " | ".join(
                f"{name} {self.experiment_done[name]}/{count}" for name, count in self.experiment_total.items()
            )
            lines = [
                f"---- {datetime.now():%F %T} heartbeat: {self.done}/{self.total} done "
                f"({100 * self.done / max(self.total, 1):.1f}%), {self.failed} failed, "
                f"{len(self.running)} in progress, elapsed {_clock(now - self.began)}",
                f"     {self._eta(now)}",
                f"     experiments: {per_experiment}",
                f"     longest in progress: {self._longest_running(now)}",
                f"     host: {_host_status()}",
            ]
            print("\n".join(lines), flush=True)

    def _beat(self) -> None:
        while not self._stop.wait(self.heartbeat):
            self.report()

    def summary(self) -> None:
        """Print the totals, the failures by algorithm and reason, and the slowest runs."""
        print(
            f"\n==== {datetime.now():%F %T} done in {_clock(time.monotonic() - self.began)}: "
            f"{self.done - self.failed} succeeded, {self.failed} failed (of {self.total} run now)"
        )
        reasons = self.failure_reasons.most_common()
        for (algorithm, reason), count in reasons[:15]:
            print(f"     FAILED {count:5d}  {algorithm:20s} {reason}")
        if len(reasons) > 15:
            print(f"     ... and {len(reasons) - 15} more (algorithm, reason) pairs; see runs.csv and logs/")
        if self.slowest:
            print("     slowest runs: " + "; ".join(f"{_clock(t)} {run_id}" for t, run_id in self.slowest))


def _finished_runs(
    pending: list[dict], store: RunStore, timeout: int, keep_gantt: bool, progress: Progress, workers: int
) -> Iterator[tuple[dict, dict]]:
    """Yield (run, row) as each run finishes.

    With one worker a run starts only when the caller asks for the next one, i.e. after
    the previous row is in the store: nothing else of the suite runs meanwhile, so
    wall-clock timings (schedule_latency, cutting_time, setup_time) are measured on an
    otherwise idle CPU. With more, `workers` runs share the CPU (outcomes are unaffected).
    """
    if workers <= 1:
        for run in pending:
            yield run, _execute(run, store, timeout, keep_gantt, progress.run_started)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_execute, run, store, timeout, keep_gantt, progress.run_started): run for run in pending
        }
        for future in as_completed(futures):
            yield futures[future], future.result()


def _compute(pending: list[dict], store: RunStore, timeout: int, args: argparse.Namespace) -> int:
    """Run `pending` into the store; the number of failed runs."""
    progress = Progress(pending, timeout, args.heartbeat)
    how = {"workers": args.workers, "host": socket.gethostname()}
    progress.start()
    try:
        for run, row in _finished_runs(pending, store, timeout, args.gantt, progress, args.workers):
            store.append({**row, **how})
            progress.run_finished(run, row)
    finally:
        progress.stop()
    progress.summary()
    return progress.failed


# ----------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------

def add_selection_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments that name a suite's runs and the store (shared with collect.py)."""
    parser.add_argument("--suite", required=True, help="smoke | local | full (suites in matrix.yaml)")
    parser.add_argument("--experiment", action="append", help="only this experiment (repeatable)")
    parser.add_argument("--matrix", type=Path, default=MATRIX_PATH)
    parser.add_argument("--store", type=Path, default=RUN_STORE_DIR, help="default: experiments/results/store")


def selected_runs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[dict, list[dict]]:
    """(matrix, the runs `add_selection_arguments`'s arguments name); exits on a bad matrix or suite."""
    matrix = load_matrix(args.matrix)
    try:
        check_groups(matrix)
    except ValueError as error:
        parser.error(str(error))
    if args.suite not in matrix["suites"]:
        parser.error(f"unknown suite {args.suite!r}; choose from {sorted(matrix['suites'])}")
    return matrix, expand(matrix, args.suite, set(args.experiment) if args.experiment else None)


def pending_runs(
    runs: list[dict], stored: dict[str, dict], commit: str, *, retry_failed: bool, other_commits: str
) -> list[dict]:
    """The runs still to compute, each once.

    Raises ValueError if runs to reuse were computed by another commit than `commit`,
    unless other_commits is "rerun" (compute them again) or "reuse".
    """
    unique = unique_runs(runs)
    finished = [
        run for run in unique
        if succeeded(stored.get(run["run_key"])) or (run["run_key"] in stored and not retry_failed)
    ]
    stale = {run["run_key"] for run in finished if stored[run["run_key"]]["git_commit"] != commit}
    if stale and other_commits == "refuse":
        found = {stored[key]["git_commit"] for key in stale}
        raise ValueError(
            f"{len(stale)} of these runs are in the store from another commit ({', '.join(sorted(found))}; "
            f"now {commit}). Choose --other-commits rerun (compute them again) or reuse (the code "
            "that changed does not affect them), or give another --store."
        )
    skip = {run["run_key"] for run in finished}
    if other_commits == "rerun":
        skip -= stale
    return [run for run in unique if run["run_key"] not in skip]


def _print_plan(args: argparse.Namespace, runs: list[dict], pending: list[dict], timeout: int, commit: str) -> None:
    by_experiment = Counter(run["coordinates"]["experiment"] for run in runs)
    unique = len(unique_runs(runs))
    print(f"Suite {args.suite}: {len(runs)} runs ({', '.join(f'{k}: {v}' for k, v in by_experiment.items())})")
    print(f"Different runs: {unique}; in the store: {unique - len(pending)}; to run: {len(pending)}; "
          f"workers: {args.workers}; timeout: {timeout}s")
    print(f"Store: {args.store}")
    if commit.endswith("-dirty") and len(pending) < unique:
        print("WARNING: uncommitted changes in src/ or configs/: the stored runs may come from different code")
    if args.workers > 1:
        print(
            f"NOTE: {args.workers} runs share the CPU, so wall-clock timings (schedule_latency, "
            "cutting_time, setup_time) are inflated and noisy; use --workers 1 to compare them"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(parser)
    parser.add_argument(
        "--workers", type=int, default=1,
        help="runs in parallel, one process each (default 1: one run at a time, each written to the store "
             "before the next starts; needed for comparable schedule_latency)",
    )
    parser.add_argument("--timeout", type=int, default=None, help="seconds per run (default from matrix)")
    parser.add_argument("--gantt", action="store_true", help="keep a Gantt chart per run")
    parser.add_argument("--no-retry", action="store_true", help="do not retry runs that FAILED before")
    parser.add_argument(
        "--other-commits", choices=("refuse", "rerun", "reuse"), default="refuse",
        help="what to do with stored runs computed by another commit (default: refuse to start)",
    )
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    parser.add_argument(
        "--heartbeat", type=float, default=60,
        help="seconds between progress reports while runs are in progress (0: off; default 60)",
    )
    args = parser.parse_args()

    matrix, runs = selected_runs(parser, args)
    store = RunStore(args.store)
    timeout = args.timeout or int(matrix["defaults"]["timeout"])
    commit = git_commit()

    def plan() -> list[dict]:
        pending = pending_runs(
            runs, store.rows(), commit, retry_failed=not args.no_retry, other_commits=args.other_commits
        )
        _print_plan(args, runs, pending, timeout, commit)
        return pending

    try:
        if args.dry_run:
            pending = plan()
            for run in pending[:20]:
                print("  ", run["run_id"])
            if len(pending) > 20:
                print(f"   ... and {len(pending) - 20} more")
            return 0
        with store.locked():
            return 1 if _compute(plan(), store, timeout, args) else 0
    except (ValueError, RuntimeError) as error:
        print(f"ERROR: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

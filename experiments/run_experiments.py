#!/usr/bin/env python3
"""Expand a suite of experiments/matrix.yaml into runs, execute them, collect one CSV.

Each run (one algorithm on one generated workload) gets its own SimulationConfig
file and its own process, with a hard timeout. Results go to <out>/runs.csv, one
row per run: the columns of run_batch.py plus the experiment coordinates.
Re-running the same command resumes: runs already in runs.csv with status
SUCCESS are skipped (FAILED ones are retried unless --no-retry).

    python experiments/run_experiments.py --suite smoke
    python experiments/run_experiments.py --suite local --workers 4
    python experiments/run_experiments.py --suite full --workers 32 --experiment rq3_scaling
    python experiments/run_experiments.py --suite full --dry-run
"""

from __future__ import annotations

import argparse
import copy
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from run_batch import RESULT_HEADERS, build_result_row  # noqa: E402

MATRIX = Path(__file__).resolve().parent / "matrix.yaml"
EXTRA_HEADERS = [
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
    "wall_time_s",
]
HEADERS = EXTRA_HEADERS + RESULT_HEADERS

_CAPACITY_CACHE: dict[str, int] = {}


# ----------------------------------------------------------------------
# Expansion
# ----------------------------------------------------------------------

def _capacity(backend_name: str) -> int:
    if backend_name not in _CAPACITY_CACHE:
        from source.simulator.backends import get_fake_backend

        _CAPACITY_CACHE[backend_name] = get_fake_backend(backend_name).num_qubits
    return _CAPACITY_CACHE[backend_name]


def _seeds(spec: Any) -> list[int]:
    if isinstance(spec, list):
        return [int(s) for s in spec]
    if isinstance(spec, int):
        return [spec]
    low, high = (int(x) for x in str(spec).split("-"))
    return list(range(low, high + 1))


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
    """algorithm_groups must partition defaults.algorithms (summarize.py ranks by group)."""
    groups = matrix.get("algorithm_groups") or {}
    if not groups:
        return
    listed = [a for members in groups.values() for a in members]
    duplicates = sorted({a for a in listed if listed.count(a) > 1})
    missing = sorted(set(matrix["defaults"]["algorithms"]) - set(listed))
    extra = sorted(set(listed) - set(matrix["defaults"]["algorithms"]))
    if duplicates or missing or extra:
        raise ValueError(
            f"algorithm_groups must partition defaults.algorithms: in several groups {duplicates}, "
            f"in no group {missing}, not in defaults {extra}"
        )


def expand(matrix: dict, suite: str, only: set[str] | None = None) -> list[dict]:
    """Every run of a suite, as {run_id, config, algorithm, coordinates}."""
    defaults = matrix["defaults"]
    runs = []
    for experiment in matrix["suites"][suite]:
        if only and experiment["name"] not in only:
            continue
        algorithms = experiment.get("algorithms", defaults["algorithms"])
        vary = experiment.get("vary", {})
        factor_names = list(vary)
        for scenario_name, scenario in _scenarios(experiment, matrix):
            machine_set = scenario["machines"]
            machines = matrix["machine_sets"][machine_set]
            largest = max(_capacity(name) for name in machines)
            for benchmark in experiment["benchmarks"]:
                options = matrix["benchmarks"].get(benchmark) or {}
                low, high = scenario["qubits"]
                if options.get("max_qubits") == "fit":
                    high = min(high, largest)
                elif options.get("max_qubits") is not None:
                    high = min(high, int(options["max_qubits"]))
                low = min(low, high)
                for values in itertools.product(*(vary[name] for name in factor_names)) or [()]:
                    factors = dict(zip(factor_names, values))
                    for seed in _seeds(experiment["seeds"]):
                        config = {
                            "workload": {
                                "benchmark": benchmark,
                                "generator": {
                                    "num_jobs": scenario["num_jobs"],
                                    "min_qubits": low,
                                    "max_qubits": high,
                                    "shots": defaults["shots"],
                                },
                            },
                            "machines": list(machines),
                            "scheduling": copy.deepcopy(defaults["scheduling"]),
                            "execution": {
                                **copy.deepcopy(defaults["execution"]),
                                "seed": seed,
                                "timeout": defaults["timeout"],
                            },
                            "batch": {"auto_compare": False},
                        }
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
                                },
                            })
    return runs


# ----------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------

def _done(csv_path: Path, retry_failed: bool) -> set[str]:
    if not csv_path.exists():
        return set()
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {
            row["run_id"] for row in csv.DictReader(f)
            if row["process_status"] == "SUCCESS" or not retry_failed
        }


def _execute(run: dict, out: Path, timeout: int, keep_gantt: bool) -> dict:
    run_id = run["run_id"]
    config_path = out / "configs" / f"{run_id}.yaml"
    json_path = out / "json" / f"{run_id}.json"
    log_path = out / "logs" / f"{run_id}.log"
    for path in (config_path, json_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(run["config"], sort_keys=False), encoding="utf-8")

    command = [
        sys.executable, str(PROJECT_ROOT / "experiments" / "run_one.py"),
        "--config", str(config_path), "--algorithm", run["algorithm"], "--json", str(json_path),
    ]
    if keep_gantt:
        command += ["--gantt", str(out / "gantt" / f"{run_id}.png")]

    start = datetime.now(timezone.utc).isoformat()
    began = time.monotonic()
    status, error, data = "FAILED", None, None
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    with open(log_path, "w", encoding="utf-8") as log:
        try:
            completed = subprocess.run(
                command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout, cwd=PROJECT_ROOT, env=env,
            )
            if completed.returncode == 0 and json_path.exists():
                data = json.loads(json_path.read_text(encoding="utf-8"))
                status = "SUCCESS"
            else:
                error = f"exit code {completed.returncode}; see logs/{run_id}.log"
        except subprocess.TimeoutExpired:
            error = f"timeout ({timeout}s)"
    end = datetime.now(timezone.utc).isoformat()

    row = build_result_row(0, run["algorithm"], start, end, status, error, data)
    row.update(run["coordinates"])
    row["run_id"] = run_id
    row["wall_time_s"] = round(time.monotonic() - began, 2)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", required=True, help="smoke | local | full (suites in matrix.yaml)")
    parser.add_argument("--experiment", action="append", help="only this experiment (repeatable)")
    parser.add_argument("--matrix", type=Path, default=MATRIX)
    parser.add_argument("--out", type=Path, default=None, help="default: experiments/results/<suite>")
    parser.add_argument("--workers", type=int, default=1, help="runs in parallel (one process each)")
    parser.add_argument("--timeout", type=int, default=None, help="seconds per run (default from matrix)")
    parser.add_argument("--gantt", action="store_true", help="keep a Gantt chart per run")
    parser.add_argument("--no-retry", action="store_true", help="do not retry runs that FAILED before")
    parser.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    args = parser.parse_args()

    matrix = yaml.safe_load(args.matrix.read_text(encoding="utf-8"))
    try:
        check_groups(matrix)
    except ValueError as error:
        parser.error(str(error))
    if args.suite not in matrix["suites"]:
        parser.error(f"unknown suite {args.suite!r}; choose from {sorted(matrix['suites'])}")
    runs = expand(matrix, args.suite, set(args.experiment) if args.experiment else None)
    out = args.out or PROJECT_ROOT / "experiments" / "results" / args.suite
    csv_path = out / "runs.csv"
    timeout = args.timeout or int(matrix["defaults"]["timeout"])

    done = _done(csv_path, retry_failed=not args.no_retry)
    pending = [run for run in runs if run["run_id"] not in done]
    by_experiment: dict[str, int] = {}
    for run in runs:
        by_experiment[run["coordinates"]["experiment"]] = by_experiment.get(run["coordinates"]["experiment"], 0) + 1
    print(f"Suite {args.suite}: {len(runs)} runs ({', '.join(f'{k}: {v}' for k, v in by_experiment.items())})")
    print(f"Already done: {len(runs) - len(pending)}; to run: {len(pending)}; workers: {args.workers}; timeout: {timeout}s")
    print(f"Output: {out}")
    if args.dry_run:
        for run in pending[:20]:
            print("  ", run["run_id"])
        if len(pending) > 20:
            print(f"   ... and {len(pending) - 20} more")
        return 0

    out.mkdir(parents=True, exist_ok=True)
    (out / "matrix.yaml").write_text(args.matrix.read_text(encoding="utf-8"), encoding="utf-8")
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=HEADERS).writeheader()

    failures = 0
    began = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(args.workers, 1)) as pool:
        futures = {pool.submit(_execute, run, out, timeout, args.gantt): run for run in pending}
        for count, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=HEADERS).writerow({k: row.get(k, "") for k in HEADERS})
            failures += row["process_status"] != "SUCCESS"
            elapsed = time.monotonic() - began
            eta = elapsed / count * (len(pending) - count)
            print(
                f"[{count}/{len(pending)}] {row['process_status']:7s} {row['wall_time_s']:>7}s  {row['run_id']}"
                f"  (elapsed {elapsed / 60:.1f} min, eta {eta / 60:.1f} min)",
                flush=True,
            )

    print(f"\nDone: {len(pending) - failures} succeeded, {failures} failed. Results: {csv_path}")
    print(f"Summarize: python experiments/summarize.py {csv_path}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

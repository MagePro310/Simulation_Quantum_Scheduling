"""Training and validation workloads for the learned algorithms, drawn like the experiments'.

A training workload is one SimulationConfig built the way `experiments/run_experiments.py`
builds a run: a scenario of `experiments/matrix.yaml` (its S1-S4 or a cell of the rq3
scaling grid), one circuit family with the matrix's qubit bounds, the matrix defaults
(shots, cut budget, cutting policy), and a seed that draws the jobs. Seed s picks the
scenario and family too, so a seed is one reproducible workload.

Seeds are kept apart from evaluation: training uses TRAIN_SEEDS, validation
VALIDATION_SEEDS, and `check_disjoint` refuses any seed a matrix suite evaluates on, so
a trained model never sees an evaluation workload.
"""

from __future__ import annotations

import contextlib
import copy
import io
import itertools
import random
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MATRIX_PATH = PROJECT_ROOT / "experiments" / "matrix.yaml"

TRAIN_SEEDS = range(10_000, 20_000)
VALIDATION_SEEDS = range(20_000, 30_000)


def load_matrix(path: str | Path = MATRIX_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _seeds(spec: Any) -> list[int]:
    if isinstance(spec, list):
        return [int(s) for s in spec]
    if isinstance(spec, int):
        return [spec]
    low, high = (int(x) for x in str(spec).split("-"))
    return list(range(low, high + 1))


def evaluation_seeds(matrix: dict) -> set[int]:
    """Every seed some suite of the matrix runs."""
    return {
        seed
        for experiments in matrix["suites"].values()
        for experiment in experiments
        for seed in _seeds(experiment["seeds"])
    }


def check_disjoint(seeds: Iterable[int], matrix: dict) -> None:
    """Raise if a training or validation seed is also an evaluation seed."""
    overlap = sorted(set(seeds) & evaluation_seeds(matrix))
    if overlap:
        raise ValueError(f"seeds {overlap[:10]} are evaluation seeds of experiments/matrix.yaml.")


def scenario_specs(matrix: dict, max_machines: int | None = None, max_jobs: int | None = None,
                   num_machines: int | None = None) -> list[dict]:
    """Scenarios S1-S4 and the rq3 grid cells, as {num_jobs, machines, qubits}; optionally only
    clusters of at most `max_machines`, or of exactly `num_machines`, machines."""
    specs = [dict(spec) for spec in matrix["scenarios"].values()]
    for experiments in matrix["suites"].values():
        for experiment in experiments:
            grid = experiment.get("grid")
            if grid:
                specs += [
                    {"num_jobs": n, "machines": m, "qubits": list(grid["qubits"])}
                    for n, m in itertools.product(grid["num_jobs"], grid["machines"])
                ]
    unique = {(s["num_jobs"], s["machines"], tuple(s["qubits"])): s for s in specs}
    return [
        s for s in unique.values()
        if (max_machines is None or len(matrix["machine_sets"][s["machines"]]) <= max_machines)
        and (max_jobs is None or s["num_jobs"] <= max_jobs)
        and (num_machines is None or len(matrix["machine_sets"][s["machines"]]) == num_machines)
    ]


def workload_config(spec: dict, benchmark: str, seed: int, matrix: dict) -> dict:
    """The SimulationConfig dict of one workload, with run_experiments.expand's bounds."""
    from source.simulator.backends import get_fake_backend

    defaults = matrix["defaults"]
    machines = list(matrix["machine_sets"][spec["machines"]])
    largest = max(get_fake_backend(name).num_qubits for name in machines)
    options = matrix["benchmarks"].get(benchmark) or {}
    low, high = spec["qubits"]
    if options.get("max_qubits") == "fit":
        high = min(high, largest)
    elif options.get("max_qubits") is not None:
        high = min(high, int(options["max_qubits"]))
    low = min(low, high)
    return {
        "workload": {
            "benchmark": benchmark,
            "generator": {"num_jobs": spec["num_jobs"], "min_qubits": low, "max_qubits": high,
                          "shots": defaults["shots"]},
        },
        "machines": machines,
        "scheduling": copy.deepcopy(defaults["scheduling"]),
        "execution": {**copy.deepcopy(defaults["execution"]), "seed": seed},
        "batch": {"auto_compare": False},
    }


def sample_config(seed: int, matrix: dict, max_machines: int | None = None, max_jobs: int | None = None,
                  num_machines: int | None = None) -> dict:
    """Seed -> (scenario, family) uniformly over the matrix's, then its workload config."""
    specs = scenario_specs(matrix, max_machines, max_jobs, num_machines)
    if not specs:
        raise ValueError("no matrix scenario fits max_machines / max_jobs / num_machines.")
    rng = random.Random(seed)
    spec = rng.choice(specs)
    benchmark = rng.choice(sorted(matrix["benchmarks"]))
    return workload_config(spec, benchmark, seed, matrix)


def build_workload(config: dict):
    """(scheduler jobs, machines) as an algorithm receives them: input, then the mandatory cut.

    Jobs the mandatory cut rejects (over the cut budget) are left out, as for every algorithm.
    """
    from source.flow.input.input_phase import InputPhase
    from source.flow.schedule.cutting import SchedulingCutterHelper
    from source.flow.schedule.pre_schedule import PreSchedulePhase
    from source.models.schedule_result import ResultOfSchedule

    with contextlib.redirect_stdout(io.StringIO()):
        jobs, machines = InputPhase(config=config).create_input(ResultOfSchedule())
        SchedulingCutterHelper.max_subexperiments = config["scheduling"]["max_subexperiments"]
        scheduler_job = PreSchedulePhase(config["scheduling"]["cutting_policy"]).execute(jobs, machines)
    return scheduler_job, machines

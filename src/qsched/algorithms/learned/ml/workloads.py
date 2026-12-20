"""Training and validation workloads for the learned algorithms, drawn like the experiments'.

A training workload is one SimulationConfig built the way `experiments/run/run_experiments.py`
builds a run: a scenario of `experiments/train/workloads.yaml` (its S1-S4 or a cell of its
grid), one circuit family with its qubit bounds, the file's defaults (cut budget), and a
seed that draws the jobs. Seed s picks the scenario and family too, so a seed is one
reproducible workload.

Seeds are kept apart from evaluation: training uses TRAIN_SEEDS, validation
VALIDATION_SEEDS, and `check_disjoint` refuses any seed a matrix suite evaluates on, so
a trained model never sees an evaluation workload.
"""

from __future__ import annotations

import contextlib
import io
import itertools
import random
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from qsched.matrix import load_matrix, parse_seeds, suite_sweeps, workload_config
from qsched.paths import TRAINING_WORKLOADS_PATH

if TYPE_CHECKING:
    from qsched.core.job import SchedulerJobInfo
    from qsched.core.machine import MachineCharacteristic

TRAIN_SEEDS = range(10_000, 20_000)
VALIDATION_SEEDS = range(20_000, 30_000)


def load_training_workloads() -> dict:
    """`experiments/train/workloads.yaml`: the scenarios, grid, families and machines to draw from."""
    return load_matrix(TRAINING_WORKLOADS_PATH)


def evaluation_seeds(matrix: dict) -> set[int]:
    """Every seed some suite of the experiment matrix runs."""
    return {
        seed
        for suite in matrix["suites"]
        for sweep in suite_sweeps(matrix, suite)
        for seed in parse_seeds(sweep["seeds"])
    }


def check_disjoint(seeds: Iterable[int], matrix: dict) -> None:
    """Raise if a training or validation seed is also an evaluation seed."""
    overlap = sorted(set(seeds) & evaluation_seeds(matrix))
    if overlap:
        raise ValueError(f"seeds {overlap[:10]} are evaluation seeds of experiments/generate.yaml.")


def scenario_specs(workloads: dict, max_machines: int | None = None, max_jobs: int | None = None,
                   num_machines: int | None = None) -> list[dict]:
    """The training scenarios and the grid's cells, as {num_jobs, machines, qubits}; optionally only
    clusters of at most `max_machines`, or of exactly `num_machines`, machines."""
    specs = [dict(spec) for spec in workloads["scenarios"].values()]
    grid = workloads["grid"]
    specs += [
        {"num_jobs": n, "machines": m, "qubits": list(grid["qubits"])}
        for n, m in itertools.product(grid["num_jobs"], grid["machines"])
    ]
    unique = {(s["num_jobs"], s["machines"], tuple(s["qubits"])): s for s in specs}
    return [
        s for s in unique.values()
        if (max_machines is None or len(workloads["machine_sets"][s["machines"]]) <= max_machines)
        and (max_jobs is None or s["num_jobs"] <= max_jobs)
        and (num_machines is None or len(workloads["machine_sets"][s["machines"]]) == num_machines)
    ]


def sample_config(seed: int, workloads: dict, max_machines: int | None = None, max_jobs: int | None = None,
                  num_machines: int | None = None) -> dict:
    """Seed -> (scenario, family) uniformly over those of `workloads`, then its workload config."""
    specs = scenario_specs(workloads, max_machines, max_jobs, num_machines)
    if not specs:
        raise ValueError("no training scenario fits max_machines / max_jobs / num_machines.")
    rng = random.Random(seed)
    spec = rng.choice(specs)
    benchmark = rng.choice(sorted(workloads["benchmarks"]))
    return workload_config(spec, benchmark, seed, workloads)


def build_workload(config: dict) -> tuple[dict[str, SchedulerJobInfo], dict[str, MachineCharacteristic]]:
    """(scheduler jobs, machines) as an algorithm receives them: input, then the mandatory cut.

    Jobs the mandatory cut rejects (over the cut budget) are left out, as for every algorithm.
    """
    from qsched.core.schedule_result import ResultOfSchedule
    from qsched.core.simulation_config import SimulationConfig
    from qsched.pipeline.input.input_phase import InputPhase
    from qsched.pipeline.schedule.cutting import SchedulingCutterHelper
    from qsched.pipeline.schedule.pre_schedule import PreSchedulePhase

    resolved = SimulationConfig.resolve(config)  # settings the file leaves out take their defaults
    scheduling = resolved.scheduling
    # The run's cut budget and cut type apply only inside this block, as in SchedulePhase
    with contextlib.redirect_stdout(io.StringIO()), SchedulingCutterHelper.session(
        max_subexperiments=scheduling.max_subexperiments,
        cut_type=scheduling.cut_type,
    ):
        jobs, machines = InputPhase(config=resolved).create_input(ResultOfSchedule())
        scheduler_job = PreSchedulePhase(scheduling.cutting_policy).execute(jobs, machines)
    return scheduler_job, machines


def draw_workload(
    seed: int, **sample_kwargs: Any
) -> tuple[dict, dict[str, SchedulerJobInfo], dict[str, MachineCharacteristic]]:
    """(config, scheduler jobs, machines) of workload `seed`; see `sample_config` for the limits."""
    config = sample_config(seed, load_training_workloads(), **sample_kwargs)
    jobs, machines = build_workload(config)
    return config, jobs, machines


def workload_summary(seed: int, config: dict, jobs: dict, machines: dict) -> dict[str, int | str]:
    """Which workload an episode environment holds (its `workload`, read by the training logs)."""
    return {"seed": seed, "benchmark": config["workload"]["benchmark"], "jobs": len(jobs), "machines": len(machines)}

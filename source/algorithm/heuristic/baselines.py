"""Reference baselines: Greedy (earliest-free machine) and Random placement.

Neither comes from a paper. They anchor the comparison: a scheduler that does not beat
Random has learned nothing from the workload, and Greedy is the "earliest available
QNode" rule that DRLQ's and QFOR's papers compare against (and that
`learning/training.py::greedy_act` uses to judge the trained policies), so the
benchmark can check those claims on its own workloads.

Both take jobs in arrival, then input, order, consider only machines the job fits, and
run each machine's queue one job at a time (FIFO, no multi-programming), like the
paper schedulers of tier 2.

- Greedy: each job goes to the fitting machine that frees up first, with free times
  advanced by the engine's run time of the job on that machine
  (`estimators.processing_time`). Ties go to the machine listed first.
- Random: each job goes to a fitting machine drawn uniformly, from a generator seeded
  by `seed` (default 0), so a run is reproducible.
"""

from __future__ import annotations

import random

from source.algorithm.common import queue_one_at_a_time
from source.algorithm.estimators import fits, processing_time
from source.algorithm.registry import register_algorithm
from source.models.job import SchedulerJobInfo
from source.models.machine import MachineCharacteristic


def arrival_order(scheduler_job: dict[str, SchedulerJobInfo]) -> list[str]:
    """Job names by arrival time, then input order."""
    position = {name: i for i, name in enumerate(scheduler_job)}
    return sorted(
        scheduler_job,
        key=lambda n: (scheduler_job[n].job_information.arrival_time or 0.0, position[n]),
    )


def fitting_machines(name: str, job: SchedulerJobInfo, machines: dict[str, MachineCharacteristic],
                     algorithm: str) -> list[str]:
    candidates = [m for m, machine in machines.items() if fits(job.job_information, machine)]
    if not candidates:
        raise ValueError(f"{algorithm}: job '{name}' fits no machine.")
    return candidates


@register_algorithm("Greedy")
class Greedy:
    """Earliest-free fitting machine, FIFO, one job at a time per machine."""

    def __init__(self):
        self.decisions: dict[str, dict] = {}

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        if not scheduler_job:
            return scheduler_job
        free_at = {m: 0.0 for m in machines}
        position = {m: i for i, m in enumerate(machines)}
        assignment: dict[str, str] = {}
        self.decisions = {}
        for name in arrival_order(scheduler_job):
            job = scheduler_job[name]
            candidates = fitting_machines(name, job, machines, "Greedy")
            chosen = min(candidates, key=lambda m: (free_at[m], position[m]))
            self.decisions[name] = {"machine": chosen, "free_at": dict(free_at)}
            free_at[chosen] += processing_time(job.job_information, machines[chosen])
            assignment[name] = chosen
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job


@register_algorithm("Random")
class Random:
    """Uniformly random fitting machine, FIFO, one job at a time per machine."""

    def __init__(self, seed: int = 0):
        self.seed = int(seed)

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        if not scheduler_job:
            return scheduler_job
        generator = random.Random(self.seed)
        assignment = {
            name: generator.choice(fitting_machines(name, scheduler_job[name], machines, "Random"))
            for name in arrival_order(scheduler_job)
        }
        queue_one_at_a_time(scheduler_job, assignment)
        return scheduler_job

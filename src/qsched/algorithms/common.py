"""Common helper functions for quantum scheduling algorithms."""

from __future__ import annotations

from collections.abc import Iterable

from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.utils.timing import estimate_job_duration


def arrival_order(scheduler_job: dict[str, SchedulerJobInfo]) -> list[str]:
    """Job names by arrival time, then input order."""
    position = {name: i for i, name in enumerate(scheduler_job)}
    return sorted(
        scheduler_job,
        key=lambda n: (scheduler_job[n].job_info.arrival_time or 0.0, position[n]),
    )


def round_robin(
    names: Iterable[str], candidates: dict[str, list[str]], machine_names: list[str]
) -> dict[str, str]:
    """Each job, in order, to the next machine in turn among its candidates (job -> machine)."""
    assignment: dict[str, str] = {}
    pointer = 0
    for name in names:
        for step in range(len(machine_names)):
            machine = machine_names[(pointer + step) % len(machine_names)]
            if machine in candidates[name]:
                assignment[name] = machine
                pointer = (pointer + step + 1) % len(machine_names)
                break
    return assignment


def merge_dependencies(
    existing_dependencies: list[JobInfo | None],
    new_dependencies: list[JobInfo],
) -> list[JobInfo | None]:
    """Keep dependency order and deduplicate by object identity."""
    dependencies: list[JobInfo | None] = []
    seen_ids: set[int] = set()
    for dependency in existing_dependencies + new_dependencies:
        dependency_id = id(dependency)
        if dependency_id not in seen_ids:
            dependencies.append(dependency)
            seen_ids.add(dependency_id)
    return dependencies


def queue_one_at_a_time(scheduler_job: dict[str, SchedulerJobInfo], assignment: dict[str, str]) -> None:
    """FIFO queue per machine, one job at a time: jobs run in the order given (the
    assignment dict's order), each waiting for the previous job on its machine, so the
    engine never packs two of them into one batch."""
    previous: dict[str, JobInfo] = {}
    order: dict[str, int] = {}
    for name, machine in assignment.items():
        job = scheduler_job[name]
        job.assigned_machine = machine
        job.dispatch_order = order.get(machine, 0)
        if machine in previous:
            job.depends_on = merge_dependencies(job.depends_on or [], [previous[machine]])
        else:
            job.depends_on = job.depends_on or []
        previous[machine] = job.job_info
        order[machine] = job.dispatch_order + 1


def queue_batches(
    scheduler_job: dict[str, SchedulerJobInfo], machine: str, batches: Iterable[Iterable[str]]
) -> None:
    """Queue batches of jobs on one machine, to run one batch after another.

    The jobs of a batch share a dispatch order (the batch's index) and may run together;
    each waits for every job of the previous batch. Existing dependencies are kept.
    """
    previous: list[JobInfo] = []
    for order, batch in enumerate(batches):
        names = list(batch)
        for name in names:
            job = scheduler_job[name]
            job.assigned_machine = machine
            job.dispatch_order = order
            job.depends_on = merge_dependencies(job.depends_on or [], previous)
        previous = [scheduler_job[name].job_info for name in names]


__all__ = [
    "arrival_order",
    "estimate_job_duration",
    "merge_dependencies",
    "queue_batches",
    "queue_one_at_a_time",
    "round_robin",
]

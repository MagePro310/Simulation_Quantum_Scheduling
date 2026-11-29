"""Common helper functions for quantum scheduling algorithms."""

from __future__ import annotations

from source.models.job import JobInfo, SchedulerJobInfo
from source.utils.timing import estimate_job_duration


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
        previous[machine] = job.job_information
        order[machine] = job.dispatch_order + 1


__all__ = ["estimate_job_duration", "merge_dependencies", "queue_one_at_a_time"]

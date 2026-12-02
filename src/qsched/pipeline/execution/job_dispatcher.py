"""Job dispatcher: queue management, DAG dependency checking, and candidate selection.

Handles candidate selection for quantum machines using configurable dispatching strategies:
- 'strict': Preserves strict Head-of-Line ordering. If the leading job cannot run, stops immediately.
- 'backfill': Skips blocked or oversized leading jobs to fit smaller queued jobs into remaining capacity.
"""

from qsched.core.job import ExecutionResult, JobInfo, JobStatus, SchedulerJobInfo


class JobDispatcher:
    """Manage queue candidate selection and dependency failure cascading."""

    @classmethod
    def select_jobs(
        cls,
        now: float,
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
        queue: list[str],
        active: list[str],
        capacity: int,
        policy: str,
    ) -> list[str]:
        """Select jobs from machine queue that can run at current simulation time.

        Args:
            now: Current simulation timestamp.
            scheduler_job: Dictionary of scheduled job information.
            results: Dictionary of current execution results.
            queue: List of job IDs waiting in machine queue (mutated by removing selected jobs).
            active: List of currently running job IDs on the machine.
            capacity: Physical qubit capacity of the target machine.
            policy: Queue dispatch policy ('strict' vs 'backfill').

        Returns:
            List of job IDs to run in the next batch.
        """
        policy_name = (policy or "strict").lower()
        active_jobs = [name for name in active if results[name].status == JobStatus.RUNNING]
        used_qubits = sum(scheduler_job[name].job_info.require_circuit().num_qubits for name in active_jobs)

        return cls._select(
            now, scheduler_job, results, queue, active_jobs, used_qubits, capacity,
            stop_at_blocked=policy_name != "backfill",
            names_by_info=cls._names_by_info(scheduler_job),
        )

    @classmethod
    def _select(
        cls,
        now: float,
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
        queue: list[str],
        active_jobs: list[str],
        used_qubits: int,
        capacity: int,
        *,
        stop_at_blocked: bool,
        names_by_info: dict[int, list[str]],
    ) -> list[str]:
        """Walk the queue in order, adding each ready job that fits the free qubits.

        A job that is not ready yet or does not fit either ends the scan
        (`stop_at_blocked`, strict FIFO: no job overtakes the head of the queue) or is
        skipped so smaller ready jobs behind it can fill the machine (backfill).
        Jobs that are no longer PENDING are dropped from the queue.
        """
        to_remove = set()
        for job_name in queue:
            if results[job_name].status != JobStatus.PENDING:
                to_remove.add(job_name)
                continue

            if not cls._is_job_ready(now, job_name, scheduler_job, results, names_by_info):
                if stop_at_blocked:
                    break
                continue

            qubits_needed = scheduler_job[job_name].job_info.require_circuit().num_qubits
            if used_qubits + qubits_needed > capacity:
                if stop_at_blocked:
                    break
                continue

            active_jobs.append(job_name)
            used_qubits += qubits_needed
            to_remove.add(job_name)

        if to_remove:
            queue[:] = [name for name in queue if name not in to_remove]

        return active_jobs

    @staticmethod
    def _names_by_info(scheduler_job: dict[str, SchedulerJobInfo]) -> dict[int, list[str]]:
        """Schedule entries by the identity of their JobInfo.

        Dependencies are JobInfo objects, matched to schedule entries by identity;
        this index turns each match into a lookup instead of a scan of the schedule.
        """
        index: dict[int, list[str]] = {}
        for name, job in scheduler_job.items():
            index.setdefault(id(job.job_info), []).append(name)
        return index

    @staticmethod
    def _dependency_names(
        dependencies: list[JobInfo | None], names_by_info: dict[int, list[str]]
    ) -> list[str]:
        """Names of the schedule entries these dependencies refer to (shot shards expanded).

        A dependency that matches no entry is skipped, as before.
        """
        return [
            name
            for dep_info in JobDispatcher._expand_dependencies(dependencies)
            if dep_info is not None
            for name in names_by_info.get(id(dep_info), ())
        ]

    @staticmethod
    def _expand_dependencies(dependencies: list[JobInfo | None]) -> list[JobInfo | None]:
        """Replace each dependency that was split into shot shards by its shards.

        A split job is not in the schedule itself, so a dependency on it would match
        nothing and be skipped silently; its shards are what actually run.
        """
        expanded: list[JobInfo | None] = []
        for dep_info in dependencies:
            shards = getattr(dep_info, "shot_shards", None)
            expanded.extend(shards.values() if shards else [dep_info])
        return expanded

    @staticmethod
    def _is_job_ready(
        now: float,
        job_name: str,
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
        names_by_info: dict[int, list[str]],
    ) -> bool:
        """Check whether a job satisfies both arrival time and DAG dependency constraints."""
        info = scheduler_job[job_name].job_info

        # 1. Arrival time constraint
        if now < (info.arrival_time or 0):
            return False

        # 2. DAG dependencies constraint (all parents must be SUCCEEDED)
        dependencies = scheduler_job[job_name].depends_on or []
        return all(
            results[dep_name].status == JobStatus.SUCCEEDED
            for dep_name in JobDispatcher._dependency_names(dependencies, names_by_info)
        )

    @staticmethod
    def block_failed_dependents(
        scheduler_job: dict[str, SchedulerJobInfo],
        results: dict[str, ExecutionResult],
    ) -> None:
        """Mark jobs as BLOCKED if their dependencies failed or were blocked.

        Cascades recursively through the dependency DAG until no further status changes occur.
        """
        names_by_info = JobDispatcher._names_by_info(scheduler_job)
        dependency_names = {
            job_name: JobDispatcher._dependency_names(job.depends_on, names_by_info)
            for job_name, job in scheduler_job.items()
            if job.depends_on
        }
        while True:
            changed = False
            for job_name, dep_names in dependency_names.items():
                if results[job_name].status != JobStatus.PENDING:
                    continue

                failed_deps = [
                    dep_name
                    for dep_name in dep_names
                    if results[dep_name].status in {JobStatus.FAILED, JobStatus.BLOCKED}
                ]

                if failed_deps:
                    results[job_name].status = JobStatus.BLOCKED
                    results[job_name].error_reason = f"Dependencies failed: {failed_deps}"
                    changed = True

            if not changed:
                break

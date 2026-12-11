"""Phase 3 of the pipeline: run a schedule on a virtual clock (discrete-event simulation).

The main loop in `ExecutionPhase.execute` repeats, until every job has a final status:

    1. finish the batches whose end time has come  (counts, shot merge, cut reconstruction)
    2. block the jobs whose dependencies failed
    3. start a batch on each idle machine           (jobs from its queue that fit together)
    4. jump the clock to the next batch end or job arrival

Time is virtual: a batch lasts as long as its transpiled circuit's shots would take on
the device, while the circuits themselves are simulated on Aer when the batch starts.
The engine makes no scheduling decision of its own: each job keeps the machine, order
and dependencies the algorithm gave it.
"""

import heapq
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from qsched.core.execution import BatchCompletion, PreparedBatch
from qsched.core.job import DEFAULT_SHOTS, ExecutionResult, JobInfo, JobStatus, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ExecutionSummary, ResultOfSchedule
from qsched.log import get_logger
from qsched.paths import CHARTS_DIR
from qsched.pipeline.execution.batch_executor import BatchExecutor
from qsched.pipeline.execution.interfaces import (
    DefaultLayoutStrategy,
    JobDispatcherProtocol,
    LayoutStrategy,
    TimelineReporterProtocol,
)
from qsched.pipeline.execution.job_dispatcher import JobDispatcher
from qsched.pipeline.execution.metrics_calculator import MetricsCalculator
from qsched.pipeline.execution.reconstruction_handler import ReconstructionHandler
from qsched.pipeline.execution.timeline_reporter import ConsoleTimelineReporter

logger = get_logger(__name__)

# Shapes the loop passes around
Schedule = dict[str, SchedulerJobInfo]   # job name -> the algorithm's decisions
Results = dict[str, ExecutionResult]     # job name -> outcome so far
Machines = dict[str, MachineCharacteristic]
Events = list[tuple[float, int, BatchCompletion]]  # min-heap of (end time, batch id, completion)


@dataclass
class MachineState:
    """What one machine is doing at the current virtual time."""

    queue: list[str]  # Jobs assigned to it, in dispatch order
    active: list[str] = field(default_factory=list)  # Jobs in the running batch
    busy: bool = False  # A batch is running
    prepared: PreparedBatch | None = None  # Last compiled batch, reused when the same jobs run again


class ExecutionPhase:
    """Runs a schedule to completion; every component can be swapped (see interfaces.py)."""

    def __init__(
        self,
        dispatcher: JobDispatcherProtocol | None = None,
        batch_executor: BatchExecutor | None = None,
        layout_strategy: LayoutStrategy | None = None,
        reconstruction_handler: ReconstructionHandler | None = None,
        reporter: TimelineReporterProtocol | None = None,
    ):
        """Initialize the execution phase with pluggable strategies or standard defaults.

        Args:
            dispatcher: Custom job dispatching strategy (defaults to JobDispatcher).
            batch_executor: Custom batch execution coordinator.
            layout_strategy: Custom physical layout assignment strategy (defaults to Qiskit native).
            reconstruction_handler: Custom circuit reconstruction handler.
            reporter: Presentation logger (defaults to ConsoleTimelineReporter).
        """
        self.reporter = reporter or ConsoleTimelineReporter()
        self.job_dispatcher = dispatcher or JobDispatcher()
        self.layout_strategy = layout_strategy or DefaultLayoutStrategy()
        self.batch_executor = batch_executor or BatchExecutor(
            layout_strategy=self.layout_strategy,
            reporter=self.reporter,
        )
        self.reconstruction_handler = reconstruction_handler or ReconstructionHandler()

        self.execution_summary = ExecutionSummary()

    def execute(
        self,
        machines: dict[str, MachineCharacteristic],
        scheduler_job: dict[str, SchedulerJobInfo],
        *,
        queue_policy: str = "strict",
        seed: int = 0,
        gantt_output_path: str | None = None,
        draw_gantt: bool = True,
        capture_result_schedule: ResultOfSchedule | None = None,
        rejected_jobs: dict[str, tuple[JobInfo, str]] | None = None,
    ) -> dict[str, ExecutionResult]:
        """Simulate the schedule and return one result per job (plus cut parents and merged shards).

        `rejected_jobs` (name -> (JobInfo, reason)) are submitted jobs the schedule phase
        refused; each gets a FAILED result, so totals still add up to the submitted jobs.
        `draw_gantt=False` skips the Gantt chart (`gantt_output_path` is then ignored).
        """
        machine_states = self._initialize_machines(machines, scheduler_job)
        results = self._initialize_results(scheduler_job)
        results.update(self._rejected_results(rejected_jobs or {}))
        events: Events = []  # batches running, by end time
        now = 0.0
        queue_policy = queue_policy.lower()
        self.reporter.print_start()

        while self._has_unfinished_jobs(results):
            # 1. Batches that ended by `now` hand their counts to their jobs
            self._complete_finished_batches(now, events, machine_states, results, seed)

            # 2. Jobs whose dependencies failed can never run
            self.job_dispatcher.block_failed_dependents(scheduler_job, results)
            self.reporter.print_timeline_status(now, results, machine_states)

            # 3. Idle machines start their next batch; a batch that fails to run
            #    marks its jobs FAILED, and the loop starts over at the same time
            failed = self._dispatch_and_execute(
                now, machines, scheduler_job, results, machine_states, events, queue_policy, seed
            )
            if failed:
                continue
            if self._all_jobs_done(results):
                break

            # 4. Nothing more can start now: jump to the next batch end or job arrival
            now = self._next_event_time(now, events, scheduler_job, results, queue_policy)

        # Jobs whose shards or subcircuits did not all succeed still need a result of their own.
        # Shards first: a sharded subcircuit needs its result before its cut parent is finalized.
        self.reconstruction_handler.finalize_unmerged_shards(results)
        self.reconstruction_handler.finalize_unreconstructed_parents(results)

        # Metrics, capture and Gantt chart
        MetricsCalculator.calculate_metrics(self.execution_summary, results, machines, now)
        self.execution_summary.rejected_jobs = len(rejected_jobs or {})
        if capture_result_schedule:
            capture_result_schedule.execution_summary = self.execution_summary
            capture_result_schedule.queue_policy = queue_policy
            capture_result_schedule.seed = seed
        MetricsCalculator.print_summary(self.execution_summary)

        if draw_gantt:
            self._generate_gantt_safely(capture_result_schedule, gantt_output_path, results, machines)
        return results

    def _dispatch_and_execute(
        self, now: float, machines: Machines, scheduler_job: Schedule, results: Results,
        machine_states: dict[str, MachineState], events: Events, queue_policy: str, seed: int,
    ) -> bool:
        """Dispatch ready jobs and execute batches on available machines."""
        for machine_name, state in machine_states.items():
            if state.busy:
                continue

            state.active = self.job_dispatcher.select_jobs(
                now, scheduler_job, results, state.queue, state.active,
                machines[machine_name].capacity, queue_policy
            )
            if not state.active:
                continue

            state.busy = True
            batch_id = len(self.execution_summary.batches) + 1
            batch_record, job_counts, error, prepared_batch = self.batch_executor.execute_batch(
                now, machines[machine_name], state.active, scheduler_job, results,
                state.prepared, seed, batch_id
            )
            state.prepared = prepared_batch
            self.execution_summary.batches.append(batch_record)

            if error:
                batch_record.status = JobStatus.FAILED
                batch_record.error_reason = error
                for job_name in state.active:
                    results[job_name].status = JobStatus.FAILED
                    results[job_name].error_reason = error
                state.active = []
                state.prepared = None
                state.busy = False
                return True

            heapq.heappush(events, (batch_record.end_time, batch_id, BatchCompletion(batch_record, job_counts, error)))

        return False

    def _complete_finished_batches(
        self, now: float, events: Events, machine_states: dict[str, MachineState], results: Results, seed: int
    ) -> None:
        """Hand every batch that ended by `now` to the reconstruction handler and free its machine.

        The handler stores each job's counts, merges finished shot shards and
        reconstructs cut parents whose subcircuits are all done.
        """
        reported: set[str] = set()
        while events and events[0][0] <= now:
            _, _, completion = heapq.heappop(events)
            state = machine_states[completion.batch_record.machine_name]

            completion.batch_record.status = JobStatus.FAILED if completion.error else JobStatus.SUCCEEDED
            completion.batch_record.error_reason = completion.error

            state.active = self.reconstruction_handler.update_job_results(completion, results, seed=seed)
            state.busy = False
            self._report_completions(completion.batch_record.job_ids, results, reported)

    def _report_completions(self, job_ids: Iterable[str], results: Results, reported: set[str]) -> None:
        """Print a timeline line for each job of these batches that succeeded.

        A shard is reported as its merged job (once, however many shards end together).
        Cut subcircuits are not reported.
        """
        for job_name in job_ids:
            if results[job_name].status != JobStatus.SUCCEEDED:
                continue
            info = results[job_name].job_info
            report_name = job_name  # a shard is reported under its merged job's name
            shot_parent = info.shot_parent
            if shot_parent is not None:
                report_name = shot_parent.require_name()
                if report_name not in results or report_name in reported:
                    continue
                info = shot_parent
            if info.parent_job is not None:
                continue
            reported.add(report_name)
            result = results[report_name]
            self.reporter.print_completion(report_name, result.execution_time or 0.0, result.fidelity)

    # ========== Initialization ==========

    @staticmethod
    def _validate_shot_shards(scheduler_job: Schedule) -> None:
        """Require that a split job is replaced by all of its shards and never runs itself."""
        for job_name, job in scheduler_job.items():
            info = job.job_info
            if info.shot_shards:
                raise ValueError(
                    f"Job {job_name!r} was split into shot shards; return its shards "
                    f"{sorted(info.shot_shards)} instead of the job itself."
                )
            shot_parent = info.shot_parent
            if shot_parent is not None:
                missing = sorted(set(shot_parent.shot_shards or {}) - set(scheduler_job))
                if missing:
                    raise ValueError(
                        f"Shot shards {missing} of job {shot_parent.job_name!r} are missing from the schedule."
                    )

    def _initialize_machines(self, machines: Machines, scheduler_job: Schedule) -> dict[str, MachineState]:
        """Create machine states with job queues sorted by dispatch order."""
        self._validate_shot_shards(scheduler_job)
        queues: dict[str, list[str]] = {name: [] for name in machines}
        for job_name, job in scheduler_job.items():
            if job.assigned_machine in queues:
                queues[job.assigned_machine].append(job_name)

        for queue in queues.values():
            queue.sort(key=lambda name: scheduler_job[name].dispatch_order or 0)

        return {name: MachineState(queue) for name, queue in queues.items()}

    def _initialize_results(self, scheduler_job: Schedule) -> Results:
        """Create initial execution results for all scheduled jobs."""
        return {
            name: ExecutionResult(
                job_info=job.job_info,
                assigned_machine=job.assigned_machine,
                distribution_no_noise={},
                distribution_with_noise={},
                execution_time=0.0,
                requested_shots=job.job_info.shots or DEFAULT_SHOTS,
            )
            for name, job in scheduler_job.items()
        }

    @staticmethod
    def _rejected_results(rejected_jobs: dict[str, tuple[JobInfo, str]]) -> Results:
        """A FAILED result for each job the schedule phase could not cut within budget."""
        return {
            name: ExecutionResult(
                job_info=job_info,
                assigned_machine=None,
                distribution_no_noise={},
                distribution_with_noise={},
                execution_time=0.0,
                requested_shots=job_info.shots or DEFAULT_SHOTS,
                status=JobStatus.FAILED,
                error_reason=reason,
            )
            for name, (job_info, reason) in rejected_jobs.items()
        }

    # ========== Timeline & Progress ==========

    def _next_event_time(
        self, now: float, events: Events, scheduler_job: Schedule, results: Results, queue_policy: str
    ) -> float:
        """Calculate next event time from completed batches or pending job arrivals."""
        next_times = [timestamp for timestamp, _, _ in events]
        next_times.extend(
            job.job_info.arrival_time
            for name, job in scheduler_job.items()
            if results[name].status == JobStatus.PENDING
            and job.job_info.arrival_time
            and job.job_info.arrival_time > now
        )

        if not next_times:
            raise RuntimeError(
                f"Cannot make progress with queue_policy={queue_policy!r}: "
                f"{[name for name, r in results.items() if r.status in {'PENDING', 'RUNNING'}]}"
            )

        earliest = min(next_times)
        return max(t for t in next_times if t - earliest <= 4 * max(math.ulp(earliest), math.ulp(t)))

    def _has_unfinished_jobs(self, results: Results) -> bool:
        """Check if any jobs are pending or running."""
        return any(r.status in {JobStatus.PENDING, JobStatus.RUNNING} for r in results.values())

    def _all_jobs_done(self, results: Results) -> bool:
        """Check if all jobs are in a terminal state."""
        return all(r.status in {JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.BLOCKED} for r in results.values())

    def _generate_gantt_safely(
        self, capture_result_schedule: ResultOfSchedule | None, gantt_output_path: str | Path | None,
        results: Results, machines: Machines,
    ) -> None:
        """Generate Gantt chart visualization safely without interrupting execution flow."""
        algo_name = (capture_result_schedule.algorithm or "Schedule") if capture_result_schedule else "Schedule"
        if not gantt_output_path:
            gantt_output_path = CHARTS_DIR / f"{algo_name}_gantt.png"

        try:
            from qsched.analysis.gantt_chart import GanttChart
            gantt = GanttChart(title=f"{algo_name} Schedule Gantt Chart")
            gantt.display(results, machines, output_path=gantt_output_path, execution_summary=self.execution_summary)
        except Exception as err:
            logger.warning("Failed to generate Gantt chart: %s", err)

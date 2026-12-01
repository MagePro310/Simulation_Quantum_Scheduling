"""Phase 2 of the pipeline: decide where and in which order every circuit runs.

    1. PreSchedulePhase cuts every circuit wider than the largest machine (mandatory cut).
    2. The algorithm's optional prepare(machines) runs, untimed (setup_time).
    3. The algorithm's execute(jobs, machines) runs, timed (schedule_latency).
    4. What happened is recorded in the ResultOfSchedule capture.

No circuit is simulated here. Time spent generating cut subexperiments, by PreSchedule or
by the algorithm, is reported as cutting_time and left out of the algorithm's latency.
"""

from __future__ import annotations

import contextlib
import io
import time

from qsched.algorithms.registry import SchedulingAlgorithm
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ResultOfSchedule
from qsched.log import get_logger
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import (
    DEFAULT_MAX_SUBEXPERIMENTS,
    SchedulingCutterHelper,
)
from qsched.pipeline.schedule.pre_schedule import PreSchedulePhase

logger = get_logger(__name__)


class SchedulePhase:
    """Run the mandatory cuts and then the scheduling algorithm on one workload."""

    def __init__(
        self,
        algorithm: SchedulingAlgorithm | None = None,
        exceed_cutting_policy: str = "greedy",
        max_subexperiments: int | None = DEFAULT_MAX_SUBEXPERIMENTS,
        cut_type: str = "gate",
    ):
        self.algorithm = algorithm
        self.exceed_cutting_policy = exceed_cutting_policy.lower()
        self.max_subexperiments = max_subexperiments
        self.cut_type = cut_type.lower()
        self.pre_phase = PreSchedulePhase(exceed_cutting_policy=self.exceed_cutting_policy)

    @property
    def rejected(self) -> dict[str, tuple[JobInfo, str]]:
        """Oversized jobs refused because no cut fits the budget: name -> (job, reason)."""
        return self.pre_phase.rejected

    def set_exceed_cutting_policy(self, policy: str) -> None:
        """Set mandatory cutting policy for oversized circuits: 'greedy' or 'half'."""
        self.exceed_cutting_policy = policy.lower()
        self.pre_phase.set_exceed_cutting_policy(self.exceed_cutting_policy)

    def execute(
        self,
        origin_job_info: dict[str, JobInfo],
        machines: dict[str, MachineCharacteristic],
        capture_result_schedule: ResultOfSchedule,
    ) -> dict[str, SchedulerJobInfo]:
        """Return the schedule: every job to run, with its machine, order and dependencies.

        The returned dict is the algorithm's, so it may hold cut subcircuits or shot
        shards in place of the submitted jobs.
        """
        # The cut budget and cut type apply to every cut made inside this block
        with SchedulingCutterHelper.session(
            max_subexperiments=self.max_subexperiments,
            cut_type=self.cut_type,
        ) as cut_session:
            # 1. Mandatory cuts: afterwards every job fits at least one machine
            scheduler_job = self.pre_phase.execute(origin_job_info, machines)
            pre_cut_time = cut_session.generation_seconds

            # 2. Algorithm setup (loading trained models), outside the latency clock
            logger.info(f"Executing scheduling algorithm: {type(self.algorithm).__name__}")
            capture_result_schedule.setup_time = self._prepare_algorithm(machines)

            # 3. The algorithm's decisions, timed
            cut_session.generation_seconds = 0.0
            scheduler_job, elapsed = self._run_algorithm(scheduler_job, machines)
            algorithm_cut_time = cut_session.generation_seconds

        # 4. Record latency, cutting time and what kind of schedule the algorithm made
        self._capture(
            capture_result_schedule,
            scheduler_job=scheduler_job,
            machines=machines,
            elapsed=elapsed,
            algorithm_cut_time=algorithm_cut_time,
            pre_cut_time=pre_cut_time,
        )
        return scheduler_job

    def _prepare_algorithm(self, machines: dict[str, MachineCharacteristic]) -> float:
        """Call the algorithm's prepare(machines), if it has one; return the seconds it took."""
        prepare = getattr(self.algorithm, "prepare", None)
        if not callable(prepare):
            return 0.0
        started = time.perf_counter()
        prepare(machines)
        return time.perf_counter() - started

    def _run_algorithm(
        self, scheduler_job: dict[str, SchedulerJobInfo], machines: dict[str, MachineCharacteristic]
    ) -> tuple[dict[str, SchedulerJobInfo], float]:
        """Run the algorithm and return (its schedule, wall seconds).

        Its console output is held back until the clock stops, so printing does not
        count towards the latency. Without an algorithm the jobs pass through unchanged.
        """
        held_output = io.StringIO()
        with contextlib.redirect_stdout(held_output):
            start_time = time.perf_counter()
            if self.algorithm is not None:
                scheduler_job = self.algorithm.execute(scheduler_job, machines)
            elapsed = time.perf_counter() - start_time
        print(held_output.getvalue(), end="")  # noqa: T201 - replays the algorithm's own output
        return scheduler_job, elapsed

    def _capture(
        self,
        capture_result_schedule: ResultOfSchedule,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
        elapsed: float,
        algorithm_cut_time: float = 0.0,
        pre_cut_time: float = 0.0,
    ) -> None:
        """Write the scheduling metadata of this run into the capture."""
        capture = capture_result_schedule
        capture.name_schedule = (
            self.algorithm.__class__.__name__ if self.algorithm is not None else "DefaultAlgorithm"
        )
        # Latency is the algorithm's decision time. Generating subexperiments is the same
        # mechanical work whoever asks for it (PreSchedule or an algorithm), so it is
        # reported separately as cutting_time, which includes PreSchedule's cuts.
        capture.schedule_latency = max(elapsed - algorithm_cut_time, 0.0)
        capture.cutting_time = pre_cut_time + algorithm_cut_time
        capture.exceed_cutting_policy = self.exceed_cutting_policy
        capture.rejected_jobs = {name: reason for name, (_, reason) in self.rejected.items()}

        max_capacity = SchedulingCutterHelper.get_max_capacity(machines)
        has_optional_cut, has_shot_distribution = _detect_cuts_and_shards(scheduler_job, max_capacity)
        capture.optional_cutting = has_optional_cut
        capture.shot_distribution = has_shot_distribution

        algo_policy = getattr(self.algorithm, "cutting_policy", None) or getattr(
            self.algorithm, "optional_cutting_policy", None
        )
        if has_optional_cut and not algo_policy:
            capture.optional_cutting_policy = "algorithm_defined"
        else:
            capture.optional_cutting_policy = algo_policy


def _detect_cuts_and_shards(
    scheduler_job: dict[str, SchedulerJobInfo], max_capacity: int
) -> tuple[bool, bool]:
    """Return (the algorithm cut a circuit that would have fit, it split shots).

    A subcircuit whose parent fits the largest machine comes from an optional cut (the
    algorithm's choice); a parent wider than every machine was cut by PreSchedule.
    """
    has_optional_cut = False
    has_shot_distribution = False
    for s_job in scheduler_job.values():
        info = s_job.job_info
        # A shot shard stands for its logical job, which may be a cut subcircuit
        if info.shot_parent is not None:
            has_shot_distribution = True
            info = info.shot_parent
        parent = info.parent_job
        if parent is not None and parent.width <= max_capacity:
            has_optional_cut = True
    return has_optional_cut, has_shot_distribution

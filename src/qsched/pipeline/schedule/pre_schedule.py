"""Mandatory cutting: make every circuit fit the largest machine before the algorithm runs.

A circuit wider than every machine can't run anywhere, so it is cut whatever the
algorithm. The piece sizes come from `exceed_cutting_policy`:

    greedy   as many full-capacity pieces as possible   (12 qubits, capacity 5 -> [5, 5, 2])
    half     equal-sized pieces                         (12 qubits, capacity 5 -> [4, 4, 4])

A circuit whose cheapest cut needs more subexperiments than the budget is rejected
(`self.rejected`) and gets a FAILED result in the execution phase. Cuts an algorithm
makes on its own (optional cuts) happen later, inside the algorithm.
"""

from typing import Any

from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.log import get_logger
from qsched.pipeline.schedule.cutting.cut_placement import CutBudgetExceeded
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper

logger = get_logger(__name__)


class PreSchedulePhase:
    """Cut every circuit wider than the largest machine; wrap the rest unchanged."""

    def __init__(self, exceed_cutting_policy: str = "greedy"):
        """Args:
            exceed_cutting_policy: How to size the pieces of an oversized circuit ('greedy' or 'half').
        """
        self.exceed_cutting_policy = exceed_cutting_policy.lower()
        # Oversized jobs whose cheapest cut exceeds the budget: name -> (job, reason)
        self.rejected: dict[str, tuple[JobInfo, str]] = {}

    def set_exceed_cutting_policy(self, policy: str) -> None:
        """Set mandatory cutting policy for oversized circuits: 'greedy' or 'half'."""
        self.exceed_cutting_policy = policy.lower()

    def execute(
        self,
        origin_job_info: dict[str, JobInfo],
        machines: dict[str, Any] | None = None,
    ) -> dict[str, SchedulerJobInfo]:
        """Return the jobs the algorithm receives, each no wider than the largest machine."""
        max_capacity = SchedulingCutterHelper.get_max_capacity(machines)
        return self.execute_mandatory_cut(origin_job_info, max_capacity)

    def execute_mandatory_cut(
        self,
        origin_job_info: dict[str, JobInfo],
        max_capacity: int,
    ) -> dict[str, SchedulerJobInfo]:
        """Replace each oversized job by its subcircuits; keep every other job whole.

        An oversized job that can't be cut within the subexperiment budget can't run
        anywhere; it goes to `self.rejected` instead of the returned schedule.
        """
        scheduler_job: dict[str, SchedulerJobInfo] = {}
        self.rejected = {}

        for job_name, job_info in origin_job_info.items():
            if not self._is_oversized(job_info, max_capacity):
                scheduler_job[job_name] = self._wrap_uncut_job(job_info)
                continue

            cluster_sizes = SchedulingCutterHelper.calculate_cluster_sizes(
                num_qubits=job_info.width,
                target_qubits=max_capacity,
                mode=self.exceed_cutting_policy,
            )
            try:
                # Gate cuts into cluster_sizes, or (scheduling.cut_type wire/auto) any
                # cut whose subcircuits fit max_capacity
                sub_jobs = SchedulingCutterHelper.cut_to_fit(job_info, max_capacity, cluster_sizes=cluster_sizes)
            except CutBudgetExceeded as reason:
                logger.warning(f"  -> Rejected: {reason}")
                self.rejected[job_name] = (job_info, f"uncuttable: {reason}")
                continue
            scheduler_job.update(sub_jobs)

        self._verify_capacity_invariant(scheduler_job, max_capacity)
        return scheduler_job

    @staticmethod
    def _is_oversized(job_info: JobInfo, max_capacity: int) -> bool:
        """Whether the job is wider than the largest machine (never, without machines)."""
        return max_capacity > 0 and job_info.width > max_capacity

    @staticmethod
    def _wrap_uncut_job(job_info: JobInfo) -> SchedulerJobInfo:
        """Wrap a job that fits as-is; the algorithm fills in machine and order."""
        return SchedulerJobInfo(job_info=job_info)

    @staticmethod
    def _verify_capacity_invariant(
        scheduler_jobs: dict[str, SchedulerJobInfo],
        max_capacity: int,
    ) -> None:
        """Raise if any job is still wider than the largest machine."""
        if max_capacity <= 0:
            return
        for name, job in scheduler_jobs.items():
            qubits = job.job_info.width
            if qubits > max_capacity:
                raise ValueError(
                    f"Invariant violated: job '{name}' has {qubits} qubits, "
                    f"exceeding max capacity {max_capacity}."
                )

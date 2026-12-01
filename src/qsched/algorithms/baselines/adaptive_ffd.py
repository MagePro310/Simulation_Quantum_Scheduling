"""Adaptive First Fit Decreasing (Adaptive_FFD).

Implements on-the-fly, slack-driven circuit cutting:
- Circuits are kept uncut whenever they fit naturally into open bins.
- When a circuit cannot fit into existing open bins, but an open bin has available slack,
  the algorithm dynamically cuts the circuit into [slack, remainder] to pack the bin to 100%.
- A cut is made only if `SchedulingCutterHelper.estimate_cut` finds it within the
  subexperiment budget and its sampling overhead is at most `max_overhead_threshold`.
"""

from qsched.algorithms.baselines.ffd import FFD, FFDBin, close_if_full, first_fit
from qsched.algorithms.registry import register_algorithm
from qsched.core.job import SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper


@register_algorithm("Adaptive_FFD")
class Adaptive_FFD(FFD):
    """Adaptive First Fit Decreasing: On-the-fly slack-driven circuit cutting.

    Unlike FFD_v2 which cuts all circuits upfront (pre-sort), Adaptive_FFD schedules
    circuits uncut whenever they fit. Only when a circuit cannot fit into existing open bins
    and there is available slack in an active bin, it adaptively cuts the circuit into
    [slack, remainder] to fill the machine capacity 100% without leaving wasted gaps.
    """

    def __init__(self, max_overhead_threshold: float = 81.0, **kwargs):
        super().__init__(**kwargs)
        self.max_overhead_threshold = max_overhead_threshold

    def execute(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> dict[str, SchedulerJobInfo]:
        """Execute Adaptive_FFD: on-the-fly slack-driven cutting and bin packing."""
        if not scheduler_job:
            return scheduler_job

        print("\n" + "=" * 65)
        print("  [Adaptive_FFD] On-The-Fly Slack-Driven Cutting & Bin Packing")
        print("=" * 65)

        # 1. Pack with dynamic on-the-fly cutting
        packed_bins, updated_jobs = self.adaptive_pack(scheduler_job, machines)

        # 2. Order bins by execution start time
        bins_in_execution_order = self._order_bins_by_start_time(
            packed_bins, updated_jobs, machines
        )

        # 3. Assign jobs, machines, and dispatch order
        self._assign_jobs(bins_in_execution_order, machines)

        return updated_jobs

    def adaptive_pack(
        self,
        scheduler_job: dict[str, SchedulerJobInfo],
        machines: dict[str, MachineCharacteristic],
    ) -> tuple[list[FFDBin], dict[str, SchedulerJobInfo]]:
        """Pack jobs like FFD, cutting a job only to fill an open bin's leftover qubits.

        Each job, widest first, is placed by the first rule that applies:
            1. it fits an open bin            -> place it whole (plain FFD)
            2. it can be cut to fill a slack  -> the [slack] piece goes into that bin,
                                                 the [remainder] piece returns to the queue
            3. otherwise                      -> open a new round of bins and place it whole

        Returns (bins, jobs): the jobs dict has each cut parent replaced by its subcircuits.
        """
        current_jobs: dict[str, SchedulerJobInfo] = dict(scheduler_job)

        def get_qubits(job_name: str) -> int:
            job_info = current_jobs[job_name].job_info
            if job_info.num_qubits is not None:
                return job_info.num_qubits
            return getattr(job_info.circuit, "num_qubits", 0)

        pending_jobs: list[str] = sorted(current_jobs, key=get_qubits, reverse=True)
        round_index = 0
        open_bins = self._create_round_bins(machines, round_index)
        full_bins: list[FFDBin] = []

        while pending_jobs:
            job_name = pending_jobs.pop(0)
            s_job = current_jobs[job_name]
            required_qubits = get_qubits(job_name)

            # 1. Fits an open bin as-is: place it without cutting
            selected_bin = first_fit(open_bins, required_qubits)
            if selected_bin is not None:
                selected_bin.add(job_name, s_job, required_qubits)
                close_if_full(selected_bin, open_bins, full_bins)
                continue

            # 2. Cut it into [slack, remainder] to fill the open bin with the most slack
            slack_bin = self._slack_bin_worth_cutting_for(s_job, required_qubits, open_bins)
            if slack_bin is not None:
                slack = slack_bin.remaining_qubits
                cluster_sizes = [slack, required_qubits - slack]
                print(
                    f"  [Adaptive_FFD] On-the-fly cutting {job_name} ({required_qubits}q) -> "
                    f"{cluster_sizes} to fill slack in {slack_bin.machine_name}..."
                )
                sub_jobs = SchedulingCutterHelper.cut_job(s_job, cluster_sizes=cluster_sizes)
                del current_jobs[job_name]
                current_jobs.update(sub_jobs)

                piece_names = list(sub_jobs)
                slack_piece, remainder_piece = piece_names[0], piece_names[1]
                slack_bin.add(slack_piece, sub_jobs[slack_piece], slack)
                close_if_full(slack_bin, open_bins, full_bins)

                # The remainder waits its turn again, in width order
                pending_jobs.append(remainder_piece)
                pending_jobs.sort(key=get_qubits, reverse=True)
                continue

            # 3. Neither: open a new round of bins
            round_index += 1
            new_bins = self._create_round_bins(machines, round_index)
            open_bins.extend(new_bins)
            selected_bin = first_fit(new_bins, required_qubits)
            if selected_bin is None:
                raise ValueError(f"Job {job_name} ({required_qubits} qubits) cannot fit in any machine.")
            selected_bin.add(job_name, s_job, required_qubits)
            close_if_full(selected_bin, open_bins, full_bins)

        return full_bins + open_bins, current_jobs

    def _slack_bin_worth_cutting_for(
        self, s_job: SchedulerJobInfo, required_qubits: int, open_bins: list[FFDBin]
    ) -> FFDBin | None:
        """The open bin to fill by cutting this job, or None if no cut is worth it.

        Candidates are bins with some free qubits, but fewer than the job needs; the one
        with the most slack is chosen (the first of equals). The cut must stay within the
        subexperiment budget and the overhead threshold.
        """
        if not SchedulingCutterHelper.can_cut(s_job, min_qubits=2):
            return None
        candidates = [b for b in open_bins if 0 < b.remaining_qubits < required_qubits]
        if not candidates:
            return None
        best = max(candidates, key=lambda b: b.remaining_qubits)
        slack = best.remaining_qubits
        plan = SchedulingCutterHelper.estimate_cut(s_job, [slack, required_qubits - slack])
        if SchedulingCutterHelper.within_budget(plan) and plan.overhead <= self.max_overhead_threshold:
            return best
        return None

"""Reconstruction handler: update job results, merge shot shards, and reconstruct cut circuits."""

from typing import TYPE_CHECKING, cast

from qiskit.exceptions import QiskitError

from qsched.core.execution import BatchCompletion
from qsched.core.job import DEFAULT_SHOTS, ExecutionResult, JobInfo, JobStatus
from qsched.log import get_logger
from qsched.pipeline.execution.circuit_reconstructor import CircuitReconstructor
from qsched.pipeline.execution.shot_merger import (
    SHOT_MERGE_MACHINE,
    build_logical_result,
    merge_counts,
    merge_primitive_results,
    merged_busy_time,
    shard_results_of,
)
from qsched.utils.fidelity import (
    compute_hellinger_fidelity,
    compute_total_variation_distance,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from qsched.pipeline.schedule.cutting.cutter_pipeline import CuttingContext

# assigned_machine of a cut parent's result: it ran on no machine of its own
CUT_RECONSTRUCTION_MACHINE = "cut_reconstruction"


def _leaf_results(child_results: list[ExecutionResult], results: dict[str, ExecutionResult]) -> list[ExecutionResult]:
    """Replace each child that was split into shot shards by its shards' results.

    Busy time is measured on what actually ran, so a subcircuit whose shards ran
    with a gap between them does not count the gap as busy time.
    """
    leaves: list[ExecutionResult] = []
    for result in child_results:
        shards = shard_results_of(result.job_info, results) if result.job_info and result.job_info.shot_shards else []
        leaves.extend(shards or [result])
    return leaves


class ReconstructionHandler:
    """Handle batch result updating, shot shard merging, fidelity, and parent job reconstruction."""

    def update_job_results(
        self,
        completion: BatchCompletion,
        results: dict[str, ExecutionResult],
        seed: int = 0,
    ) -> list[str]:
        """Update results for completed batch and return remaining active job IDs."""
        remaining = []
        record = completion.batch_record

        for job_name in record.job_ids:
            result = results[job_name]
            result.end_time = record.end_time
            result.execution_time = (result.execution_time or 0.0) + record.end_time - record.start_time

            if completion.error:
                result.status = JobStatus.FAILED
                result.error_reason = completion.error
                continue

            # Accumulate measurement counts and, for cut subcircuits, the QPD results
            assert completion.job_counts is not None  # set for every batch that ran
            counts = completion.job_counts[job_name]
            result.distribution_no_noise = merge_counts(result.distribution_no_noise, counts.distribution_no_noise)
            result.distribution_with_noise = merge_counts(result.distribution_with_noise, counts.distribution_with_noise)
            result.sub_result = merge_primitive_results([result.sub_result, counts.sub_result])
            result.completed_shots += record.shots

            # Check if job completed its required shots
            if result.completed_shots >= result.requested_shots:
                result.status = JobStatus.SUCCEEDED
                result.fidelity = compute_hellinger_fidelity(
                    result.distribution_no_noise,
                    result.distribution_with_noise,
                )
                result.tvd = compute_total_variation_distance(
                    result.distribution_no_noise,
                    result.distribution_with_noise,
                )
                self._on_job_succeeded(result, results, seed=seed)
            else:
                result.status = JobStatus.RUNNING
                remaining.append(job_name)

        return remaining

    def _on_job_succeeded(
        self,
        result: ExecutionResult,
        results: dict[str, ExecutionResult],
        seed: int = 0,
    ) -> None:
        """Propagate a finished job: merge shot shards, then reconstruct cut parents."""
        info = result.job_info

        # A shot shard: once every shard is done, the logical job gets a merged result
        if info.shot_parent is not None:
            self._merge_shards_if_done(info.shot_parent, results, seed=seed)
            return

        # A cut subcircuit: record its QPD results, then reconstruct once all are in
        parent_job = info.parent_job
        if parent_job is None or parent_job.cutting_context is None:
            return
        ctx = parent_job.cutting_context

        if result.sub_result is not None:
            assert info.partition_label is not None  # every subcircuit has its label
            ctx.sub_results[info.partition_label] = result.sub_result

        child_results = [
            r for r in results.values()
            if r.job_info.parent_job is parent_job
        ]
        all_done = (
            len(child_results) == len(ctx.subcircuits)
            and all(r.status == JobStatus.SUCCEEDED for r in child_results)
            and all(label in ctx.sub_results for label in ctx.subcircuits)
        )
        if all_done and not ctx.reconstructed:
            ctx.reconstructed = True
            self.reconstruct_parent_job(parent_job, results, seed=seed)

    def _merge_shards_if_done(
        self,
        logical_job: JobInfo,
        results: dict[str, ExecutionResult],
        seed: int = 0,
    ) -> None:
        """Merge a logical job's shards into one result when all of them have succeeded."""
        logical_name = logical_job.job_name
        assert logical_name is not None  # every pipeline job is named
        if logical_name in results:
            return

        shards = shard_results_of(logical_job, results)
        if len(shards) != len(logical_job.shot_shards or {}) or any(r.status != JobStatus.SUCCEEDED for r in shards):
            return

        merged = build_logical_result(logical_job, shards)
        results[logical_name] = merged
        self._on_job_succeeded(merged, results, seed=seed)

    @staticmethod
    def reconstruct_parent_job(
        parent_job: JobInfo,
        results: dict[str, ExecutionResult],
        seed: int = 0,
    ) -> None:
        """Reconstruct parent job output distribution and evaluate fidelity."""
        parent_name = parent_job.job_name or "parent_job"
        ctx = parent_job.cutting_context
        shots = parent_job.shots or DEFAULT_SHOTS

        try:
            # A cut parent always has its context; only tests that stub the reconstructor
            # pass a parent without one, so it is handed over unchecked.
            uncut_counts, recon_counts, fidelity, tvd, _ = CircuitReconstructor.reconstruct_distribution(
                cast("CuttingContext", ctx), shots=shots, seed=seed
            )

            # Store in parent execution result
            child_results = [
                r for r in results.values()
                if r.job_info.parent_job is parent_job
            ]
            p_start = min((r.start_time for r in child_results if r.start_time is not None), default=0.0)
            p_end = max((r.end_time for r in child_results if r.end_time is not None), default=0.0)
            p_duration = merged_busy_time(_leaf_results(child_results, results))
            overhead = parent_job.cutting_overhead

            results[parent_name] = ExecutionResult(
                job_info=parent_job,
                assigned_machine=CUT_RECONSTRUCTION_MACHINE,
                distribution_no_noise=uncut_counts,  # exact ideal, as for uncut jobs
                distribution_with_noise=recon_counts,
                execution_time=p_duration,
                start_time=p_start,
                end_time=p_end,
                requested_shots=shots,
                completed_shots=shots,
                fidelity=fidelity,
                status=JobStatus.SUCCEEDED,
                tvd=tvd,
                uncut_distribution=uncut_counts,
                reconstructed_distribution=recon_counts,
                cutting_overhead=overhead,
            )
        except QiskitError as e:  # a library or Aer failure; any other exception is a bug and propagates
            logger.error("│ Circuit reconstruction failed for %s: %s", parent_name, e)
            results[parent_name] = ExecutionResult(
                job_info=parent_job,
                assigned_machine=CUT_RECONSTRUCTION_MACHINE,
                distribution_no_noise={},
                distribution_with_noise={},
                execution_time=0.0,
                start_time=0.0,
                end_time=0.0,
                requested_shots=shots,
                completed_shots=0,
                fidelity=0.0,
                status=JobStatus.FAILED,
                error_reason=f"Circuit reconstruction failed: {e}",
                cutting_overhead=parent_job.cutting_overhead,
            )

    @staticmethod
    def finalize_unmerged_shards(results: dict[str, ExecutionResult]) -> None:
        """Give jobs whose shot shards did not all succeed a result of their own.

        Run this before finalize_unreconstructed_parents: a cut subcircuit split into
        shards needs its own result before its parent can be finalized.
        """
        logical_jobs: dict[int, JobInfo] = {}
        for result in list(results.values()):
            shot_parent = result.job_info.shot_parent
            if shot_parent is not None:
                logical_jobs[id(shot_parent)] = shot_parent

        for logical_job in logical_jobs.values():
            logical_name = logical_job.job_name
            assert logical_name is not None
            if logical_name in results:
                continue

            shards = shard_results_of(logical_job, results)
            results[logical_name] = _unfinished_group_result(
                logical_job,
                shards,
                machine_label=SHOT_MERGE_MACHINE,
                member_kind="Shot shard",
                execution_time=merged_busy_time(shards),
                completed_shots=sum(r.completed_shots for r in shards if r.status == JobStatus.SUCCEEDED),
            )

    @staticmethod
    def finalize_unreconstructed_parents(results: dict[str, ExecutionResult]) -> None:
        """Give cut jobs with a failed or blocked subcircuit a result of their own.

        Metrics count only parent-level jobs, so without this a cut job that never
        reconstructed would be missing from the succeeded/failed/blocked totals.
        """
        children_by_parent: dict[int, list[ExecutionResult]] = {}
        parents: dict[int, JobInfo] = {}
        for result in results.values():
            parent_job = result.job_info.parent_job
            if parent_job is not None:
                parents[id(parent_job)] = parent_job
                children_by_parent.setdefault(id(parent_job), []).append(result)

        for key, parent_job in parents.items():
            parent_name = parent_job.job_name or "parent_job"
            if parent_name in results:
                continue

            children = children_by_parent[key]
            results[parent_name] = _unfinished_group_result(
                parent_job,
                children,
                machine_label=CUT_RECONSTRUCTION_MACHINE,
                member_kind="Subcircuit",
                execution_time=merged_busy_time(_leaf_results(children, results)),
            )


def _unfinished_group_result(
    job: JobInfo,
    members: list[ExecutionResult],
    *,
    machine_label: str,
    member_kind: str,
    execution_time: float,
    completed_shots: int = 0,
) -> ExecutionResult:
    """Result of a job whose shards or subcircuits did not all succeed.

    FAILED if any member failed, else BLOCKED. Times span the members that ran;
    the error lists the members' reasons, or says which kind of member did not finish.
    """
    status = JobStatus.FAILED if any(r.status == JobStatus.FAILED for r in members) else JobStatus.BLOCKED
    reasons = sorted({r.error_reason for r in members if r.error_reason})
    starts = [r.start_time for r in members if r.start_time is not None]
    ends = [r.end_time for r in members if r.end_time is not None]
    return ExecutionResult(
        job_info=job,
        assigned_machine=machine_label,
        distribution_no_noise={},
        distribution_with_noise={},
        execution_time=execution_time,
        start_time=min(starts, default=None),
        end_time=max(ends, default=None),
        requested_shots=job.shots or DEFAULT_SHOTS,
        completed_shots=completed_shots,
        status=status,
        error_reason="; ".join(reasons) or f"{member_kind} {status.lower()}",
        cutting_overhead=job.cutting_overhead,
    )

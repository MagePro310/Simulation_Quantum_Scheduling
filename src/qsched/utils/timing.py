"""Execution time estimation utilities for quantum circuits and jobs."""

from __future__ import annotations

from qsched.core.job import DEFAULT_SHOTS, JobInfo, SchedulerJobInfo


def _job_info(job: JobInfo | SchedulerJobInfo) -> JobInfo:
    return job.job_info if isinstance(job, SchedulerJobInfo) else job


def num_circuit_runs(job: JobInfo | SchedulerJobInfo) -> int:
    """Number of distinct circuits the engine runs for a job, each for the job's full shots.

    A cut subcircuit runs every one of its QPD subexperiments (6 per cut CNOT, 6^k for
    k cuts); any other job runs one circuit.
    """
    subexperiments = _job_info(job).subexperiments
    return len(subexperiments) if subexperiments else 1


def estimate_job_duration(job: JobInfo | SchedulerJobInfo | None) -> float:
    """Relative duration estimate used by schedulers: depth x shots x circuit runs.

    This is a unitless proxy, not seconds, computed on the untranspiled circuit. It
    leaves out gate times and rep_delay by design: schedulers decide from
    pre-compilation information only. The engine's actual batch time comes from
    shots_duration on the transpiled circuit.
    The circuit-run factor matters for cut subcircuits, which run every subexperiment
    for the full shot count; without it a fragment looks 6^k times shorter than it is.

    Args:
        job: JobInfo or SchedulerJobInfo instance.

    Returns:
        float: Relative duration (0.0 for a job without a circuit).
    """
    if job is None:
        return 0.0

    info = _job_info(job)
    if info.circuit is None:
        return 0.0

    shots = info.shots or DEFAULT_SHOTS
    return float(max(info.circuit.depth(), 1) * shots * num_circuit_runs(info))


def shots_duration(duration_per_shot: float, shots: int, rep_delay: float) -> float:
    """Wall time, in seconds, to run a circuit for `shots` shots on a device.

    Each shot is the circuit itself (gates and measurement, from the transpiled
    schedule) followed by the device's rep_delay before the next shot starts.

    The qubit reset between shots is not added: the backend data does not say whether
    rep_delay already covers it, and some backends list no reset duration. Where listed
    it is under 8 us, against a rep_delay of 100-250 us.
    """
    return float(shots) * (float(duration_per_shot) + float(rep_delay))

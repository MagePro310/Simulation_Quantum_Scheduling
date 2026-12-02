from dataclasses import dataclass

import pytest
from qiskit import QuantumCircuit

from qsched.core.execution import BatchExecutionRecord
from qsched.core.job import ExecutionResult, JobInfo, SchedulerJobInfo
from qsched.core.schedule_result import ExecutionSummary
from qsched.pipeline.execution.job_dispatcher import JobDispatcher
from qsched.pipeline.execution.metrics_calculator import MetricsCalculator


def test_qubit_weighted_fidelity_calculation():
    """Verify that average_fidelity is calculated as qubit-weighted mean."""
    summary = ExecutionSummary()

    # Job 1: 2 qubits, fidelity = 0.90
    qc1 = QuantumCircuit(2)
    job1 = JobInfo(job_name="j1", circuit=qc1, num_qubits=2)
    res1 = ExecutionResult(job_info=job1, status="SUCCEEDED", fidelity=0.90, start_time=0.0, end_time=1.0)

    # Job 2: 6 qubits, fidelity = 0.80
    qc2 = QuantumCircuit(6)
    job2 = JobInfo(job_name="j2", circuit=qc2, num_qubits=6)
    res2 = ExecutionResult(job_info=job2, status="SUCCEEDED", fidelity=0.80, start_time=1.0, end_time=2.0)

    results = {"j1": res1, "j2": res2}
    MetricsCalculator.calculate_metrics(summary, results, machines={}, now=2.0)

    # Expected: (2 * 0.90 + 6 * 0.80) / (2 + 6) = (1.80 + 4.80) / 8 = 6.60 / 8 = 0.825
    # (Unweighted would have been (0.90 + 0.80) / 2 = 0.850)
    assert pytest.approx(summary.average_fidelity, rel=1e-5) == 0.825
    assert summary.succeeded_jobs == 2
    assert summary.failed_jobs == 0


def test_actual_waiting_time_with_cutting_gaps():
    """Verify average_waiting_time calculates actual queue delays (TAT - execution_time)."""
    summary = ExecutionSummary()

    # Job 1: Arrived at 0.0, ran [0.0, 2.0], duration 2.0 -> Waiting = 0.0
    job1 = JobInfo(job_name="j1", arrival_time=0.0)
    res1 = ExecutionResult(job_info=job1, status="SUCCEEDED", start_time=0.0, end_time=2.0, execution_time=2.0)

    # Job 2: Arrived at 0.0, start 0.0, completed at 5.0, but total active execution was only 3.0
    # (e.g. cut subcircuit A ran [0.0, 1.0], subcircuit B waited until [3.0, 5.0])
    # TAT = 5.0 - 0.0 = 5.0, T_exec = 3.0 -> Waiting time = 5.0 - 3.0 = 2.0
    job2 = JobInfo(job_name="j2", arrival_time=0.0)
    res2 = ExecutionResult(job_info=job2, status="SUCCEEDED", start_time=0.0, end_time=5.0, execution_time=3.0)

    results = {"j1": res1, "j2": res2}
    MetricsCalculator.calculate_metrics(summary, results, machines={}, now=5.0)

    # Average Turnaround: (2.0 + 5.0) / 2 = 3.5
    assert summary.average_turnaround_time == 3.5
    # Average Waiting: (0.0 + 2.0) / 2 = 1.0
    assert summary.average_waiting_time == 1.0


def test_cluster_and_machine_qubit_utilization():
    """Verify qubit space-time utilization on individual machines and cluster-wide."""
    summary = ExecutionSummary()

    @dataclass
    class MockMachine:
        name: str
        capacity: int

    machines = {
        "m1": MockMachine(name="m1", capacity=5),
        "m2": MockMachine(name="m2", capacity=5),
    }

    # Batch 1 on m1: runs [0.0, 4.0] using 3 logical qubits -> qubit_time = 3 * 4 = 12
    summary.batches.append(
        BatchExecutionRecord(
            batch_id=1, machine_name="m1", job_ids=("j1",), shots=1000,
            start_time=0.0, end_time=4.0, logical_qubits=3, status="SUCCEEDED"
        )
    )
    # Batch 2 on m2: runs [0.0, 2.0] using 2 logical qubits -> qubit_time = 2 * 2 = 4
    summary.batches.append(
        BatchExecutionRecord(
            batch_id=2, machine_name="m2", job_ids=("j2",), shots=1000,
            start_time=0.0, end_time=2.0, logical_qubits=2, status="SUCCEEDED"
        )
    )

    MetricsCalculator.calculate_metrics(summary, results={}, machines=machines, now=4.0)

    # Makespan = 4.0
    # m1: capacity=5, qubit_time=12, capacity*makespan = 20 -> util = 12/20 = 0.60
    assert pytest.approx(summary.machines["m1"].utilization, rel=1e-5) == 0.60
    # m2: capacity=5, qubit_time=4, capacity*makespan = 20 -> util = 4/20 = 0.20
    assert pytest.approx(summary.machines["m2"].utilization, rel=1e-5) == 0.20

    # Cluster qubit utilization: (12 + 4) / ((5 + 5) * 4.0) = 16 / 40 = 0.40
    assert pytest.approx(summary.cluster_qubit_utilization, rel=1e-5) == 0.40


def test_queue_policy_strict_vs_backfill_dispatch():
    """Verify strict stops on Head-of-Line blocking, whereas backfill skips to fit available capacity."""
    qc_large = QuantumCircuit(5)
    job_large = JobInfo(job_name="large", circuit=qc_large, num_qubits=5, arrival_time=0.0)
    sched_large = SchedulerJobInfo(job_info=job_large, assigned_machine="m1")

    qc_small = QuantumCircuit(2)
    job_small = JobInfo(job_name="small", circuit=qc_small, num_qubits=2, arrival_time=0.0)
    sched_small = SchedulerJobInfo(job_info=job_small, assigned_machine="m1")

    scheduler_job = {"large": sched_large, "small": sched_small}
    results = {
        "large": ExecutionResult(job_info=job_large, status="PENDING"),
        "small": ExecutionResult(job_info=job_small, status="PENDING"),
    }

    # Case 1: Machine capacity is 4. Queue has ["large" (5q), "small" (2q)].
    # Under strict policy: "large" exceeds 4 -> break! "small" is NOT selected.
    queue_strict = ["large", "small"]
    active_strict = JobDispatcher.select_jobs(
        now=0.0, scheduler_job=scheduler_job, results=results,
        queue=queue_strict, active=[], capacity=4, policy="strict"
    )
    assert active_strict == []
    assert queue_strict == ["large", "small"]

    # Case 2: Under backfill policy: "large" exceeds 4 -> continue! "small" (2q <= 4) is selected!
    queue_backfill = ["large", "small"]
    active_backfill = JobDispatcher.select_jobs(
        now=0.0, scheduler_job=scheduler_job, results=results,
        queue=queue_backfill, active=[], capacity=4, policy="backfill"
    )
    assert active_backfill == ["small"]
    assert queue_backfill == ["large"]



def _dependency_chain() -> tuple[dict[str, SchedulerJobInfo], dict[str, ExecutionResult]]:
    """a (split into shards a_0, a_1) -> b -> c, all 1-qubit jobs on m1."""
    a = JobInfo(job_name="a", circuit=QuantumCircuit(1), num_qubits=1, arrival_time=0.0)
    a.shot_shards = {
        name: JobInfo(job_name=name, circuit=QuantumCircuit(1), num_qubits=1, arrival_time=0.0, shot_parent=a)
        for name in ("a_0", "a_1")
    }
    b = JobInfo(job_name="b", circuit=QuantumCircuit(1), num_qubits=1, arrival_time=0.0)
    c = JobInfo(job_name="c", circuit=QuantumCircuit(1), num_qubits=1, arrival_time=0.0)
    scheduler_job = {
        **{name: SchedulerJobInfo(job_info=shard, assigned_machine="m1") for name, shard in a.shot_shards.items()},
        "b": SchedulerJobInfo(job_info=b, assigned_machine="m1", depends_on=[a]),
        "c": SchedulerJobInfo(job_info=c, assigned_machine="m1", depends_on=[b]),
    }
    results = {name: ExecutionResult(job_info=job.job_info, status="PENDING") for name, job in scheduler_job.items()}
    return scheduler_job, results


def test_dependency_on_split_job_waits_for_every_shard():
    """A job depending on a split job starts only once all of its shards succeeded."""
    scheduler_job, results = _dependency_chain()
    results["a_0"].status = "SUCCEEDED"

    def select(queue: list[str]) -> list[str]:
        return JobDispatcher.select_jobs(
            now=0.0, scheduler_job=scheduler_job, results=results,
            queue=queue, active=[], capacity=5, policy="backfill",
        )

    assert select(["b", "c"]) == []
    results["a_1"].status = "SUCCEEDED"
    queue = ["b", "c"]
    assert select(queue) == ["b"]
    assert queue == ["c"]


def test_failed_dependency_blocks_the_chain():
    """A failed shard blocks its dependents, and the block cascades down the chain."""
    scheduler_job, results = _dependency_chain()
    results["a_0"].status = "SUCCEEDED"
    results["a_1"].status = "FAILED"

    JobDispatcher.block_failed_dependents(scheduler_job, results)

    assert results["b"].status == "BLOCKED"
    assert results["b"].error_reason == "Dependencies failed: ['a_1']"
    assert results["c"].status == "BLOCKED"
    assert results["c"].error_reason == "Dependencies failed: ['b']"


def test_batch_qubit_time_defaults_to_whole_batch_and_drives_utilization():
    from qsched.core.execution import BatchExecutionRecord
    from qsched.core.machine import MachineCharacteristic
    from qsched.core.schedule_result import ExecutionSummary
    from qsched.pipeline.execution.metrics_calculator import MetricsCalculator

    full = BatchExecutionRecord(1, "m", ("a",), 100, 0.0, 2.0, logical_qubits=4, status="SUCCEEDED")
    partial = BatchExecutionRecord(2, "m", ("b",), 100, 2.0, 4.0, logical_qubits=4, status="SUCCEEDED", qubit_time=3.0)
    assert full.occupied_qubit_time == 8.0
    assert partial.occupied_qubit_time == 3.0

    summary = ExecutionSummary(batches=[full, partial])
    machines = {"m": MachineCharacteristic(name="m", quantum_machine=None, capacity=5)}
    MetricsCalculator.calculate_metrics(summary, {}, machines, now=4.0)
    assert summary.machines["m"].qubit_time == 11.0
    assert summary.cluster_qubit_utilization == 11.0 / (5 * 4.0)

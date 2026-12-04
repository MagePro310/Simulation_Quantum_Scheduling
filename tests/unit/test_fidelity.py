"""Tests for Hellinger fidelity calculation and execution integration."""

import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import hellinger_fidelity
from qiskit_ibm_runtime.fake_provider import FakeBelemV2

from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ResultOfSchedule
from qsched.pipeline.execution.orchestrator import ExecutionPhase
from qsched.utils.fidelity import (
    compute_hellinger_fidelity,
    compute_total_variation_distance,
)


def test_hellinger_fidelity_reference_example():
    """Verify compute_hellinger_fidelity matches hellinger_fidelity.py."""
    counts_ideal = {'00': 500, '11': 500}
    counts_noisy = {'00': 480, '11': 470, '01': 30, '10': 20}

    expected_fid = float(hellinger_fidelity(counts_ideal, counts_noisy))
    actual_fid = compute_hellinger_fidelity(counts_ideal, counts_noisy)

    assert pytest.approx(actual_fid, rel=1e-6) == expected_fid
    assert pytest.approx(actual_fid, rel=1e-4) == 0.94997


def test_hellinger_fidelity_identical_and_orthogonal():
    """Verify identical distributions yield 1.0 and orthogonal yield 0.0."""
    c1 = {'00': 1024}
    c2 = {'00': 1024}
    c3 = {'11': 1024}

    assert compute_hellinger_fidelity(c1, c2) == 1.0
    assert compute_hellinger_fidelity(c1, c3) == 0.0

    assert compute_total_variation_distance(c1, c2) == 0.0
    assert compute_total_variation_distance(c1, c3) == 1.0


@pytest.mark.parametrize("metric", [compute_hellinger_fidelity, compute_total_variation_distance])
@pytest.mark.parametrize(
    ("ideal", "noisy"),
    [({}, {}), (None, None), ({'0': 100}, {}), ({}, {'0': 100}), (None, {'0': 100})],
)
def test_empty_counts_raise(metric, ideal, noisy):
    """Empty or None counts on either side are an error, not a fidelity or distance."""
    with pytest.raises(ValueError, match="Empty counts"):
        metric(ideal, noisy)


@pytest.mark.parametrize("metric", [compute_hellinger_fidelity, compute_total_variation_distance])
@pytest.mark.parametrize(
    ("ideal", "noisy"),
    [({'0': 0}, {'0': 0}), ({'0': 0, '1': 0}, {'0': 100}), ({'0': 100}, {'0': 0.0})],
)
def test_zero_sum_counts_raise(metric, ideal, noisy):
    """Counts summing to zero hold no data, which is an error too."""
    with pytest.raises(ValueError, match="summing to zero"):
        metric(ideal, noisy)


@pytest.mark.parametrize("metric", [compute_hellinger_fidelity, compute_total_variation_distance])
@pytest.mark.parametrize(
    ("ideal", "noisy"),
    [
        ({'0': 100, '1': -1}, {'0': 100}),  # negative key missing from the other side
        ({'0': 100}, {'0': -5, '1': 105}),
        ({'0': 1, '1': -1}, {'0': 100}),  # sums to zero too; reported as negative
    ],
)
def test_negative_counts_raise(metric, ideal, noisy):
    """A count is never negative, so a negative value is an error."""
    with pytest.raises(ValueError, match="Negative counts"):
        metric(ideal, noisy)


@pytest.mark.parametrize("metric", [compute_hellinger_fidelity, compute_total_variation_distance])
@pytest.mark.parametrize(
    ("ideal", "noisy"),
    [
        ({'0': float("nan")}, {'0': 100}),
        ({'0': 100}, {'0': float("inf"), '1': 1}),
        ({'0': float("-inf")}, {'0': 100}),  # reported as infinite, not negative
    ],
)
def test_non_finite_counts_raise(metric, ideal, noisy):
    """A NaN or infinite count is an error."""
    with pytest.raises(ValueError, match="NaN or infinite counts"):
        metric(ideal, noisy)


def test_execution_phase_calculates_hellinger_fidelity():
    """Verify ExecutionPhase computes Hellinger fidelity on executed jobs."""
    # Create simple 2-qubit Bell circuit
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])

    job = JobInfo(
        job_name="bell_job",
        circuit=qc,
        num_qubits=2,
        shots=512,
        arrival_time=0.0,
    )

    machine = MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5)
    sched_job = SchedulerJobInfo(
        job_info=job,
        assigned_machine="belem",
        dispatch_order=1,
    )

    capture_result = ResultOfSchedule()
    exec_phase = ExecutionPhase()
    results = exec_phase.execute(
        machines={"belem": machine},
        scheduler_job={"bell_job": sched_job},
        capture_result_schedule=capture_result,
        seed=42,
    )

    assert "bell_job" in results
    res = results["bell_job"]
    assert res.status == "SUCCEEDED"
    assert res.fidelity is not None
    assert 0.0 <= res.fidelity <= 1.0
    assert res.tvd is not None
    assert 0.0 <= res.tvd <= 1.0

    # Ensure execution summary has average fidelity
    assert capture_result.execution_summary is not None
    assert capture_result.execution_summary.average_fidelity == res.fidelity

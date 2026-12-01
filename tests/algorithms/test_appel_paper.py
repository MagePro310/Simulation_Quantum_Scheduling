"""Appel follows its paper and code: a training-free ESP estimate from the interaction
graph and device means (Eqs. 1-2), filter by tau, earliest completion, compile and
re-check the chosen device, roll back on failure."""


import numpy as np
import pytest
from qiskit import QuantumCircuit

from helpers import assert_one_at_a_time, belem_jakarta, scheduler_job
from qsched.algorithms.estimators import compile_alone
from qsched.algorithms.heuristics.appel import (
    Appel,
    circuit_stats,
    compiled_esp,
    device_telemetry,
    estimate_esp,
    placement,
)
from qsched.core.job import JobInfo
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit


def test_a_chain_embeds_without_swaps_and_a_triangle_needs_one():
    device = device_telemetry(belem_jakarta()["jakarta"])  # heavy-hex fragment: no triangles
    chain = QuantumCircuit(3)
    chain.cx(0, 1)
    chain.cx(1, 2)
    stats = circuit_stats(chain)
    phi = placement(stats, device)
    assert all(device.distance[phi[u], phi[v]] == 1 for u, v in stats.interaction)

    triangle = QuantumCircuit(3)
    triangle.cx(0, 1)
    triangle.cx(1, 2)
    triangle.cx(0, 2)
    stats = circuit_stats(triangle)
    phi = placement(stats, device)
    swaps = sum(w * max(0, device.distance[phi[u], phi[v]] - 1) for (u, v), w in stats.interaction.items())
    assert swaps >= 1
    assert estimate_esp(triangle, device, 0.28) < estimate_esp(chain, device, 0.28)


def test_estimate_tracks_the_compiled_recheck():
    machine = belem_jakarta()["jakarta"]
    device = device_telemetry(machine)
    estimates, actual = [], []
    for benchmark, qubits in [("ghz", 3), ("ghz", 5), ("qft", 4), ("dj", 5), ("qft", 6)]:
        circuit = load_benchmark_circuit(benchmark, qubits)
        info = JobInfo(job_name="x", circuit=circuit, num_qubits=qubits)
        estimates.append(estimate_esp(circuit, device, 0.28))
        actual.append(compiled_esp(compile_alone(info, machine), qubits, machine, device))
    assert np.corrcoef(estimates, actual)[0, 1] > 0.9


def test_earliest_completion_among_devices_passing_tau():
    algorithm = Appel(tau=0.0)  # everything passes: pure earliest-completion placement
    result = algorithm.execute({f"j{i}": scheduler_job(f"j{i}", 3) for i in range(4)}, belem_jakarta())
    assert {j.assigned_machine for j in result.values()} == {"belem", "jakarta"}


def test_job_no_device_passes_goes_to_its_best_estimate_and_is_reported():
    algorithm = Appel(tau=0.99)
    result = algorithm.execute({"q": scheduler_job("q", 5, "qft")}, belem_jakarta())
    assert algorithm.below_threshold == ["q"]
    estimates = algorithm.estimates["q"]
    assert result["q"].assigned_machine == max(estimates, key=estimates.get)


def test_failed_recheck_rolls_back_to_the_next_device(monkeypatch):
    import qsched.algorithms.heuristics.appel as appel

    monkeypatch.setattr(appel, "estimate_esp", lambda circuit, device, alpha, k_swap=3.0: 0.9)
    checked = []

    def recheck(compiled, n, machine, device):
        checked.append(machine.name)
        return 0.1 if len(checked) == 1 else 0.9  # the first choice fails after compiling

    monkeypatch.setattr(appel, "compiled_esp", recheck)
    algorithm = Appel(tau=0.7)
    result = algorithm.execute({"a": scheduler_job("a", 2)}, belem_jakarta())
    assert algorithm.rejected_on_recheck == {"a": [checked[0]]}
    assert result["a"].assigned_machine == checked[1] != checked[0]


def test_jobs_on_one_device_run_one_at_a_time():
    result = Appel(tau=0.0).execute({f"j{i}": scheduler_job(f"j{i}", 3) for i in range(5)}, belem_jakarta())
    assert_one_at_a_time(result)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        Appel(tau=1.5)
    with pytest.raises(ValueError):
        Appel(margin=-0.1)

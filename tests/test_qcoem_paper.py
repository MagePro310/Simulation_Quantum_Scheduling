"""QCOEM follows its paper: NSGA-II/III over task-to-node vectors, three objectives
(Eqs. 1-7) from calibration data, and AASF selection (Eqs. 12-13)."""

import numpy as np
import pytest
from qiskit import QuantumCircuit

from qsched.algorithms.estimators import compile_alone, critical_path_gate_time, success_probability
from qsched.algorithms.qcoem import QCOEM, WEIGHT_PRESETS, _AssignmentProblem, aasf
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeJakartaV2


def _job(name, qubits, benchmark="ghz"):
    circuit = load_benchmark_circuit(benchmark, qubits)
    return SchedulerJobInfo(job_information=JobInfo(
        job_name=name, circuit=circuit, num_qubits=circuit.num_qubits, shots=1024, arrival_time=0.0,
    ))


def _cluster():
    return {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "jakarta": MachineCharacteristic(name="jakarta", quantum_machine=FakeJakartaV2(), capacity=7),
    }


def test_objectives_follow_equations_4_6_7():
    exec_time = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 2.0]])
    error = np.array([[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]])
    problem = _AssignmentProblem(exec_time, error, np.array([1, 1, 1]), np.array([5, 5]))
    f1, f2, f3 = problem.objectives(np.array([[0, 1, 0]]))[0]
    load = np.array([1.0 + 2.0, 1.0])  # L_j: sum of t_exec on each node (H_j = 0)
    assert f1 == pytest.approx(load.mean())
    assert f2 == pytest.approx((0.1 + 0.1 + 0.2) / 3)
    assert f3 == pytest.approx(np.sqrt(((load - load.mean()) ** 2).mean()))  # population std


def test_aasf_follows_equation_13_with_min_max_normalisation():
    F = np.array([[0.0, 10.0, 5.0], [10.0, 0.0, 5.0], [5.0, 5.0, 5.0]])
    weights = (0.35, 0.45, 0.20)
    normalised = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.5, 0.0]])  # constant f3 -> 0
    terms = normalised / np.array(weights)
    expected = terms.max(axis=1) + 1e-4 * terms.sum(axis=1)
    assert aasf(F, weights) == pytest.approx(expected)
    # As printed, a weight divides its objective: a large w_k makes objective k matter
    # less, so Speed-Focus (w_1 = 0.9) does not pick the lowest-f1 point here
    assert int(np.argmin(aasf(F, WEIGHT_PRESETS["speed"]))) == 1


def test_estimates_use_the_compiled_circuit_and_calibration():
    machine = _cluster()["belem"]
    info = _job("g", 3).job_information
    compiled = compile_alone(info, machine)
    target = machine.quantum_machine.target
    assert 0.0 < success_probability(compiled, target) < 1.0
    with_readout = critical_path_gate_time(compiled, target, include_measure=True)
    assert 0.0 < critical_path_gate_time(compiled, target) < with_readout


def test_chosen_schedule_is_on_the_pareto_front_and_tasks_run_one_at_a_time():
    jobs = {f"j{i}": _job(f"j{i}", q) for i, q in enumerate((2, 3, 4, 5, 6, 3))}
    algorithm = QCOEM(pop_size=40, max_generations=60)
    result = algorithm.execute(jobs, _cluster())

    assert result["j4"].assigned_machine == "jakarta"  # 6 qubits fit only jakarta (C3)
    for machine in ("belem", "jakarta"):
        queue = sorted((j for j in result.values() if j.assigned_machine == machine), key=lambda j: j.dispatch_order)
        assert [j.dispatch_order for j in queue] == list(range(len(queue)))
        for previous, current in zip(queue, queue[1:]):
            assert any(dep is previous.job_information for dep in current.depends_on)
    assert algorithm.last_result["pareto_size"] >= 1


def test_same_seed_gives_the_same_schedule():
    jobs = lambda: {f"j{i}": _job(f"j{i}", q) for i, q in enumerate((2, 3, 4, 2))}
    first = QCOEM(pop_size=30, max_generations=30, seed=3)
    second = QCOEM(pop_size=30, max_generations=30, seed=3)
    first.execute(jobs(), _cluster())
    second.execute(jobs(), _cluster())
    assert first.last_result["assignment"] == second.last_result["assignment"]


@pytest.mark.parametrize("moea", ["nsga2", "nsga3"])
def test_both_moeas_run(moea):
    result = QCOEM(moea=moea, pop_size=30, max_generations=20).execute(
        {f"j{i}": _job(f"j{i}", 2) for i in range(4)}, _cluster()
    )
    assert all(j.assigned_machine in ("belem", "jakarta") for j in result.values())


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        QCOEM(moea="spea2")
    with pytest.raises(ValueError):
        QCOEM(weights="fast")
    with pytest.raises(ValueError):
        QCOEM(weights=[0.5, 0.5, 0.0])

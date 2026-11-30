"""QOS follows its paper and code: fidelity estimates per QPU, pairs bundled by
compatibility on a shared best QPU, and the balanced scheduling score."""

import pytest
from qiskit import QuantumCircuit

from qsched.algorithms.heuristics.qos import QOS, entanglement_ratio, parallelism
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


def test_supermarq_features():
    ghz = QuantumCircuit(3)
    ghz.h(0)
    ghz.cx(0, 1)
    ghz.cx(1, 2)
    ghz.measure_all()
    assert entanglement_ratio(ghz) == pytest.approx(2 / 3)
    assert parallelism(ghz) == pytest.approx(0.0)  # 3 gates in 3 layers: fully serial
    wide = QuantumCircuit(4)
    wide.h(range(4))
    assert parallelism(wide) == pytest.approx(1.0)  # 4 gates in 1 layer


def test_compatibility_follows_the_paper_with_the_codes_er_pa_terms():
    algorithm = QOS()
    algorithm._machines = _cluster()
    jobs = {"a": _job("a", 2), "b": _job("b", 3)}
    algorithm._jobs = jobs
    a, b = jobs["a"].job_information.circuit, jobs["b"].job_information.circuit
    long, short = (a, b) if a.depth() >= b.depth() else (b, a)
    u_eff = long.num_qubits / 7 + short.depth() / long.depth() * short.num_qubits / 7
    expected = (
        0.25 * u_eff
        + 0.25 * (1 - entanglement_ratio(a)) * (1 - entanglement_ratio(b))
        + 0.5 * (1 - parallelism(a)) * (1 - parallelism(b))
    )
    assert algorithm.compatibility("a", "b", "jakarta") == pytest.approx(expected)


def test_compatible_pair_on_its_best_qpu_runs_as_one_batch():
    algorithm = QOS(threshold=0.0)
    result = algorithm.execute({"a": _job("a", 2), "b": _job("b", 2)}, _cluster())
    assert algorithm.bundles == [("a", "b")]
    assert result["a"].assigned_machine == result["b"].assigned_machine
    assert result["a"].dispatch_order == result["b"].dispatch_order


def test_no_bundle_below_the_threshold_or_without_room_for_the_buffer():
    strict = QOS(threshold=2.0)  # qc never exceeds 1
    strict.execute({"a": _job("a", 2), "b": _job("b", 2)}, _cluster())
    assert strict.bundles == []
    algorithm = QOS(threshold=0.0)
    algorithm.execute({"a": _job("a", 3), "b": _job("b", 4)}, _cluster())  # 3 + 4 + 1 > 7
    assert algorithm.bundles == []


def test_multiprogramming_can_be_switched_off():
    algorithm = QOS(threshold=0.0, multiprogramming=False)
    algorithm.execute({"a": _job("a", 2), "b": _job("b", 2)}, _cluster())
    assert algorithm.bundles == []


def test_balanced_score_keeps_the_best_qpu_until_its_queue_outweighs_the_fidelity_gain():
    algorithm = QOS()
    algorithm._machines = _cluster()
    best, other = ("belem", 0.9, 1.0), ("jakarta", 0.8, 1.0)
    assert algorithm.score(best, other, {"belem": 0.0, "jakarta": 0.0}, 2) <= 0   # equal queues: stay
    assert algorithm.score(best, other, {"belem": 5.0, "jakarta": 0.0}, 2) > 0    # busy best QPU: move


def test_jobs_on_one_qpu_run_one_unit_at_a_time():
    jobs = {f"j{i}": _job(f"j{i}", 3) for i in range(4)}
    result = QOS(multiprogramming=False).execute(jobs, _cluster())
    for machine in ("belem", "jakarta"):
        queue = sorted((j for j in result.values() if j.assigned_machine == machine), key=lambda j: j.dispatch_order)
        assert [j.dispatch_order for j in queue] == list(range(len(queue)))
        for previous, current in zip(queue, queue[1:]):
            assert any(dep is previous.job_information for dep in current.depends_on)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        QOS(alpha=0.5, beta=0.5, gamma=0.5)
    with pytest.raises(ValueError):
        QOS(fid_weight=1.5)

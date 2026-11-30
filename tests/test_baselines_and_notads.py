"""Greedy and Random reference baselines, and NoTaDS's ILP placement (arXiv:2309.06005v3, Sec. 4)."""

import pytest
from qiskit import QuantumCircuit

from source.algorithm.heuristic.baselines import Greedy, Random
from source.algorithm.heuristic.notads import NoTaDS, area, level_time
from source.flow.input.benchmark_circuits import load_benchmark_circuit
from source.models.job import JobInfo, SchedulerJobInfo
from source.models.machine import MachineCharacteristic
from source.simulator import FakeBelemV2, FakeBogotaV2, FakeJakartaV2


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


def _twins():
    return {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }


def _jobs(n, qubits=3):
    return {f"j{i}": _job(f"j{i}", qubits) for i in range(n)}


def _assert_one_at_a_time(result):
    for machine in {j.assigned_machine for j in result.values()}:
        queue = sorted((j for j in result.values() if j.assigned_machine == machine), key=lambda j: j.dispatch_order)
        for previous, current in zip(queue, queue[1:]):
            assert any(dep is previous.job_information for dep in current.depends_on)


# ---------------------------------------------------------------- Greedy / Random

def test_greedy_sends_each_job_to_the_machine_that_frees_up_first():
    algorithm = Greedy()
    result = algorithm.execute(_jobs(4), _twins())
    for decision in algorithm.decisions.values():
        assert decision["free_at"][decision["machine"]] == min(decision["free_at"].values())
    assert result["j0"].assigned_machine == "belem"       # ties go to the machine listed first
    assert result["j1"].assigned_machine == "bogota"
    _assert_one_at_a_time(result)


def test_greedy_and_random_only_use_machines_the_job_fits():
    for algorithm in (Greedy(), Random(seed=3)):
        result = algorithm.execute({"wide": _job("wide", 6), **_jobs(3)}, _cluster())
        assert result["wide"].assigned_machine == "jakarta"
        assert all(j.assigned_machine for j in result.values())
        _assert_one_at_a_time(result)


def test_random_is_reproducible_and_depends_on_its_seed():
    def placement(seed):
        return [j.assigned_machine for j in Random(seed=seed).execute(_jobs(12), _twins()).values()]
    assert placement(0) == placement(0)
    assert any(placement(0) != placement(seed) for seed in range(1, 5))


# ---------------------------------------------------------------- NoTaDS

def test_level_time_charges_t2_for_a_level_with_a_two_qubit_gate():
    circuit = QuantumCircuit(3)
    circuit.h(0)                # level 1: 1-qubit only -> t1
    circuit.cx(0, 1)            # level 2: CX -> t2
    circuit.x(2)                # runs in level 1 (qubit 2 is free)
    circuit.cx(1, 2)            # level 3 -> t2
    circuit.measure_all()       # measurements and barrier are not gates
    assert level_time(circuit) == 1 + 10 + 10
    assert area(circuit) == 3 * 2


def test_without_a_time_bound_every_job_takes_its_lowest_noise_device():
    jobs = _jobs(3)
    algorithm = NoTaDS(cut=False, tau=1e9)
    result = algorithm.execute(jobs, _twins())
    scores = {m: NoTaDS._score(jobs["j0"], machine) for m, machine in _twins().items()}
    best = min(scores, key=scores.get)
    assert {j.assigned_machine for j in result.values()} == {best}
    _assert_one_at_a_time(result)


def test_tightest_bound_spreads_jobs_like_the_papers_tau_min():
    # as many devices as jobs: tau* = max eta t (the paper's tau_min), one job per device
    algorithm = NoTaDS(cut=False)
    result = algorithm.execute(_jobs(2), _twins())
    assert {j.assigned_machine for j in result.values()} == {"belem", "bogota"}
    assert algorithm.tau_used == pytest.approx(max(d["eta"] * d["t"] for d in algorithm.decisions.values()))


def test_every_device_load_stays_within_tau():
    jobs = {"a": _job("a", 5), "b": _job("b", 2), "c": _job("c", 4), "d": _job("d", 3), "e": _job("e", 2)}
    algorithm = NoTaDS(cut=False)
    algorithm.execute(jobs, _cluster())
    loads = {}
    for decision in algorithm.decisions.values():
        loads[decision["machine"]] = loads.get(decision["machine"], 0.0) + decision["eta"] * decision["t"]
    assert max(loads.values()) <= algorithm.tau_used * (1 + 1e-9)


def test_cuts_every_root_circuit_into_two_halves_and_places_the_pieces():
    jobs = {"g4": _job("g4", 4), "g1": _job("g1", 1)}
    result = NoTaDS().execute(jobs, _cluster())
    assert "g4" not in result and "g1" in result               # 1-qubit circuits cannot be cut
    pieces = [j.job_information for j in result.values() if j.job_information.parent_job is not None]
    assert sorted(p.num_qubits for p in pieces) == [2, 2]
    assert all(j.assigned_machine in _cluster() for j in result.values())
    _assert_one_at_a_time(result)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        NoTaDS(tau=0)
    with pytest.raises(ValueError):
        NoTaDS(tau_slack=-0.1)
    with pytest.raises(ValueError):
        NoTaDS(t2=0)

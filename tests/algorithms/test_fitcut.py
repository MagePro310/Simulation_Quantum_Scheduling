"""FitCut (Kan et al., QCE 2024, arXiv:2405.04514): gate graph, constrained communities,
bottom-up wire cutting and Weighted Closest-First; and the fixed cut_wires it relies on."""

import pytest
from qiskit import QuantumCircuit
from qiskit_addon_cutting import cut_wires as library_cut_wires
from qiskit_addon_cutting.instructions import CutWire
from qiskit_aer.primitives import SamplerV2

from qsched.algorithms.heuristics.fitcut import (
    FitCut,
    constrained_communities,
    gate_graph,
    segments,
    weighted_closest_first,
)
from qsched.pipeline.execution.circuit_reconstructor import CircuitReconstructor
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper
from qsched.pipeline.schedule.cutting.cutter_pipeline import cut_wires
from qsched.pipeline.schedule.pre_schedule import PreSchedulePhase
from qsched.core.job import JobInfo
from qsched.core.machine import MachineCharacteristic
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeBogotaV2


def _job(benchmark, qubits, name):
    circuit = load_benchmark_circuit(benchmark, qubits)
    return JobInfo(job_name=name, circuit=circuit, num_qubits=qubits, shots=1024, arrival_time=0.0)


def _cluster():
    return {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }


@pytest.fixture
def budget():
    saved = SchedulingCutterHelper.max_subexperiments
    yield
    SchedulingCutterHelper.max_subexperiments = saved


# ------------------------------------------------------------------ graph and cut

def test_gate_graph_links_gates_that_follow_each_other_on_a_wire():
    circuit = QuantumCircuit(4)
    for target in (1, 2, 3):          # BV-like: every CX on the ancilla wire 0
        circuit.cx(target, 0)
    gates, adjacency = gate_graph(circuit)
    assert len(gates) == 3
    assert sum(len(n) for n in adjacency.values()) // 2 == 2     # a chain: n - 1 edges
    pair = QuantumCircuit(2)
    pair.cx(0, 1)
    pair.cz(0, 1)
    _, adjacency = gate_graph(pair)
    assert adjacency[0][1] == 2 and segments({0, 1}, adjacency) == 2   # both wires shared


def test_communities_respect_the_half_capacity_bound():
    circuit = load_benchmark_circuit("ghz", 12).remove_final_measurements(inplace=False)
    _, adjacency = gate_graph(circuit)
    communities = constrained_communities(adjacency, max_qubits=3)
    assert set().union(*communities) == set(adjacency)
    assert all(segments(c, adjacency) <= 3 for c in communities)


def test_weighted_closest_first_fills_the_closest_worker_then_balances():
    assignment = weighted_closest_first({"a": 3, "b": 3, "c": 3, "d": 6}, {"w5": 5, "w5b": 5, "w7": 7})
    assert assignment == {"w5": ["a", "b"], "w5b": ["c"], "w7": ["d"]}


# --------------------------------------------------------------------- algorithm

def test_fitcut_recuts_an_oversized_parent_with_wire_cuts_and_reconstructs_exactly():
    jobs = {"big": _job("ghz", 7, "big"), "small": _job("ghz", 3, "small")}
    scheduled = PreSchedulePhase(exceed_cutting_policy="greedy").execute_mandatory_cut(jobs, max_capacity=5)
    algorithm = FitCut()
    result = algorithm.execute(scheduled, _cluster())

    parent = jobs["big"]
    assert parent.cutting_context.num_wire_cuts == algorithm.cuts["big"]["wire_cuts"] >= 1
    pieces = [j for j in result.values() if j.job_information.parent_job is parent]
    assert set(parent.children_jobs) == {j.job_information.job_name for j in pieces}
    assert all(j.job_information.num_qubits <= 5 for j in pieces)
    assert "small" in result and result["small"].job_information.parent_job is None
    assert all(j.assigned_machine in _cluster() for j in result.values())

    sampler = SamplerV2(seed=3)                     # noiseless: the cut must be exact
    for piece in pieces:
        info = piece.job_information
        parent.cutting_context.sub_results[info.partition_label] = sampler.run(info.subexperiments, shots=20000).result()
    _, _, fidelity, _, _ = CircuitReconstructor.reconstruct_distribution(parent.cutting_context, shots=20000)
    assert fidelity > 0.99


def test_fitcut_keeps_the_gate_cut_when_its_wire_cut_exceeds_the_budget(budget):
    SchedulingCutterHelper.max_subexperiments = 7      # the gate cut needs 6, one wire 8
    jobs = {"big": _job("ghz", 7, "big")}
    scheduled = PreSchedulePhase(exceed_cutting_policy="greedy").execute_mandatory_cut(jobs, max_capacity=5)
    before = set(scheduled)
    algorithm = FitCut()
    result = algorithm.execute(scheduled, _cluster())
    assert set(result) == before
    assert "kept_gate_cut" in algorithm.cuts["big"]
    assert jobs["big"].cutting_context.num_wire_cuts == 0


# ------------------------------------------------------------------- cut_wires fix

def test_cut_wires_matches_the_library_when_the_library_counts_right():
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.append(CutWire(), [0])
    circuit.append(CutWire(), [1])
    circuit.cx(1, 2)
    circuit.cx(0, 2)

    def layout(c):
        return c.num_qubits, [(i.operation.name, [c.find_bit(q).index for q in i.qubits]) for i in c.data]

    assert layout(cut_wires(circuit)) == layout(library_cut_wires(circuit))


def test_cut_wires_allocates_a_qubit_per_cut_even_when_cuts_on_a_wire_are_not_adjacent():
    circuit = QuantumCircuit(2)
    circuit.cx(0, 1)
    circuit.append(CutWire(), [0])
    circuit.append(CutWire(), [1])
    circuit.cx(0, 1)
    circuit.append(CutWire(), [0])      # second cut on wire 0, after a cut on wire 1
    circuit.cx(0, 1)
    assert cut_wires(circuit).num_qubits == 2 + 3
    assert library_cut_wires(circuit).num_qubits == 4      # the library's undercount

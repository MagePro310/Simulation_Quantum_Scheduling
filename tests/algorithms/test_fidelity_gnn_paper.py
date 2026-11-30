"""FidelityGNN follows its paper: Eq. 3 trades predicted fidelity against load share,
w = 0 is round-robin, w = 1 the fidelity argmax; the GNN encodes circuits as in Sec. IV."""

import pytest
import torch
from qiskit import QuantumCircuit

from qsched.algorithms.learned.fidelity_gnn import FidelityGNN
from qsched.algorithms.learning.fidelity_gnn import (
    NUM_FEATURES,
    FidelityGNNModel,
    FidelityPredictor,
    circuit_graph,
    save_checkpoint,
)
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeJakartaV2


def _jobs(n, qubits=2):
    jobs = {}
    for i in range(n):
        circuit = QuantumCircuit(qubits)
        circuit.h(0)
        jobs[f"j{i}"] = SchedulerJobInfo(job_information=JobInfo(
            job_name=f"j{i}", circuit=circuit, num_qubits=qubits, shots=100, arrival_time=0.0,
        ))
    return jobs


def _machines(*capacities):
    return {
        f"m{i}": MachineCharacteristic(name=f"m{i}", quantum_machine=None, capacity=c, rep_delay=0.0)
        for i, c in enumerate(capacities)
    }


def _with_predictions(monkeypatch, table):
    """Replace the predictor by fixed f_hat(job, machine) values."""
    monkeypatch.setattr(
        FidelityGNN, "_predict",
        lambda self, jobs, machines, names, candidates: {n: {m: table[n][m] for m in candidates[n]} for n in names},
    )


def test_weight_zero_is_round_robin_skipping_machines_too_small():
    jobs = _jobs(4)
    jobs["wide"] = _jobs(1, qubits=4)["j0"]
    jobs["wide"].job_information.job_name = "wide"
    algorithm = FidelityGNN(fidelity_weight=0.0)
    algorithm.execute(jobs, _machines(5, 3, 5))
    # j0..j3 cycle m0, m1, m2, m0; 'wide' (4 qubits) skips m1 and lands on m2
    assert [algorithm.assignment[f"j{i}"] for i in range(4)] == ["m0", "m1", "m2", "m0"]
    assert algorithm.assignment["wide"] == "m2"


def test_weight_one_is_the_fidelity_argmax(monkeypatch):
    table = {f"j{i}": {"m0": 0.5, "m1": 0.9 - 0.01 * i} for i in range(5)}
    _with_predictions(monkeypatch, table)
    algorithm = FidelityGNN(fidelity_weight=1.0)
    algorithm.execute(_jobs(5), _machines(5, 5))
    assert set(algorithm.assignment.values()) == {"m1"}


def test_load_share_spreads_jobs_by_the_exchange_rate(monkeypatch):
    """Eq. 4: s_a - s_b ~ w / (1 - w) (f_a - f_b); w = 0.5 and a 0.2 gap give shares 0.6 / 0.4."""
    table = {f"j{i}": {"m0": 0.8, "m1": 0.6} for i in range(100)}
    _with_predictions(monkeypatch, table)
    algorithm = FidelityGNN(fidelity_weight=0.5)
    algorithm.execute(_jobs(100), _machines(5, 5))
    share = sum(m == "m0" for m in algorithm.assignment.values()) / 100
    assert share == pytest.approx(0.6, abs=0.02)


def test_jobs_on_a_device_run_in_descending_predicted_fidelity(monkeypatch):
    table = {"j0": {"m0": 0.6}, "j1": {"m0": 0.9}, "j2": {"m0": 0.7}}
    _with_predictions(monkeypatch, table)
    result = FidelityGNN(fidelity_weight=1.0).execute(_jobs(3), _machines(5))
    order = sorted(result, key=lambda n: result[n].dispatch_order)
    assert order == ["j1", "j2", "j0"]
    assert result["j1"].job_information in result["j2"].depends_on


def test_exact_predictor_prefers_the_device_with_the_higher_success_probability():
    circuit = load_benchmark_circuit("ghz", 3)
    jobs = {"g": SchedulerJobInfo(job_information=JobInfo(job_name="g", circuit=circuit, num_qubits=3, shots=1024))}
    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "jakarta": MachineCharacteristic(name="jakarta", quantum_machine=FakeJakartaV2(), capacity=7),
    }
    algorithm = FidelityGNN(fidelity_weight=1.0)
    algorithm.execute(jobs, machines)
    predicted = algorithm.predictions["g"]
    assert algorithm.assignment["g"] == max(predicted, key=predicted.get)
    assert all(0.0 < f < 1.0 for f in predicted.values())


def test_circuit_graph_has_the_papers_forty_features():
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rz(0.5, 2)
    circuit.cx(1, 2)
    circuit.measure_all()
    graph = circuit_graph(circuit)
    assert graph.x.shape == (7, NUM_FEATURES) and NUM_FEATURES == 40
    assert graph.edge_index.shape[0] == 2 and graph.edge_index.shape[1] > 0
    assert graph.x[:, 37].sum() >= 3  # critical-path flags: h -> cx -> cx -> measure


def test_checkpoint_round_trip_predicts_per_device(tmp_path):
    torch.manual_seed(0)
    model = FidelityGNNModel(num_devices=2, params={"hidden_dim": 16, "mlp": [8]})
    path = tmp_path / "model.pt"
    save_checkpoint(path, model, ["m0", "m1"])
    predictor = FidelityPredictor(path)
    circuit = load_benchmark_circuit("ghz", 3)
    first, second = predictor.predict([circuit]), predictor.predict([circuit])
    assert set(first[0]) == {"m0", "m1"} and first == second


def test_gnn_predictor_without_a_model_says_how_to_proceed(tmp_path):
    algorithm = FidelityGNN(predictor="gnn", model_path=str(tmp_path / "missing.pt"))
    with pytest.raises(FileNotFoundError, match="predictor = 'exact'"):
        algorithm.execute(_jobs(1), _machines(5))


@pytest.mark.parametrize("kwargs", [{"fidelity_weight": 1.5}, {"predictor": "oracle"}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        FidelityGNN(**kwargs)

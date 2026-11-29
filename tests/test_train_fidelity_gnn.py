"""FidelityGNN's training: Eq. 1 labels per device, the paper's stratified split, and a
smoke run whose checkpoint the algorithm's GNN predictor loads."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from source.algorithm.heuristic.fidelity_gnn import FidelityGNN
from source.algorithm.learning.fidelity_dataset import device_names, label, matrix_devices, stratified_split
from source.algorithm.learning.workloads import VALIDATION_SEEDS, build_workload, load_matrix, sample_config
from source.flow.input.benchmark_circuits import load_benchmark_circuit

ROOT = Path(__file__).resolve().parents[1]


def test_labels_are_eq1_on_devices_the_circuit_fits():
    classes = matrix_devices()
    names = device_names(classes)
    small, wide = label(load_benchmark_circuit("ghz", 3), tuple(classes)), label(load_benchmark_circuit("ghz", 6), tuple(classes))
    assert all(0.0 < v < 1.0 for v in small)
    assert [math.isnan(v) for v in wide] == [name != "fake_jakarta" for name in names]  # only jakarta has 7 qubits


def test_split_is_stratified_70_30_then_80_20():
    labels = np.random.default_rng(0).random((1000, 3))
    train, val, test = stratified_split(labels)
    assert len(set(train) | set(val) | set(test)) == 1000 and not set(train) & set(test) and not set(val) & set(test)
    assert len(test) == pytest.approx(300, abs=10) and len(val) == pytest.approx(140, abs=10)
    quality = labels.mean(axis=1)
    assert quality[test].mean() == pytest.approx(quality.mean(), abs=0.02)


def test_smoke_training_saves_a_model_the_gnn_predictor_runs(tmp_path):
    out = tmp_path / "fgnn"
    completed = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "train" / "fidelity_gnn.py"), "--smoke", "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    for name in ("model.pt", "dataset.pt", "train_log.csv", "test_metrics.csv", "train_config.json"):
        assert (out / name).is_file()
    record = json.loads((out / "train_config.json").read_text())
    assert set(record["test_metrics"]) == {*record["device_names"], "overall"}

    jobs, machines = build_workload(sample_config(VALIDATION_SEEDS[0], load_matrix(), max_jobs=8))
    algorithm = FidelityGNN(predictor="gnn", model_path=str(out / "model.pt"))
    result = algorithm.execute(jobs, machines)
    assert set(result) == set(jobs) and set(algorithm.predictions) == set(jobs)

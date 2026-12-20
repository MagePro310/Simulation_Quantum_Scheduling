"""FidelityGNN's training: Eq. 1 labels per device, the paper's stratified split, and a
smoke run whose checkpoint the algorithm's GNN predictor loads."""

import json
import math
import subprocess
import sys

import numpy as np
import pytest

from qsched.algorithms.learned.fidelity_gnn import FidelityGNN
from qsched.algorithms.learned.ml.fidelity_dataset import label, matrix_devices, stratified_split
from qsched.algorithms.learned.ml.workloads import (
    VALIDATION_SEEDS,
    build_workload,
    load_training_workloads,
    sample_config,
)
from qsched.matrix import machine_capacity
from qsched.paths import PROJECT_ROOT
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit


def test_labels_are_eq1_on_devices_the_circuit_fits():
    classes = matrix_devices()
    small, wide = label(load_benchmark_circuit("ghz", 3), tuple(classes)), label(load_benchmark_circuit("ghz", 6), tuple(classes))
    assert all(0.0 < v < 1.0 for v in small)
    assert [math.isnan(v) for v in wide] == [machine_capacity(c) < 6 for c in classes]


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
        [sys.executable, str(PROJECT_ROOT / "experiments" / "train" / "fidelity_gnn.py"), "--smoke", "--out", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    for name in ("model.pt", "dataset.pt", "train_log.csv", "test_metrics.csv", "train_config.json"):
        assert (out / name).is_file()
    record = json.loads((out / "train_config.json").read_text())
    assert set(record["test_metrics"]) == {*record["device_names"], "overall"}

    jobs, machines = build_workload(sample_config(VALIDATION_SEEDS[0], load_training_workloads(), max_jobs=8))
    algorithm = FidelityGNN(predictor="gnn", model_path=str(out / "model.pt"))
    result = algorithm.execute(jobs, machines)
    assert set(result) == set(jobs) and set(algorithm.predictions) == set(jobs)

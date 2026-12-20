"""QFOR's training script: smoke mode trains a policy the QFOR algorithm loads, and
training never touches an evaluation seed."""

import json
import subprocess
import sys

import pytest

from qsched.algorithms.learned.ml.workloads import (
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    build_workload,
    check_disjoint,
    evaluation_seeds,
    load_matrix,
    load_training_workloads,
    sample_config,
)
from qsched.algorithms.learned.qfor import QFOR
from qsched.paths import PROJECT_ROOT


def test_training_and_validation_seeds_avoid_every_evaluation_seed():
    matrix = load_matrix()
    assert evaluation_seeds(matrix)  # the matrix's suites
    check_disjoint(list(TRAIN_SEEDS) + list(VALIDATION_SEEDS), matrix)
    assert not set(TRAIN_SEEDS) & set(VALIDATION_SEEDS)
    with pytest.raises(ValueError):
        check_disjoint([TRAIN_SEEDS[0], 1], matrix)


def test_a_seed_is_one_reproducible_training_workload():
    workloads = load_training_workloads()
    config = sample_config(TRAIN_SEEDS[0], workloads, max_jobs=8)
    assert config == sample_config(TRAIN_SEEDS[0], workloads, max_jobs=8)
    assert config["workload"]["benchmark"] in workloads["benchmarks"]
    assert config["machines"] in [list(m) for m in workloads["machine_sets"].values()]
    assert config["workload"]["generator"]["num_jobs"] <= 8

    jobs, machines = build_workload(config)
    largest = max(m.capacity for m in machines.values())
    assert all(j.job_info.num_qubits <= largest for j in jobs.values())  # mandatory cut applied


def test_smoke_training_saves_a_policy_qfor_runs(tmp_path):
    out = tmp_path / "qfor"
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "experiments" / "train" / "qfor.py"), "--smoke", "--out", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    for name in ("model.zip", "last.zip", "train_log.csv", "train_config.json"):
        assert (out / name).is_file()
    record = json.loads((out / "train_config.json").read_text())
    assert record["algorithm"] == "QFOR" and record["train_seeds"][0] == TRAIN_SEEDS[0]
    assert "best_validation" in record and record["dependency_versions"]

    jobs, machines = build_workload(sample_config(VALIDATION_SEEDS[0], load_training_workloads(), max_jobs=8))
    algorithm = QFOR(model_path=str(out / "model.zip"))
    result = algorithm.execute(jobs, machines)
    assert set(result) == set(jobs)
    assert all(job.assigned_machine in machines for job in result.values())

"""The training workloads: reproducible per seed, and never drawn from an evaluation seed."""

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

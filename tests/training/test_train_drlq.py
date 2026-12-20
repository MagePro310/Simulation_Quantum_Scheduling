"""DRLQ's Rainbow learner (C51 projection, n-step returns, prioritized replay) and its
training script: smoke mode trains a network the DRLQ algorithm loads."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from qsched.algorithms.learned.drlq import DRLQ
from qsched.algorithms.learned.ml.rainbow import NStepBuffer, PrioritizedReplay, RainbowConfig, RainbowLearner
from qsched.algorithms.learned.ml.workloads import (
    VALIDATION_SEEDS,
    build_workload,
    load_training_workloads,
    sample_config,
)
from qsched.paths import PROJECT_ROOT


def _learner(**overrides) -> RainbowLearner:
    return RainbowLearner(4, 3, RainbowConfig(**overrides), seed=0)


def test_projection_keeps_probability_mass_and_shifts_by_the_reward():
    learner = _learner()
    support = learner.online.support
    point = torch.zeros(2, learner.online.atoms)
    point[:, 4] = 1.0  # all mass on one atom z_4
    rewards, discounts = torch.tensor([0.0, 100.0]), torch.tensor([1.0, 0.0])
    projected = learner._project(point, rewards, discounts)

    assert torch.allclose(projected.sum(dim=1), torch.ones(2))
    assert projected[0, 4] == pytest.approx(1.0)  # r = 0, discount 1: unchanged
    assert projected[1, -1] == pytest.approx(1.0)  # clipped at v_max (terminal, r = 100)
    mean = (learner._project(point[:1], torch.tensor([0.5]), torch.tensor([0.9])) * support).sum()
    assert mean == pytest.approx(0.5 + 0.9 * support[4].item(), abs=1e-5)  # expectation preserved inside the support


def test_n_step_returns_discount_and_flush_at_the_episode_end():
    buffer = NStepBuffer(n=3, gamma=0.5)
    assert buffer.push("s0", 0, 1.0, "s1", False, False) == []
    assert buffer.push("s1", 1, 2.0, "s2", False, False) == []
    (first,) = buffer.push("s2", 2, 4.0, "s3", False, False)
    assert first == ("s0", 0, 1.0 + 0.5 * 2.0 + 0.25 * 4.0, "s3", 0.125)  # bootstraps with gamma^3

    ready = buffer.push("s3", 3, 8.0, "s4", True, False)  # terminal: flush with discount 0
    assert [(t[0], t[2], t[4]) for t in ready] == [("s1", 2.0 + 2.0 + 2.0, 0.0), ("s2", 4.0 + 4.0, 0.0), ("s3", 8.0, 0.0)]


def test_prioritized_replay_samples_high_priority_transitions_more_often():
    replay = PrioritizedReplay(8, obs_dim=1, alpha=1.0, eps=0.0, rng=np.random.default_rng(0))
    for i in range(4):
        replay.add(np.zeros(1), i, 0.0, np.zeros(1), 0.0)
    replay.update(np.arange(4), np.array([1.0, 1.0, 1.0, 97.0]))
    index, weights = replay.sample(2000, beta=0.5)
    assert np.mean(index == 3) > 0.9
    assert weights.max() == pytest.approx(1.0) and weights[index == 3].max() < 1.0  # frequent samples weigh less


def test_learner_moves_q_values_towards_a_constant_reward():
    learner = _learner(learning_starts=0, batch_size=8, train_freq=1, n_step=1, gamma=0.0, epsilon_steps=1)
    obs = np.zeros(4, dtype=np.float32)
    for _ in range(300):
        learner.observe(obs, 1, 5.0, obs, True, False)
    learner.online.eval()
    q = learner.online.q_values(torch.as_tensor(obs)[None])[0]
    assert q[1].item() == pytest.approx(5.0, abs=0.5)
    assert learner.greedy(obs) == 1


def test_one_network_per_cluster_size_of_the_matrix(tmp_path):
    from qsched.algorithms.learned.drlq import checkpoint_for
    from qsched.algorithms.learned.ml.drlq import cluster_sizes

    assert cluster_sizes() == [2, 3, 4, 6]
    assert checkpoint_for(tmp_path, 3) == tmp_path / "machines_3" / "model.pt"
    assert checkpoint_for(tmp_path / "x.pt", 3) == tmp_path / "x.pt"
    with pytest.raises(FileNotFoundError, match="--machines N"):
        DRLQ(model_path=str(tmp_path)).execute(*build_workload(sample_config(VALIDATION_SEEDS[0], load_training_workloads(), max_jobs=8)))


def test_smoke_training_saves_a_network_drlq_runs(tmp_path):
    out = tmp_path / "drlq"
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "experiments" / "train" / "drlq.py"), "--smoke", "--out", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    size = out / "machines_2"  # smoke trains the 2-machine network only
    for name in ("model.pt", "last.pt", "train_log.csv", "train_config.json"):
        assert (size / name).is_file()
    record = json.loads((size / "train_config.json").read_text())
    assert record["algorithm"] == "DRLQ" and record["num_machines"] == 2
    assert record["rainbow"]["n_step"] == 3 and record["rainbow"]["lr"] == 1e-3

    jobs, machines = build_workload(sample_config(VALIDATION_SEEDS[0], load_training_workloads(), max_jobs=8, num_machines=2))
    assert len(machines) == 2
    result = DRLQ(model_path=str(out)).execute(jobs, machines)  # picks machines_2/model.pt
    assert set(result) == set(jobs)
    assert all(job.assigned_machine in machines for job in result.values())

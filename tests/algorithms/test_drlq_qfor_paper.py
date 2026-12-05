"""DRLQ and QFOR follow their papers: QSimPy-style placement, one task per step, a
QNode too small for the task is a rescheduling attempt; DRLQ's Eq. 12 and QFOR's Eq. 17."""

import numpy as np
import pytest
import torch
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeJakartaV2

from helpers import cluster, scheduler_job
from qsched.algorithms.learned.drlq import DRLQ, d1cps
from qsched.algorithms.learned.ml.drlq import RainbowNetwork, save_checkpoint
from qsched.algorithms.learned.qfor import QFOR


def _jobs():
    return {"small": scheduler_job("small", 3, shots=256), "wide": scheduler_job("wide", 6, shots=256), "mid": scheduler_job("mid", 4, shots=256)}


@pytest.fixture(scope="module")
def drlq_env():
    return DRLQ().make_env(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2), max_machines=3)


def test_drlq_failure_requeues_with_eq12_penalty(drlq_env):
    env = drlq_env
    env.reset()
    assert env.tasks[env.current].name == "small"
    env.step(1)  # small -> jakarta
    assert env.tasks[env.current].name == "wide"
    _, reward, *_ = env.step(0)  # wide does not fit belem
    assert reward == pytest.approx(-10.0 * (1 + 0.1 * 1))
    assert env.tasks[env.current].name == "mid" and env.attempts[1] == 1
    _, reward, *_ = env.step(2)  # padding QNode
    assert reward == pytest.approx(-10.0 * (1 + 0.1 * 1))


def test_drlq_success_reward_is_inverse_completion_time(drlq_env):
    env = drlq_env
    env.reset()
    env.step(1)
    _, reward, *_ = env.step(1)  # wide behind small on jakarta
    _, _, wait, duration = env.placements[-1]
    assert wait == pytest.approx(env.placements[0][3])
    assert reward == pytest.approx(1.0 / (wait + duration))


def test_drlq_observation_is_rescaled_to_unit_interval(drlq_env):
    observation, _ = drlq_env.reset()
    assert observation.shape == (4 + 3 * 3,)
    assert np.all(observation >= -1.0) and np.all(observation <= 1.0)
    assert np.all(observation[-3:] == -1.0)  # padding QNode


def test_drlq_observation_separates_task_and_machine_widths(drlq_env):
    # With QSimPy's 500-qubit bound a 3- and a 6-qubit task differed by 0.012, and every
    # trained 4-machine policy ignored the width; the features must tell them apart.
    env = drlq_env
    env.reset()
    small = env.observation(0)  # 3 qubits
    wide = env.observation(1)   # 6 qubits
    assert wide[1] - small[1] == pytest.approx(0.6)
    belem, jakarta = small[4], small[7]  # QNode qubit features: 5 and 7 qubits
    assert jakarta - belem == pytest.approx(0.4)


def test_d1cps_includes_rep_delay():
    belem = cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2)["fake_belem"]
    assert 1.0 / d1cps(belem) > belem.rep_delay


def test_drlq_runs_a_checkpoint_and_falls_back_after_max_attempts(tmp_path, monkeypatch):
    torch.manual_seed(0)
    path = tmp_path / "drlq.pt"
    save_checkpoint(path, RainbowNetwork(4 + 3 * 3, 3), max_machines=3)
    jobs = _jobs()
    algorithm = DRLQ(model_path=str(path), max_attempts=2)
    result = algorithm.execute(jobs, cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2))
    capacity = {"fake_belem": 5, "fake_jakarta": 7}
    assert all(capacity[j.assigned_machine] >= j.job_info.num_qubits for j in result.values())
    assert all(a <= 2 for a in algorithm.attempts.values())
    # A policy that always picks the padding QNode: every task is forced after 2 attempts
    import qsched.algorithms.learned.ml.drlq as drlq_module
    monkeypatch.setattr(drlq_module, "load_policy", lambda p: (lambda obs: 2, 3))
    algorithm = DRLQ(max_attempts=2)
    algorithm.execute(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2))
    assert sorted(algorithm.forced) == ["mid", "small", "wide"]


def test_qfor_reward_combines_eq7_scores_and_time():
    env = QFOR(beta=0.5).make_env(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2), max_machines=2)
    env.reset()
    task = env.current
    data = env.tasks[task].data
    best = int(np.argmax(data["fidelity"]))
    score_best, score_other = env.fidelity_score(task, best), env.fidelity_score(task, 1 - best)
    assert score_best > score_other  # higher F_ij raises R_rf and R_rb
    _, reward, *_ = env.step(best)
    _, _, wait, duration = env.placements[-1]
    assert reward == pytest.approx(score_best - 0.5 * (wait + duration) / env.time_bound)
    assert env.observation_space.shape == (6 + 7 * 2,)


def test_qfor_failure_is_p_fail():
    env = QFOR().make_env(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2), max_machines=2)
    env.reset()
    env.step(0)
    _, reward, *_ = env.step(0)  # wide on belem
    assert reward == -1.0


def test_qfor_runs_a_ppo_policy(tmp_path):
    from stable_baselines3 import PPO

    env = QFOR().make_env(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2), max_machines=2)
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=4, n_epochs=1, seed=0, device="cpu")
    model.learn(total_timesteps=8)
    path = tmp_path / "qfor.zip"
    model.save(path)
    algorithm = QFOR(model_path=str(path))
    result = algorithm.execute(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2))
    capacity = {"fake_belem": 5, "fake_jakarta": 7}
    assert all(capacity[j.assigned_machine] >= j.job_info.num_qubits for j in result.values())


@pytest.mark.parametrize("algorithm", [DRLQ, QFOR])
def test_missing_model_says_so(algorithm, tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained"):
        algorithm(model_path=str(tmp_path / "none")).execute(_jobs(), cluster(fake_belem=FakeBelemV2, fake_jakarta=FakeJakartaV2))

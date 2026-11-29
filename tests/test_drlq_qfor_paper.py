"""DRLQ and QFOR follow their papers: QSimPy-style placement, one task per step, a
QNode too small for the task is a rescheduling attempt; DRLQ's Eq. 12 and QFOR's Eq. 17."""

import numpy as np
import pytest
import torch
from qiskit import QuantumCircuit

from source.algorithm.heuristic.drlq import DRLQ, d1cps
from source.algorithm.heuristic.qfor import QFOR
from source.algorithm.learning.drlq import RainbowNetwork, save_checkpoint
from source.flow.input.benchmark_circuits import load_benchmark_circuit
from source.models.job import JobInfo, SchedulerJobInfo
from source.models.machine import MachineCharacteristic
from source.simulator import FakeBelemV2, FakeJakartaV2


def _job(name, qubits):
    circuit = load_benchmark_circuit("ghz", qubits)
    return SchedulerJobInfo(job_information=JobInfo(
        job_name=name, circuit=circuit, num_qubits=qubits, shots=256, arrival_time=0.0,
    ))


def _jobs():
    return {"small": _job("small", 3), "wide": _job("wide", 6), "mid": _job("mid", 4)}


def _cluster():
    return {
        "fake_belem": MachineCharacteristic(name="fake_belem", quantum_machine=FakeBelemV2(), capacity=5),
        "fake_jakarta": MachineCharacteristic(name="fake_jakarta", quantum_machine=FakeJakartaV2(), capacity=7),
    }


@pytest.fixture(scope="module")
def drlq_env():
    return DRLQ().make_env(_jobs(), _cluster(), max_machines=3)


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


def test_d1cps_includes_rep_delay():
    belem = _cluster()["fake_belem"]
    assert 1.0 / d1cps(belem) > belem.rep_delay


def test_drlq_runs_a_checkpoint_and_falls_back_after_max_attempts(tmp_path, monkeypatch):
    torch.manual_seed(0)
    path = tmp_path / "drlq.pt"
    save_checkpoint(path, RainbowNetwork(4 + 3 * 3, 3), max_machines=3)
    jobs = _jobs()
    algorithm = DRLQ(model_path=str(path), max_attempts=2)
    result = algorithm.execute(jobs, _cluster())
    capacity = {"fake_belem": 5, "fake_jakarta": 7}
    assert all(capacity[j.assigned_machine] >= j.job_information.num_qubits for j in result.values())
    assert all(a <= 2 for a in algorithm.attempts.values())
    # A policy that always picks the padding QNode: every task is forced after 2 attempts
    import source.algorithm.learning.drlq as drlq_module
    monkeypatch.setattr(drlq_module, "load_policy", lambda p: (lambda obs: 2, 3))
    algorithm = DRLQ(max_attempts=2)
    algorithm.execute(_jobs(), _cluster())
    assert sorted(algorithm.forced) == ["mid", "small", "wide"]


def test_qfor_reward_combines_eq7_scores_and_time():
    env = QFOR(beta=0.5).make_env(_jobs(), _cluster(), max_machines=2)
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
    env = QFOR().make_env(_jobs(), _cluster(), max_machines=2)
    env.reset()
    env.step(0)
    _, reward, *_ = env.step(0)  # wide on belem
    assert reward == -1.0


def test_qfor_runs_a_ppo_policy(tmp_path):
    from stable_baselines3 import PPO

    env = QFOR().make_env(_jobs(), _cluster(), max_machines=2)
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=4, n_epochs=1, seed=0, device="cpu")
    model.learn(total_timesteps=8)
    path = tmp_path / "qfor.zip"
    model.save(path)
    algorithm = QFOR(model_path=str(path))
    result = algorithm.execute(_jobs(), _cluster())
    capacity = {"fake_belem": 5, "fake_jakarta": 7}
    assert all(capacity[j.assigned_machine] >= j.job_information.num_qubits for j in result.values())


@pytest.mark.parametrize("algorithm", [DRLQ, QFOR])
def test_missing_model_says_so(algorithm, tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained"):
        algorithm(model_path=str(tmp_path / "none")).execute(_jobs(), _cluster())

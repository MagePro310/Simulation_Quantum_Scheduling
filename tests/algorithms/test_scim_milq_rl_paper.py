"""SCIM_MILQ_RL follows its paper: a PPO agent cuts, moves and swaps jobs of an FFD
timeslot schedule. Its reward is the paper's R = -(mu P_max + nu sum f) (Eq. 11) with
reward="cost", and by default the relative cost each step saves ("improvement")."""

import numpy as np
import pytest
from qiskit import QuantumCircuit

from helpers import abstract_machines
from qsched.algorithms.learned.ml.scim_env import CUT, INFEASIBLE_TERMINATION, MOVE, SWAP, TERMINATE
from qsched.algorithms.learned.scim_milq_rl import SCIM_MILQ_RL
from qsched.core.job import JobInfo, SchedulerJobInfo


def _jobs():
    jobs = {}
    for name, qubits, depth in [("a", 4, 20), ("b", 2, 10), ("c", 3, 30)]:
        circuit = QuantumCircuit(qubits)
        for _ in range(depth):  # 'a' is two independent pairs, so it cuts [2, 2] for free
            for q in range(0, qubits - 1, 2 if name == "a" else 1):
                circuit.cx(q, q + 1)
        circuit.measure_all()
        jobs[name] = SchedulerJobInfo(job_info=JobInfo(
            job_name=name, circuit=circuit, num_qubits=qubits, shots=128, arrival_time=0.0,
        ))
    return jobs


def _env(**kwargs):
    return SCIM_MILQ_RL(max_jobs=8, max_slots=16, **kwargs).make_env(_jobs(), abstract_machines(5, 4))


def _index(env, name):
    names = [env.core._proxies[pid].name for machine in env.schedule.machines for slot in machine for pid in slot]
    return names.index(name)


def test_episode_starts_feasible_and_rewards_eq11():
    env = _env(mu=0.5, nu=5.0, reward="cost")
    observation, _ = env.reset()
    assert env.feasible()
    _, reward, terminated, truncated, info = env.step(np.array([SWAP, 0, 0, 0]))
    assert info["valid"] and not terminated and not truncated
    p_max, noise = observation
    assert reward == pytest.approx(-(0.5 * p_max + 5.0 * noise))


def test_invalid_action_is_penalised_and_infeasible_termination_is_fatal():
    env = _env(reward="cost")
    observation, _ = env.reset()
    _, reward, _, _, info = env.step(np.array([MOVE, 7, 0, 0]))  # no job 7
    assert not info["valid"]
    assert reward == pytest.approx(-(0.5 * observation[0] + 5.0 * observation[1]) * 5.0)
    # Pile every job into timeslot 0 of the 4-qubit machine, then terminate
    first_slot_of_m1 = len(env.schedule.machines[0])
    for name in ("a", "b", "c"):
        env.step(np.array([MOVE, _index(env, name), 0, first_slot_of_m1]))
    assert not env.feasible()
    _, reward, terminated, _, _ = env.step(np.array([TERMINATE, 0, 0, 0]))
    assert terminated and reward == INFEASIBLE_TERMINATION


def test_paper_reward_makes_terminating_at_once_the_best_return():
    # Eq. 11 charges the whole cost every step, so even a free edit lowers the return:
    # the reason the default reward is "improvement" (a trained agent stopped at step 1).
    env = _env(reward="cost")
    env.reset()
    _, stop_now, *_ = env.step(np.array([TERMINATE, 0, 0, 0]))
    env.reset()
    _, swap, *_ = env.step(np.array([SWAP, 0, 0, 0]))
    _, stop, *_ = env.step(np.array([TERMINATE, 0, 0, 0]))
    assert stop_now > swap + stop


def _cost(env):
    p_max, noise = env._observation()
    return 0.5 * p_max + 5.0 * noise


def test_improvement_reward_sums_to_the_relative_cost_saved():
    env = _env()
    env.reset()
    start = _cost(env)
    total = 0.0
    actions = (
        lambda: [SWAP, 0, 1, 0],
        lambda: [CUT, _index(env, "a"), 2, 0],  # indices change after each edit
        lambda: [SWAP, 0, 2, 0],
        lambda: [TERMINATE, 0, 0, 0],
    )
    for action in actions:
        _, reward, _, _, info = env.step(np.array(action()))
        assert info["valid"]
        total += reward
    assert env.feasible()
    assert total == pytest.approx((start - _cost(env)) / start)


def test_improvement_reward_charges_invalid_actions_and_ignores_infeasible_states():
    env = _env()
    env.reset()
    _, reward, _, _, info = env.step(np.array([MOVE, 7, 0, 0]))  # no job 7
    assert not info["valid"] and reward == pytest.approx(-0.01)
    first_slot_of_m1 = len(env.schedule.machines[0])
    rewards = []
    for name in ("a", "b", "c"):  # piles every job into one timeslot: infeasible
        _, reward, *_ = env.step(np.array([MOVE, _index(env, name), 0, first_slot_of_m1]))
        rewards.append(reward)
    assert not env.feasible()
    assert rewards[-1] == 0.0  # what execute would return is still the last feasible schedule


def test_cut_replaces_a_root_job_by_its_pieces_once():
    env = _env()
    env.reset()
    _, _, _, _, info = env.step(np.array([CUT, _index(env, "a"), 2, 0]))
    assert info["valid"] and env.cuts == {"a": [2, 2]}
    names = {env.core._proxies[pid].name for machine in env.schedule.machines for slot in machine for pid in slot}
    assert {"a_sub_A", "a_sub_B"} <= names and "a" not in names
    _, _, _, _, info = env.step(np.array([CUT, _index(env, "a_sub_A"), 2, 0]))
    assert not info["valid"]  # pieces are not re-cut
    _, _, _, _, info = env.step(np.array([CUT, _index(env, "b"), 1, 0]))
    assert not info["valid"]  # both pieces need two qubits


@pytest.fixture(scope="module")
def policy_path(tmp_path_factory):
    from stable_baselines3 import PPO

    env = _env(max_steps=20)
    model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, seed=0, device="cpu")
    model.learn(total_timesteps=16)
    path = tmp_path_factory.mktemp("rl") / "model.zip"
    model.save(path)
    return path


def test_rollout_returns_a_feasible_schedule_deterministically(policy_path):
    def run():
        algorithm = SCIM_MILQ_RL(model_path=str(policy_path), max_jobs=8, max_slots=16, max_steps=20)
        result = algorithm.execute(_jobs(), abstract_machines(5, 4))
        return algorithm, result

    algorithm, first = run()
    _, second = run()
    machines = abstract_machines(5, 4)
    assert all(job.assigned_machine in machines for job in first.values())
    for machine in machines:
        orders = {}
        for _name, job in first.items():
            if job.assigned_machine == machine:
                orders.setdefault(job.dispatch_order, []).append(job.job_info.num_qubits)
        assert all(sum(widths) <= machines[machine].capacity for widths in orders.values())
    assert {n: (j.assigned_machine, j.dispatch_order) for n, j in first.items()} == {
        n: (j.assigned_machine, j.dispatch_order) for n, j in second.items()
    }
    assert 1 <= algorithm.steps <= 20


def test_action_masks_allow_only_jobs_slots_and_cut_sizes_of_the_schedule():
    env = _env()
    env.reset()
    n_jobs = sum(len(slot) for machine in env.schedule.machines for slot in machine)
    n_slots = sum(len(machine) for machine in env.schedule.machines)
    masks = env.action_masks()
    kinds, jobs, second, slots = np.split(masks, np.cumsum(env.action_space.nvec)[:-1])
    assert kinds.all()
    assert jobs.sum() == n_jobs and jobs[:n_jobs].all()
    assert slots.sum() == n_slots and slots[:n_slots].all()
    # j: a job index for Swap, or a cut size 2..n-2 of the widest job (4 qubits: size 2)
    assert set(np.flatnonzero(second)) == set(range(n_jobs)) | {2}
    # Every unmasked Move and Swap is valid (dimensions are masked independently)
    for i in np.flatnonzero(jobs):
        for t in np.flatnonzero(slots):
            env.reset()
            assert env.step(np.array([MOVE, i, 0, t]))[4]["valid"]
        for j in np.flatnonzero(second[:n_jobs]):
            env.reset()
            assert env.step(np.array([SWAP, i, j, 0]))[4]["valid"]


@pytest.fixture(scope="module")
def masked_policy_path(tmp_path_factory):
    from sb3_contrib import MaskablePPO

    env = _env(max_steps=20)
    model = MaskablePPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, seed=0, device="cpu")
    model.learn(total_timesteps=16)
    path = tmp_path_factory.mktemp("rl_masked") / "model.zip"
    model.save(path)
    return path


def test_masked_policy_loads_as_maskable_and_takes_only_unmasked_actions(masked_policy_path, policy_path):
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import PPO

    from qsched.algorithms.learned.scim_milq_rl import _is_masked

    assert _is_masked(masked_policy_path) and not _is_masked(policy_path)
    algorithm = SCIM_MILQ_RL(model_path=str(masked_policy_path), max_jobs=8, max_slots=16, max_steps=20)
    algorithm.prepare()
    assert isinstance(algorithm._policy, MaskablePPO)
    env = algorithm.make_env(_jobs(), abstract_machines(5, 4))
    observation, _ = env.reset()
    for _ in range(20):
        masks = env.action_masks()
        action, _ = algorithm._predict(algorithm._policy, observation, env)
        bounds = np.cumsum(env.action_space.nvec)[:-1]
        for dimension, index in zip(np.split(masks, bounds), action, strict=True):
            assert dimension[int(index)]
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    plain = SCIM_MILQ_RL(model_path=str(policy_path), max_jobs=8, max_slots=16)
    plain.prepare()
    assert isinstance(plain._policy, PPO) and not isinstance(plain._policy, MaskablePPO)


def test_policy_for_another_action_space_is_rejected(policy_path):
    with pytest.raises(ValueError, match="max_jobs"):
        SCIM_MILQ_RL(model_path=str(policy_path), max_jobs=9, max_slots=16).execute(_jobs(), abstract_machines(5, 4))


def test_missing_policy_says_so(tmp_path):
    with pytest.raises(FileNotFoundError, match="no trained policy"):
        SCIM_MILQ_RL(model_path=str(tmp_path / "none.zip")).execute(_jobs(), abstract_machines(5, 4))


@pytest.mark.parametrize("content", ["not a zip", "zip without data", "data not json"])
def test_file_that_is_not_a_checkpoint_says_so(tmp_path, content):
    import zipfile

    path = tmp_path / "model.zip"
    if content == "not a zip":
        path.write_text("hello")
    else:
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("other" if content == "zip without data" else "data", "{not json")
    with pytest.raises(ValueError, match="not a Stable-Baselines3 checkpoint"):
        SCIM_MILQ_RL(model_path=str(path)).execute(_jobs(), abstract_machines(5, 4))

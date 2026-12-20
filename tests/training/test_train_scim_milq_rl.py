"""SCIM_MILQ_RL's training: workload environments within the action space, the
validation rollout as execute() runs it, and a smoke run whose policy the algorithm loads."""

import json
import subprocess
import sys

from qsched.algorithms.learned.ml.scim_env import TERMINATE, rollout, workload_env
from qsched.algorithms.learned.ml.workloads import (
    TRAIN_SEEDS,
    VALIDATION_SEEDS,
    build_workload,
    load_training_workloads,
    sample_config,
)
from qsched.algorithms.learned.scim_milq_rl import SCIM_MILQ_RL
from qsched.paths import PROJECT_ROOT


def test_workload_env_respects_the_action_space():
    env = workload_env(TRAIN_SEEDS[0], max_workload_jobs=8)
    assert env is not None and env.workload["jobs"] <= 128
    assert list(env.action_space.nvec) == [4, 128, 128, 1024]
    assert workload_env(TRAIN_SEEDS[0], max_jobs=1, max_workload_jobs=8) is None  # more jobs than max_jobs


def test_rollout_of_an_immediate_terminate_keeps_the_ffd_start():
    env = workload_env(TRAIN_SEEDS[0], max_workload_jobs=8)
    result = rollout(env, lambda observation, masks: [TERMINATE, 0, 0, 0])
    assert result["steps"] == 1 and result["cost_ratio"] == 1.0 and result["fell_back"] == 0.0


def test_smoke_training_saves_a_policy_scim_milq_rl_runs(tmp_path):
    out = tmp_path / "scim"
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "experiments" / "train" / "scim_milq_rl.py"), "--smoke", "--out", str(out)],
        cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    for name in ("model.zip", "last.zip", "train_log.csv", "train_config.json"):
        assert (out / name).is_file()
    assert json.loads((out / "train_config.json").read_text())["algorithm"] == "SCIM_MILQ_RL"

    jobs, machines = build_workload(sample_config(VALIDATION_SEEDS[0], load_training_workloads(), max_jobs=8))
    result = SCIM_MILQ_RL(model_path=str(out / "model.zip"), max_steps=50).execute(jobs, machines)
    assert all(job.assigned_machine in machines for job in result.values())

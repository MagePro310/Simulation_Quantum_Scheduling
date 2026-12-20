"""The run store: each different run is simulated once, and every experiment that uses it gets its row."""

import sys
from collections import Counter

import pytest

from qsched.matrix import load_matrix
from qsched.paths import EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "run"))  # the run scripts import each other by module name
import collect
import run_experiments
import run_store

CONFIG = {"workload": {"benchmark": "ghz", "generator": {"num_jobs": 2, "min_qubits": 2, "max_qubits": 3}},
          "machines": ["FakeBelemV2"], "execution": {"seed": 1}}


@pytest.fixture(scope="module")
def full():
    return run_experiments.expand(load_matrix(), "full")


def _with(section, **settings):
    return {**CONFIG, section: {**CONFIG.get(section, {}), **settings}}


def _result(key, status="SUCCESS", commit="abc", **values):
    return {"run_key": key, "process_status": status, "git_commit": commit, "workers": "1", "host": "h", **values}


def _runs(*keys):
    return [{"run_key": key, "run_id": f"e__{i}", "coordinates": {"experiment": "e"}} for i, key in enumerate(keys)]


def _pending(runs, stored, *, retry_failed=True, other_commits="refuse"):
    found = run_experiments.pending_runs(
        runs, {row["run_key"]: row for row in stored}, "abc", retry_failed=retry_failed, other_commits=other_commits
    )
    return [run["run_key"] for run in found]


def test_a_setting_written_out_at_its_default_is_the_same_run():
    key = run_store.run_key("FFD", CONFIG)
    assert run_store.run_key("FFD", _with("execution", crosstalk_factor=2.0, queue_policy="strict")) == key
    assert run_store.run_key("FFD", _with("execution", timeout=9)) == key  # limits the process, not the result
    assert run_store.run_key("FFD", _with("batch", auto_compare=False)) == key


def test_whatever_changes_a_result_is_another_run():
    changed = [
        ("LPT", CONFIG), ("FFD", _with("execution", seed=2)), ("FFD", _with("execution", crosstalk_factor=3.0)),
        ("FFD", _with("scheduling", max_subexperiments=1296)), ("FFD", {**CONFIG, "machines": ["FakeQuitoV2"]}),
    ]
    keys = {run_store.run_key(*identity) for identity in [("FFD", CONFIG), *changed]}
    assert len(keys) == len(changed) + 1


def test_the_full_suite_simulates_the_default_setting_of_its_sweeps_once(full):
    shared = {key for key, uses in Counter(run["run_key"] for run in full).items() if uses == 3}
    assert len(shared) == 60 * 32  # S2 x {ghz, dj} x 30 seeds, in rq1_rq2_rq4, rq2_crosstalk and rq5_policies
    assert len(run_store.unique_runs(full)) == len(full) - 2 * len(shared)
    assert len({run["run_id"] for run in full}) == len(full)


def test_the_two_cut_budgets_share_no_run(full):
    cnot4 = run_experiments.expand(load_matrix(EXPERIMENTS_DIR / "matrix_cnot4.yaml"), "full")
    assert not {run["run_key"] for run in full} & {run["run_key"] for run in cnot4}


def test_only_missing_and_failed_runs_are_pending_each_once():
    runs = _runs("new", "ok", "failed", "new")
    stored = [_result("ok"), _result("failed", status="FAILED")]
    assert _pending(runs, stored) == ["new", "failed"]
    assert _pending(runs, stored, retry_failed=False) == ["new"]


def test_runs_of_another_commit_are_never_reused_silently():
    runs, stored = _runs("old", "ok"), [_result("old", commit="before"), _result("ok")]
    with pytest.raises(ValueError, match="before"):
        _pending(runs, stored)
    assert _pending(runs, stored, other_commits="rerun") == ["old"]
    assert _pending(runs, stored, other_commits="reuse") == []
    assert _pending(_runs("ok"), stored) == []  # an old run the suite does not use is no obstacle


def test_the_store_keeps_the_last_attempt_and_admits_one_writer(tmp_path):
    store = run_store.RunStore(tmp_path / "store")
    assert store.rows() == {}
    store.append(_result("k", status="FAILED"))
    store.append(_result("k", makespan="1.5"))
    assert (store.rows()["k"]["process_status"], store.rows()["k"]["makespan"]) == ("SUCCESS", "1.5")
    with store.locked(), pytest.raises(RuntimeError, match="another"), run_store.RunStore(store.root).locked():
        pass


def test_collect_gives_a_shared_result_to_every_experiment_with_its_own_coordinates(full):
    key = next(key for key, uses in Counter(run["run_key"] for run in full).items() if uses == 3)
    runs = [run for run in full if run["run_key"] == key]
    missing = next(run for run in full if run["run_key"] != key)
    rows = collect.collect([*runs, missing], {key: _result(key, makespan="1.5", seed="0")})
    assert [row["experiment"] for row in rows] == ["rq1_rq2_rq4", "rq2_crosstalk", "rq5_policies"]
    assert {row["makespan"] for row in rows} == {"1.5"}
    assert len({(row["run_id"], row["factors"]) for row in rows}) == 3
    assert {row["seed"] for row in rows} == {runs[0]["coordinates"]["seed"]}  # also for a run without a result


@pytest.mark.parametrize(("flags", "exit_code"), [([], 1), (["--mixed-commits"], 0)])
def test_collect_refuses_to_mix_commits_unless_told(tmp_path, monkeypatch, flags, exit_code):
    store = run_store.RunStore(tmp_path / "store")
    for i, run in enumerate(run_experiments.expand(load_matrix(), "smoke")[:2]):
        store.append(_result(run["run_key"], commit=f"c{i}"))
    out = tmp_path / "view"
    monkeypatch.setattr(sys, "argv", ["collect.py", "--suite", "smoke", "--store", str(store.root),
                                      "--out", str(out), *flags])
    assert collect.main() == exit_code
    assert (out / "runs.csv").exists() == (out / "matrix.yaml").exists() == (exit_code == 0)

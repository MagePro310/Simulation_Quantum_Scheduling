"""The run store: each different run is simulated once, and every experiment that uses it gets its row."""

import sys
from collections import Counter

import pytest
import yaml

from qsched.matrix import load_matrix
from qsched.paths import ANALYSIS_PATH, EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "run"))  # the run scripts import each other by module name
import collect
import estimate_time
import run_experiments
import run_store

CONFIG = {"workload": {"benchmark": "ghz", "generator": {"num_jobs": 2, "min_qubits": 2, "max_qubits": 3}},
          "machines": ["FakeBelemV2"], "execution": {"seed": 1}}


def _analysis():
    return yaml.safe_load(ANALYSIS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def full():
    """Every run of the experiments, as collect.py reads them."""
    matrix = load_matrix()
    return run_experiments.expand(matrix, "full", collect.experiments_of(_analysis(), matrix, "full"))


def _with(section, **settings):
    return {**CONFIG, section: {**CONFIG.get(section, {}), **settings}}


def _result(key, status="SUCCESS", commit="abc", **values):
    return {"run_key": key, "process_status": status, "git_commit": commit, "workers": "1", "host": "h", **values}


def _runs(*keys):
    return [{"run_key": key, "run_id": f"e__{i}", "coordinates": {"experiment": "e"}} for i, key in enumerate(keys)]


def _pending(runs, stored, *, retry_failed=True, other_commits="refuse", rerun=None):
    found = run_experiments.pending_runs(
        runs, {row["run_key"]: row for row in stored}, "abc", retry_failed=retry_failed, other_commits=other_commits,
        rerun=rerun,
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


def test_the_experiments_read_exactly_the_runs_the_full_suite_generates(full):
    generated = run_experiments.expand(load_matrix(), "full")
    assert {run["run_key"] for run in generated} == {run["run_key"] for run in full}
    assert len(run_store.unique_runs(generated)) == 39760


def test_experiments_share_the_runs_at_the_default_settings(full):
    uses = Counter(run["run_key"] for run in full)
    thrice = {key for key, n in uses.items() if n == 3}
    assert len(thrice) == 2 * 20 * 28  # mixed x {ghz, grover} x 20 seeds: composite, transpiler and one more
    assert len({run["run_id"] for run in full}) == len(full)


@pytest.mark.parametrize(("suite", "runs"), [("smoke", 56), ("check", 2016), ("latency", 700), ("placement", 3880), ("latency_added", 750)])
def test_the_size_of_the_other_suites(suite, runs):
    assert len(run_store.unique_runs(run_experiments.expand(load_matrix(), suite))) == runs


def test_only_missing_and_failed_runs_are_pending_each_once():
    runs = _runs("new", "ok", "failed", "new")
    stored = [_result("ok"), _result("failed", status="FAILED")]
    assert _pending(runs, stored) == ["new", "failed"]
    assert _pending(runs, stored, retry_failed=False) == ["new"]


def test_a_run_whose_engine_lost_jobs_is_pending_again():
    # stored as SUCCESS before run_experiments.py recorded lost jobs as FAILED (Aer failing a batch)
    lost = _result("lost", failed_jobs="6", rejected_jobs="0", blocked_jobs="0")
    rejected = _result("rejected", failed_jobs="2", rejected_jobs="2", blocked_jobs="0")  # PreSchedule's, kept
    blocked = _result("blocked", failed_jobs="0", rejected_jobs="0", blocked_jobs="1")
    assert _pending(_runs("lost", "rejected", "blocked"), [lost, rejected, blocked]) == ["lost", "blocked"]
    assert run_store.lost_jobs(lost) == 6 and run_store.lost_jobs(_result("old")) == 0


def test_runs_of_another_commit_are_never_reused_silently():
    runs, stored = _runs("old", "ok"), [_result("old", commit="before"), _result("ok")]
    with pytest.raises(ValueError, match="before"):
        _pending(runs, stored)
    assert _pending(runs, stored, other_commits="rerun") == ["old"]
    assert _pending(runs, stored, other_commits="reuse") == []
    assert _pending(_runs("ok"), stored) == []  # an old run the suite does not use is no obstacle


def test_runs_a_fix_affects_are_computed_again_by_run_id_and_only_once():
    runs = _runs("a", "b", "c", "b")  # run ids e__0 ... e__3: b's second id matches too
    stored = [_result("a", commit="before"), _result("b", commit="before"), _result("c")]
    assert _pending(runs, stored, other_commits="reuse", rerun="__3$") == ["b"]
    assert _pending(runs, stored, other_commits="reuse", rerun="__2$") == []  # c is of this commit already
    with pytest.raises(ValueError, match="1 of these runs"):
        _pending(runs, stored, rerun="__3$")
    assert _pending(runs, stored, rerun="__[013]$") == ["a", "b"]
    with pytest.raises(ValueError, match="matches no run id"):
        _pending(runs, stored, other_commits="reuse", rerun="nothing")


def test_the_store_keeps_the_last_attempt_and_admits_one_writer(tmp_path):
    store = run_store.RunStore(tmp_path / "store")
    assert store.rows() == {}
    store.append(_result("k", status="FAILED"))
    store.append(_result("k", makespan="1.5"))
    assert (store.rows()["k"]["process_status"], store.rows()["k"]["makespan"]) == ("SUCCESS", "1.5")
    with store.locked(), pytest.raises(RuntimeError, match="another"), run_store.RunStore(store.root).locked():
        pass


def test_collect_gives_a_shared_result_to_every_experiment_with_its_own_coordinates(full):
    key = next(run["run_key"] for run in full if run["run_id"].startswith("transpiler__mixed__ghz__optimization_level-1__"))
    runs = [run for run in full if run["run_key"] == key]
    missing = next(run for run in full if run["run_key"] != key)
    rows = collect.collect([*runs, missing], {key: _result(key, makespan="1.5", seed="0")})
    assert [row["experiment"] for row in rows] == ["composite", "transpiler", "crosstalk_mixed"]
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
    assert (out / "runs.csv").exists() == (out / "study.yaml").exists() == (exit_code == 0)


def test_every_algorithm_is_in_one_group():
    matrix, analysis = load_matrix(), _analysis()
    collect.check_analysis(analysis, matrix)
    with pytest.raises(ValueError, match="LPT"):
        collect.check_analysis({**analysis, "algorithm_groups": {**analysis["algorithm_groups"], "twice": ["LPT"]}}, matrix)
    with pytest.raises(ValueError, match="Nobody"):
        collect.check_analysis({**analysis, "extra_groups": {"new": ["Nobody"]}}, matrix)


@pytest.mark.parametrize(
    ("suite", "extended", "new"),
    [("full_added", "full", 2840), ("check_added", "check", 144), ("costs_added", "costs", 800)],
)
def test_a_suite_with_added_algorithms_reuses_every_run_of_the_one_it_extends(suite, extended, new):
    """Only MTMB and QCRAFT_Shotwise are simulated; `costs_added` shares its default settings with `full_added`."""
    def keys(name):
        return {run["run_key"]: run["algorithm"] for run in run_experiments.expand(load_matrix(), name)}

    wider, stored = keys(suite), keys(extended)
    assert stored.keys() <= wider.keys()
    if suite == "costs_added":
        stored |= keys("full_added")
    added = {key: algorithm for key, algorithm in wider.items() if key not in stored}
    assert len(added) == new and set(added.values()) == {"MTMB", "QCRAFT_Shotwise"}


def test_added_algorithms_join_the_groups_and_pairs_of_their_own_suites_only():
    matrix, analysis = load_matrix(), _analysis()
    assert collect.with_additions(analysis, matrix, "full") == (analysis, matrix)
    for suite in ("full_added", "check_added", "costs_added", "latency_added"):
        wider, as_read = collect.with_additions(analysis, matrix, suite)
        collect.check_analysis(wider, as_read)
        assert set(as_read["algorithms"]) - set(matrix["algorithms"]) == {"MTMB", "QCRAFT_Shotwise"}
        new_pairs = [pair for pair in wider["planned_pairs"] if pair not in analysis["planned_pairs"]]
        assert new_pairs == analysis["additions"]["planned_pairs"]
        assert {name for pair in new_pairs for name in pair} <= set(as_read["algorithms"])
        read = collect.experiments_of(wider, matrix, suite)
        generated = {run["run_key"] for run in run_experiments.expand(matrix, suite)}
        assert {run["run_key"] for run in run_experiments.expand(matrix, suite, read)} == generated


def test_a_suite_is_read_by_the_experiments_of_the_one_it_extends_or_by_its_own_sweeps():
    matrix, analysis = load_matrix(), _analysis()
    read = collect.experiments_of(analysis, matrix, "check")
    assert [e["name"] for e in read] == [e["name"] for e in analysis["experiments"]["full"]]
    assert {tuple(e["seeds"]) for e in read} == {(1001,)}
    assert collect.experiments_of(analysis, matrix, "latency") == matrix["suites"]["latency"]


def test_collect_tells_the_analysis_what_the_rows_are(tmp_path, monkeypatch):
    store = run_store.RunStore(tmp_path / "store")
    matrix = load_matrix()
    composite = next(r for r in run_experiments.expand(matrix, "check") if r["coordinates"]["experiment"] == "composite")
    store.append(_result(composite["run_key"]))
    argv = ["collect.py", "--suite", "check", "--store", str(store.root), "--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "--experiment", "composite"])
    assert collect.main() == 0
    study = yaml.safe_load((tmp_path / "study.yaml").read_text(encoding="utf-8"))
    assert [e["name"] for e in study["experiments"]] == ["composite"]
    assert study["defaults"] == matrix["defaults"] and study["machine_sets"] == matrix["machine_sets"]
    assert study["planned_pairs"] == _analysis()["planned_pairs"]


def test_collect_refuses_an_experiment_no_sweep_generates(tmp_path, monkeypatch, capsys):
    unknown = {"name": "new", "scenarios": ["base"], "benchmarks": ["ghz"], "seeds": [999]}
    monkeypatch.setattr(collect, "experiments_of", lambda *_: [unknown])
    monkeypatch.setattr(sys, "argv", ["collect.py", "--suite", "smoke", "--store", str(tmp_path), "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        collect.main()
    assert "no sweep of suite smoke generates 28 of these runs" in capsys.readouterr().err


# ---------------------------------------------------------------- estimate_time.py

def _check_rows(run_ids, seconds=10.0, status="SUCCESS", commit="abc"):
    return {r: {"process_status": status, "git_commit": commit, "wall_time_s": str(seconds)} for r in run_ids}


def test_another_suite_costs_its_check_runs_times_its_seeds():
    matrix = load_matrix()
    check, latency = ([r["run_id"] for r in run_experiments.expand(matrix, s)] for s in ("check", "latency"))
    assert estimate_time.suite_seconds(_check_rows(check), latency) == (700 * 10.0, 0)  # scaling's cells
    rows = {r: row for r, row in _check_rows(check).items() if not r.endswith("n4_medium5__ghz__base__s1001__FFD")}
    assert estimate_time.suite_seconds(rows, latency)[1] == 5  # one cell unmeasured, 5 seeds


def test_the_gate_opens_only_for_a_complete_clean_check_with_the_same_code():
    runs = ["e__S__ghz__base__s1__A", "e__S__ghz__base__s1__B"]

    def problems(rows, commit="abc", same=lambda old, new: old == new):
        return estimate_time.gate_problems(rows, runs, commit, same)

    assert problems(_check_rows(runs)) == []
    assert "other code" in problems(_check_rows(runs), "new")[0]
    assert problems(_check_rows(runs), "new", lambda *_: True) == []  # e.g. only analysis.yaml changed
    assert "1 of 2 check runs not run" in problems(_check_rows(runs[:1]))[0]
    failed = {**_check_rows(runs[:1]), **_check_rows(runs[1:], status="FAILED", commit="")}
    assert "1 of 2 check runs failed" in problems(failed)[0]


def test_uncommitted_code_never_passes_for_the_same():
    assert estimate_time.same_results("abc", "abc")
    assert not estimate_time.same_results("abc-dirty", "abc")
    assert not estimate_time.same_results("no-such-commit", "abc")


def test_a_suite_with_its_own_cases_leaves_the_shared_ones_out():
    matrix = {"suites": {"full": [], "costs": [], "costs_check": {"extends": "costs", "seeds": [9]}}}
    analysis = {"cases": ["shared"], "composites": {"mixed": ["shared"]}, "suite_cases": {"costs": ["own"]}}
    assert collect.cases_of(analysis, matrix, "full") == {"cases": ["shared"], "composites": {"mixed": ["shared"]}}
    for suite in ("costs", "costs_check"):
        assert collect.cases_of(analysis, matrix, suite) == {"cases": ["own"], "composites": {}}


def test_the_costs_suite_takes_its_reference_runs_from_full():
    matrix = load_matrix()
    full = {r["run_key"] for r in run_experiments.expand(matrix, "full")}
    costs = {r["run_key"] for r in run_experiments.expand(matrix, "costs")}
    assert (len(costs), len(costs - full)) == (17920, 11200)


def test_a_setting_added_later_changes_a_runs_key_only_away_from_its_default():
    config = {"execution": {"seed": 1}, "scheduling": {}}
    key = run_store.run_key("FFD", config)
    assert key == run_store.run_key("FFD", {"execution": {"seed": 1, "batch_overhead": 0.0}, "scheduling": {"cut_shots": "job"}})
    assert key != run_store.run_key("FFD", {"execution": {"seed": 1, "batch_overhead": 1.8}})
    assert key != run_store.run_key("FFD", {"execution": {"seed": 1}, "scheduling": {"cut_shots": "gamma"}})

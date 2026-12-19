"""experiments/matrix_traits.yaml (one characteristic per case) and the scripts that read its runs."""

import json
import sys

import pytest

from qsched.backends import get_fake_backend
from qsched.matrix import load_matrix, machine_capacity, matrix_algorithms, qubit_bounds
from qsched.paths import CHECKPOINTS_DIR, EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "analysis"))  # the experiment scripts import each other by module name
sys.path.insert(0, str(EXPERIMENTS_DIR / "run"))
import estimate_time
import run_experiments
import strengths

CASES = [
    {"name": "base", "scenario": "base", "benchmark": "ghz"},
    {"name": "noisy", "scenario": "base", "benchmark": "ghz", "factors": {"k": 5.0}, "reference": "base",
     "expect": {"metric": "makespan", "better": ["two"], "worse": ["A"]}},
]
DECISIONS = {"one": ["A"], "two": ["B", "C"]}


@pytest.fixture(scope="module")
def traits():
    return load_matrix(EXPERIMENTS_DIR / "matrix_traits.yaml")


def _characteristics(case, matrix):
    return {**matrix["scenarios"][case["scenario"]], "benchmark": case["benchmark"], **(case.get("factors") or {})}


# ---------------------------------------------------------------- the matrix

def test_it_runs_the_algorithms_of_the_main_matrix_each_in_one_decision(traits):
    assert traits["algorithm_groups"] == load_matrix()["algorithm_groups"]
    decided = [a for members in traits["analysis"]["decisions"].values() for a in members]
    assert sorted(decided) == sorted(matrix_algorithms(traits))


def test_every_case_differs_from_its_reference_in_one_characteristic(traits):
    cases = {c["name"]: c for c in traits["analysis"]["cases"]}
    for name, case in cases.items():
        if name == "base":
            continue
        mine, theirs = _characteristics(case, traits), _characteristics(cases[case["reference"]], traits)
        changed = {k for k in mine.keys() | theirs.keys() if mine.get(k) != theirs.get(k)}
        assert len(changed) == 1, (name, changed)


def test_the_guesses_name_known_groups_algorithms_and_metrics(traits):
    known = set(matrix_algorithms(traits)) | set(traits["analysis"]["decisions"])
    for case in traits["analysis"]["cases"]:
        expect = case.get("expect")
        if expect:
            assert expect["metric"] in strengths.HEADLINE
            assert set(expect["better"]) | set(expect["worse"]) <= known


def test_every_suite_runs_every_case_and_nothing_else(traits):
    cases = {(c["scenario"], c["benchmark"], str(c.get("factors") or {})) for c in traits["analysis"]["cases"]}
    for suite, seeds in (("check", 1), ("quick", 5), ("traits", 20)):
        runs = run_experiments.expand(traits, suite)
        coordinates = [r["coordinates"] for r in runs]
        ran = {(c["scenario"], c["benchmark"], str(json.loads(c["factors"]))) for c in coordinates}
        assert ran == cases
        assert len(runs) == len({r["run_id"] for r in runs}) == len(cases) * 32 * seeds


def test_no_batch_can_be_too_large_to_simulate(traits):
    """Simulation time doubles per qubit; a timeout would rank the best packer last."""
    for case in traits["analysis"]["cases"]:
        spec = traits["scenarios"][case["scenario"]]
        widest = qubit_bounds(spec, case["benchmark"], traits)[1]
        largest = max(machine_capacity(m) for m in traits["machine_sets"][spec["machines"]])
        assert min(largest, spec["num_jobs"] * widest) <= traits["limits"]["max_batch_qubits"], case["name"]


def test_every_cluster_can_run_every_algorithm(traits):
    """DRLQ needs a model for the cluster size; a backend without `measure` fails every job."""
    for name, machines in traits["machine_sets"].items():
        assert (CHECKPOINTS_DIR / "DRLQ" / f"machines_{len(machines)}" / "model.pt").exists(), name
        for machine in machines:
            assert "measure" in get_fake_backend(machine).target.operation_names, machine


# ---------------------------------------------------------------- strengths.py

def _rows(factors, makespans, seeds=12):
    """Runs of one case; an algorithm whose makespan is None timed out in every seed."""
    return [
        {
            "experiment": "e", "scenario": "base", "benchmark": "ghz", "factors": factors, "seed": str(seed),
            "algorithm": algorithm, "timed_out": value is None, "incomplete": False,
            **dict.fromkeys(strengths.REPORTED, "" if value is None else "1"),
            "makespan": "" if value is None else str(value + seed),
        }
        for seed in range(1, seeds + 1) for algorithm, value in makespans.items()
    ]


def _analyse(base, noisy, seeds=12):
    rows = _rows("{}", base, seeds) + _rows('{"k": 5.0}', noisy, seeds)
    return strengths.strengths(rows, ["A", "B", "C"], CASES, alpha=0.05)


def _makespan(records, case, algorithm):
    return next(r for r in records if (r["case"], r["algorithm"], r["metric"]) == (case, algorithm, "makespan"))


def test_strengths_rank_each_case_and_report_the_shift_against_the_reference():
    records = _analyse({"A": 10, "B": 20, "C": None}, {"A": 30, "B": 20, "C": None})
    assert _makespan(records, "base", "A")["rank"] == 1 and _makespan(records, "base", "A")["rank_shift"] == ""
    assert _makespan(records, "noisy", "A")["rank_shift"] == 1 and _makespan(records, "noisy", "B")["rank_shift"] == -1
    slow = _makespan(records, "base", "C")
    assert slow["rank"] == 3 and slow["timed_out_runs"] == 12 and slow["gap_to_best"] == ""
    assert [a for a in "ABC" if _makespan(records, "base", a)["top_group"]] == ["A"]


@pytest.mark.parametrize("seeds", [1, 3])
def test_with_few_seeds_nobody_leaves_the_top_group(seeds):
    records = _analyse({"A": 10, "B": 20, "C": 30}, {"A": 10, "B": 20, "C": 30}, seeds)
    assert all(r["top_group"] for r in records if r["metric"] == "makespan")


def test_guesses_are_compared_with_the_measured_shifts():
    records = _analyse({"A": 10, "B": 20, "C": 30}, {"A": 30, "B": 10, "C": 20})
    verdicts = {e["who"]: (e["mean_rank_shift"], e["verdict"]) for e in strengths.expectations(records, CASES, DECISIONS)}
    assert verdicts == {"two": (-1.0, "as expected"), "A": (2.0, "as expected")}
    unmoved = _analyse({"A": 10, "B": 20, "C": 30}, {"A": 10, "B": 20, "C": 30})
    assert {e["verdict"] for e in strengths.expectations(unmoved, CASES, DECISIONS)} == {"no shift"}


def test_the_report_names_the_leaders_and_the_timeouts():
    records = _analyse({"A": 10, "B": 20, "C": 30}, {"A": 30, "B": 20, "C": None})
    expected = strengths.expectations(records, CASES, DECISIONS)
    text = strengths.report(records, expected, ["A", "B", "C"], CASES, DECISIONS)
    assert next(line for line in text.splitlines() if line.startswith("| noisy | base |")).count("B (1.0)") == 1
    assert "C in noisy (12)" in text


# ---------------------------------------------------------------- estimate_time.py

def _check_rows(run_ids, seconds=10.0, status="SUCCESS", commit="abc"):
    return {r: {"process_status": status, "git_commit": commit, "wall_time_s": str(seconds)} for r in run_ids}


def test_a_longer_suite_costs_its_check_runs_times_its_seeds(traits):
    check, quick = ([r["run_id"] for r in run_experiments.expand(traits, s)] for s in ("check", "quick"))
    assert estimate_time.suite_seconds(_check_rows(check), quick) == (len(check) * 5 * 10.0, 0)
    assert estimate_time.suite_seconds(_check_rows(check[1:]), quick)[1] == 5  # one case unmeasured, 5 seeds


def test_the_gate_opens_only_for_a_complete_clean_check_of_this_commit():
    runs = ["e__S__ghz__base__s1__A", "e__S__ghz__base__s1__B"]
    assert estimate_time.gate_problems(_check_rows(runs), runs, "abc") == []
    assert "not run at commit new" in estimate_time.gate_problems(_check_rows(runs), runs, "new")[0]
    assert "1 of 2 check runs not run" in estimate_time.gate_problems(_check_rows(runs[:1]), runs, "abc")[0]
    failed = {**_check_rows(runs[:1]), **_check_rows(runs[1:], status="FAILED", commit="")}
    assert "1 of 2 check runs failed" in estimate_time.gate_problems(failed, runs, "abc")[0]

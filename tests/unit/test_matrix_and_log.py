"""qsched.matrix (one workload's config from the experiment matrix), the design in
experiments/generate.yaml and analysis.yaml, and qsched.log."""

import contextlib
import io
import itertools
import json
import sys

import pytest
import yaml

from qsched.backends import get_fake_backend
from qsched.core.simulation_config import SimulationConfig
from qsched.log import banner, get_logger
from qsched.matrix import (
    added_algorithms,
    load_matrix,
    machine_capacity,
    parse_seeds,
    qubit_bounds,
    suite_sweeps,
    workload_config,
)
from qsched.paths import ANALYSIS_PATH, CHECKPOINTS_DIR, EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "analysis"))  # the analysis scripts import each other by module name
import mechanisms

MATRIX = {
    "defaults": {
        "shots": 1000,
        "scheduling": {"cutting_policy": "greedy", "max_subexperiments": 216, "cut_type": "gate"},
        "execution": {"queue_policy": "strict"},
    },
    "machine_sets": {"mixed": ["FakeBelemV2", "FakeJakartaV2"]},  # 5 and 7 qubits
    "benchmarks": {"ghz": {}, "qftentangled": {"max_qubits": "fit"}, "grover": {"max_qubits": 5}},
}
SPEC = {"machines": "mixed", "qubits": [3, 9], "num_jobs": 4}


def test_parse_seeds_accepts_a_list_an_integer_and_a_range():
    assert parse_seeds([3, 1]) == [3, 1]
    assert parse_seeds(7) == [7]
    assert parse_seeds("2-5") == [2, 3, 4, 5]


def test_qubit_bounds_cap_by_family():
    assert qubit_bounds(SPEC, "ghz", MATRIX) == (3, 9)            # no cap
    assert qubit_bounds(SPEC, "qftentangled", MATRIX) == (3, 7)   # "fit": the largest machine
    assert qubit_bounds(SPEC, "grover", MATRIX) == (3, 5)         # a fixed cap
    narrow = {**SPEC, "qubits": [6, 9]}
    assert qubit_bounds(narrow, "grover", MATRIX) == (5, 5)       # the lower bound follows the cap


def test_workload_config_is_a_valid_simulation_config():
    config = workload_config(SPEC, "grover", seed=12, matrix=MATRIX)
    assert config["workload"]["generator"] == {"num_jobs": 4, "min_qubits": 3, "max_qubits": 5, "shots": 1000}
    assert config["machines"] == ["FakeBelemV2", "FakeJakartaV2"]
    assert config["execution"]["seed"] == 12
    resolved = SimulationConfig.resolve(config)
    assert resolved.workload.benchmark == "grover" and resolved.execution.seed == 12


def test_the_real_matrix_loads_and_every_suite_names_its_benchmarks():
    matrix = load_matrix()
    for suite in matrix["suites"]:
        for sweep in suite_sweeps(matrix, suite):
            assert set(sweep["benchmarks"]) <= set(matrix["benchmarks"])


def test_a_suite_that_extends_another_runs_its_sweeps_on_its_own_seeds():
    matrix = {"suites": {"a": [{"name": "s", "seeds": "1-9"}], "b": {"extends": "a", "seeds": [77]}}}
    assert suite_sweeps(matrix, "b") == [{"name": "s", "seeds": [77]}]
    assert suite_sweeps(matrix, "a") == [{"name": "s", "seeds": "1-9"}]  # not changed by b


def test_a_suite_that_extends_another_can_add_algorithms_and_be_extended_in_turn():
    matrix = {"algorithms": ["A", "B"], "suites": {
        "a": [{"name": "s", "seeds": "1-9"}, {"name": "t", "seeds": [3], "algorithms": ["B"]}],
        "more": {"extends": "a", "add_algorithms": ["C"]},
        "look": {"extends": "more", "seeds": [77]},
    }}
    assert suite_sweeps(matrix, "more") == [
        {"name": "s", "seeds": "1-9", "algorithms": ["A", "B", "C"]}, {"name": "t", "seeds": [3], "algorithms": ["B", "C"]},
    ]
    assert [(s["seeds"], s["algorithms"]) for s in suite_sweeps(matrix, "look")] == [([77], ["A", "B", "C"]), ([77], ["B", "C"])]
    assert [added_algorithms(matrix, suite) for suite in matrix["suites"]] == [[], ["C"], ["C"]]
    assert "algorithms" not in suite_sweeps(matrix, "a")[0]


def test_log_messages_follow_a_redirected_stdout():
    """SchedulePhase holds an algorithm's output back while timing it; log messages too."""
    held = io.StringIO()
    with contextlib.redirect_stdout(held):
        get_logger("qsched.tests").info("cutting job4")
    assert held.getvalue() == "cutting job4\n"


def test_banner_is_a_title_between_two_rules():
    assert banner("Step") == "\n" + "=" * 65 + "\n  Step\n" + "=" * 65


def test_the_matrix_lists_28_registered_algorithms_once():
    from qsched.algorithms import ALGORITHM_MODULES

    algorithms = load_matrix()["algorithms"]
    assert len(algorithms) == len(set(algorithms)) == 28
    assert set(algorithms) <= set(ALGORITHM_MODULES)


# ---------------------------------------------------------------- the design

@pytest.fixture(scope="module")
def matrix():
    return load_matrix()


@pytest.fixture(scope="module")
def analysis():
    return yaml.safe_load(ANALYSIS_PATH.read_text(encoding="utf-8"))


def _case_lists(analysis):
    """suite -> the cases that read it."""
    return {"full": analysis["cases"], **analysis["suite_cases"]}


def _clusters(matrix):
    """(scenario, its spec) of every sweep of `full` and `costs`, grid cells included."""
    for sweep in suite_sweeps(matrix, "full") + suite_sweeps(matrix, "costs"):
        if "grid" in sweep:
            grid = sweep["grid"]
            for n, machines in itertools.product(grid["num_jobs"], grid["machines"]):
                yield f"n{n}_{machines}", {"num_jobs": n, "machines": machines, "qubits": grid["qubits"]}
        else:
            yield from ((name, matrix["scenarios"][name]) for name in sweep["scenarios"])


@pytest.mark.parametrize("suite", ["full", "costs"])
def test_every_case_differs_from_its_reference_in_one_characteristic(matrix, analysis, suite):
    """Else a change between the two would have more than one possible cause."""
    def characteristics(case):
        factors = case.get("factors") or {}
        return {**matrix["scenarios"][case["scenario"]], "benchmark": case["benchmark"], **factors}

    listed = _case_lists(analysis)[suite]
    cases = {c["name"]: c for c in listed}
    assert len(cases) == len(listed) == {"full": 29, "costs": 14}[suite]
    for name, case in cases.items():
        if "reference" not in case:
            assert name == "base" or suite == "costs"
            continue
        mine, theirs = characteristics(case), characteristics(cases[case["reference"]])
        changed = {k for k in mine.keys() | theirs.keys() if mine.get(k) != theirs.get(k)}
        assert len(changed) == 1, (name, changed)


def test_every_prediction_names_known_algorithms_a_direction_and_a_mechanism(matrix, analysis):
    known = {*matrix["algorithms"], *analysis["decisions"], "all"}
    for case in itertools.chain(*_case_lists(analysis).values()):
        assert bool(case.get("expect")) == ("reference" in case), case["name"]
        for expect in case.get("expect") or []:
            assert set(expect["who"]) <= known, case["name"]
            assert expect["metric"] in mechanisms.OUTCOMES and expect["direction"] in ("better", "worse", "same")
            (mechanism, direction), = expect["through"].items()
            assert mechanism in mechanisms.MECHANISMS and direction in ("up", "down", "same")


@pytest.mark.parametrize("suite", ["full", "costs"])
def test_the_cases_and_composites_name_what_the_experiments_run(matrix, analysis, suite):
    experiments = {e["name"]: e for e in analysis["experiments"][suite]}
    assert all(e["question"] for e in experiments.values())
    run = {
        (scenario, benchmark, json.dumps(dict(zip(e.get("vary", {}), values, strict=True)), sort_keys=True))
        for e in experiments.values() if "grid" not in e
        for scenario in e["scenarios"] for benchmark in e["benchmarks"]
        for values in itertools.product(*e.get("vary", {}).values())
    }
    study = {"defaults": matrix["defaults"]}
    run = {(s, b, mechanisms.factors_key(json.loads(f), study)) for s, b, f in run}
    for case in _case_lists(analysis)[suite]:
        assert (case["scenario"], case["benchmark"], mechanisms.factors_key(case.get("factors") or {}, study)) in run
    assert set(analysis["composites"]) == set(experiments["composite"]["scenarios"])
    cases = {c["name"] for c in analysis["cases"]}
    assert all(set(components) <= cases for components in analysis["composites"].values())


def test_every_algorithm_has_one_decision(matrix, analysis):
    assert sorted(a for members in analysis["decisions"].values() for a in members) == sorted(matrix["algorithms"])


def test_no_batch_can_be_too_large_to_simulate(matrix):
    """Simulation time doubles per qubit; a timeout would rank the best packer last."""
    for name, spec in _clusters(matrix):
        widest = qubit_bounds(spec, "ghz", matrix)[1]
        largest = max(machine_capacity(m) for m in matrix["machine_sets"][spec["machines"]])
        assert min(largest, spec["num_jobs"] * widest) <= matrix["limits"]["max_batch_qubits"], name


def test_the_scaling_grid_cuts_no_job_and_uses_one_kind_of_machine(matrix):
    grid = next(s for s in suite_sweeps(matrix, "full") if "grid" in s)["grid"]
    sets = [matrix["machine_sets"][name] for name in grid["machines"]]
    assert {machine_capacity(m) for machines in sets for m in machines} == {grid["qubits"][1]}
    assert [len(machines) for machines in sets] == [2, 3, 4, 6]
    assert all(small == large[: len(small)] for small, large in itertools.pairwise(sets))  # nested


def test_every_cluster_can_run_every_algorithm(matrix):
    """FidelityGNN refuses machines it was not trained for, and a backend without `measure` fails every job."""
    trained = json.loads((CHECKPOINTS_DIR / "FidelityGNN" / "train_config.json").read_text(encoding="utf-8"))
    for name, machines in matrix["machine_sets"].items():
        assert set(machines) <= set(trained["device_classes"]), name
        for machine in machines:
            assert "measure" in get_fake_backend(machine).target.operation_names, machine


@pytest.mark.parametrize(("suite", "check_suite"), [("full", "check"), ("costs", "costs_check")])
def test_check_looks_at_every_cell_of_full_on_a_seed_full_does_not_use(matrix, suite, check_suite):
    full, check = suite_sweeps(matrix, suite), suite_sweeps(matrix, check_suite)
    assert [{**s, "seeds": None} for s in check] == [{**s, "seeds": None} for s in full]
    assert not {x for s in check for x in parse_seeds(s["seeds"])} & {x for s in full for x in parse_seeds(s["seeds"])}

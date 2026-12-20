"""qsched.matrix (one workload's config from the experiment matrix) and qsched.log."""

import contextlib
import copy
import io

from qsched.core.simulation_config import SimulationConfig
from qsched.log import banner, get_logger
from qsched.matrix import load_matrix, parse_seeds, qubit_bounds, workload_config
from qsched.paths import EXPERIMENTS_DIR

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
    for suite in matrix["suites"].values():
        for experiment in suite:
            assert set(experiment["benchmarks"]) <= set(matrix["benchmarks"])


def test_the_4_cnot_matrix_differs_only_in_cut_budget_and_timeout():
    cnot3, cnot4 = load_matrix(), load_matrix(EXPERIMENTS_DIR / "matrix_cnot4.yaml")
    assert cnot3["defaults"]["scheduling"]["max_subexperiments"] == 6**3
    assert cnot4["defaults"]["scheduling"]["max_subexperiments"] == 6**4
    expected = copy.deepcopy(cnot3)
    expected["defaults"]["scheduling"]["max_subexperiments"] = 6**4
    expected["defaults"]["timeout"] = cnot4["defaults"]["timeout"]
    assert cnot4 == expected


def test_log_messages_follow_a_redirected_stdout():
    """SchedulePhase holds an algorithm's output back while timing it; log messages too."""
    held = io.StringIO()
    with contextlib.redirect_stdout(held):
        get_logger("qsched.tests").info("cutting job4")
    assert held.getvalue() == "cutting job4\n"


def test_banner_is_a_title_between_two_rules():
    assert banner("Step") == "\n" + "=" * 65 + "\n  Step\n" + "=" * 65


def test_the_matrix_algorithms_are_its_groups_each_registered_once():
    from qsched.algorithms import ALGORITHM_MODULES
    from qsched.matrix import matrix_algorithms

    algorithms = matrix_algorithms(load_matrix())
    assert len(algorithms) == len(set(algorithms)) == 32
    assert set(algorithms) <= set(ALGORITHM_MODULES)

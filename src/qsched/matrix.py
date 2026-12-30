"""The experiment matrix (`experiments/generate.yaml`): loading it and building one workload's config.

`experiments/run/run_experiments.py` expands the matrix into runs. The training workloads
(`algorithms/learned/ml/workloads.py`) come from `experiments/train/workloads.yaml`, which has the
same sections; both build each config with `workload_config` here, so a training workload is
built exactly like a run.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from qsched.core.job import DEFAULT_SHOTS
from qsched.paths import MATRIX_PATH

_CAPACITY_CACHE: dict[str, int] = {}


def load_matrix(path: str | Path = MATRIX_PATH) -> dict:
    """An experiment matrix (default: `experiments/generate.yaml`) as a dict."""
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def base_suite(matrix: dict, suite: str) -> str:
    """The suite whose sweeps `suite` runs: itself, or the one it `extends`."""
    entry = matrix["suites"][suite]
    return suite if isinstance(entry, list) else base_suite(matrix, entry["extends"])


def suite_sweeps(matrix: dict, suite: str) -> list[dict]:
    """The sweeps of a suite, with its own seeds and algorithms."""
    return as_in_suite(matrix, suite, matrix["suites"][base_suite(matrix, suite)])


def as_in_suite(matrix: dict, suite: str, sweeps: list[dict]) -> list[dict]:
    """`sweeps` as a suite that `extends` another runs them; unchanged for any other suite.

    Such a suite may give its own `seeds` and algorithms to run as well (`add_algorithms`). Also
    for the experiments of analysis.yaml, which are written for the suite extended.
    """
    entry = matrix["suites"][suite]
    if isinstance(entry, list):
        return sweeps
    changed = [dict(sweep) for sweep in as_in_suite(matrix, entry["extends"], sweeps)]
    for sweep in changed:
        if "seeds" in entry:
            sweep["seeds"] = entry["seeds"]
        if "add_algorithms" in entry:
            sweep["algorithms"] = [*sweep.get("algorithms", matrix["algorithms"]), *entry["add_algorithms"]]
    return changed


def added_algorithms(matrix: dict, suite: str) -> list[str]:
    """The algorithms a suite runs besides those of the suite it `extends`."""
    entry = matrix["suites"][suite]
    if isinstance(entry, list):
        return []
    return [*added_algorithms(matrix, entry["extends"]), *entry.get("add_algorithms", [])]


def parse_seeds(spec: int | str | list[int]) -> list[int]:
    """A sweep's `seeds`: a list, one integer, or a range written "1-30"."""
    if isinstance(spec, list):
        return [int(s) for s in spec]
    if isinstance(spec, int):
        return [spec]
    low, high = (int(x) for x in str(spec).split("-"))
    return list(range(low, high + 1))


def machine_capacity(backend_name: str) -> int:
    """Qubits of a fake backend, by class name (cached: building a backend is slow)."""
    if backend_name not in _CAPACITY_CACHE:
        from qsched.backends import get_fake_backend

        _CAPACITY_CACHE[backend_name] = get_fake_backend(backend_name).num_qubits
    return _CAPACITY_CACHE[backend_name]


def qubit_bounds(spec: dict, benchmark: str, matrix: dict) -> tuple[int, int]:
    """(min, max) circuit width of a scenario's jobs for one benchmark family.

    The scenario's range, capped by the family's `max_qubits`: a number, or "fit" for the
    largest machine of the scenario.
    """
    options = matrix["benchmarks"].get(benchmark) or {}
    low, high = spec["qubits"]
    if options.get("max_qubits") == "fit":
        high = min(high, max(machine_capacity(name) for name in matrix["machine_sets"][spec["machines"]]))
    elif options.get("max_qubits") is not None:
        high = min(high, int(options["max_qubits"]))
    return min(low, high), high


def workload_config(spec: dict, benchmark: str, seed: int, matrix: dict) -> dict:
    """The SimulationConfig dict of one workload: a scenario, a benchmark family and a seed.

    The matrix defaults supply the shots, scheduling and execution settings that differ
    from SimulationConfig's own defaults; the seed draws the jobs' widths
    (`workload.generator`).
    """
    defaults = matrix.get("defaults") or {}
    low, high = qubit_bounds(spec, benchmark, matrix)
    return {
        "workload": {
            "benchmark": benchmark,
            "generator": {"num_jobs": spec["num_jobs"], "min_qubits": low, "max_qubits": high,
                          "shots": defaults.get("shots", DEFAULT_SHOTS)},
        },
        "machines": list(matrix["machine_sets"][spec["machines"]]),
        "scheduling": copy.deepcopy(defaults.get("scheduling") or {}),
        "execution": {**copy.deepcopy(defaults.get("execution") or {}), "seed": seed},
        "batch": {"auto_compare": False},
    }

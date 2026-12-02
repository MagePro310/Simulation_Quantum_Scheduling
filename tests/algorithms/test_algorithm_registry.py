"""Unit tests for the centralized algorithm registry and algorithm discovery."""

from __future__ import annotations

import pytest

from qsched.algorithms.registry import (
    get_algorithm,
    list_algorithms,
    register_algorithm,
)
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic


def test_registry_lists_all_built_in_algorithms():
    """Verify registry discovers the core algorithms."""
    algorithms = list_algorithms()
    assert "FFD" in algorithms
    assert "FFD_v2" in algorithms
    assert "Adaptive_FFD" in algorithms
    assert "LPT" in algorithms
    assert "QGroup" in algorithms


def test_get_algorithm_requires_exact_name():
    """Verify each algorithm has one name: no lowercase forms or aliases."""
    assert type(get_algorithm("FFD")).__name__ == "FFD"
    assert type(get_algorithm("Adaptive_FFD")).__name__ == "Adaptive_FFD"

    for other_name in ("ffd", "lpt", "AdaptiveFFD", "FFD_v3", "adaptive_ffd"):
        with pytest.raises(KeyError, match="Unknown scheduling algorithm"):
            get_algorithm(other_name)


def test_registry_lists_only_primary_names():
    built_in = {"FFD", "FFD_v2", "Adaptive_FFD", "LPT", "QGroup"}
    assert built_in <= set(list_algorithms())
    assert not {"AdaptiveFFD", "FFD_v3", "ffd", "lpt"} & set(list_algorithms())

def test_get_algorithm_unknown_raises():
    """Verify attempting to get an unregistered algorithm raises KeyError."""
    with pytest.raises(KeyError, match="Unknown scheduling algorithm"):
        get_algorithm("NonExistentAlgorithm")


def test_custom_algorithm_registration():
    """Verify external developer can register a custom algorithm easily."""

    @register_algorithm("DummyGreedy")
    class DummyGreedy:
        def execute(self, scheduler_job, machines):
            machine_name = list(machines.keys())[0]
            for idx, job in enumerate(scheduler_job.values()):
                job.assigned_machine = machine_name
                job.dispatch_order = idx
            return scheduler_job

    assert "DummyGreedy" in list_algorithms()
    instance = get_algorithm("DummyGreedy")
    assert isinstance(instance, DummyGreedy)

    # Test execution
    machines = {
        "m1": MachineCharacteristic(name="m1", quantum_machine=None, capacity=5)
    }
    jobs = {
        "j1": SchedulerJobInfo(job_info=JobInfo(job_name="j1", num_qubits=2)),
        "j2": SchedulerJobInfo(job_info=JobInfo(job_name="j2", num_qubits=3)),
    }
    result = instance.execute(jobs, machines)
    assert result["j1"].assigned_machine == "m1"
    assert result["j1"].dispatch_order == 0
    assert result["j2"].assigned_machine == "m1"
    assert result["j2"].dispatch_order == 1


@pytest.mark.parametrize("name", ["FFD", "FFD_v2", "Adaptive_FFD", "LPT", "CutAndShoot", "Vanilla", "QGroup", "QuFlex"])
def test_unknown_algorithm_param_is_rejected(name):
    """A misspelt key in scheduling.algorithm_params.<Name> must fail, not be ignored."""
    with pytest.raises(TypeError):
        get_algorithm(name, max_overhead_treshold=50.0)


def test_known_algorithm_params_still_accepted():
    assert get_algorithm("Adaptive_FFD", max_overhead_threshold=50.0).max_overhead_threshold == 50.0
    assert get_algorithm("Vanilla", fragment_shot_policy="multiplier") is not None


def test_algorithm_modules_lists_every_built_in_algorithm():
    """ALGORITHM_MODULES names each built-in algorithm and the module that registers it."""
    from qsched.algorithms import ALGORITHM_MODULES
    from qsched.algorithms.registry import _REGISTRY, import_all_algorithms

    import_all_algorithms()
    built_in = {name: cls.__module__ for name, cls in _REGISTRY.items() if cls.__module__.startswith("qsched.")}
    assert built_in == ALGORITHM_MODULES


def test_getting_one_algorithm_does_not_import_the_others():
    """get_algorithm imports only its module, not the others' dependencies (about 0.25 s per run)."""
    import subprocess
    import sys

    code = (
        "import sys; from qsched.algorithms.registry import get_algorithm; get_algorithm('FFD'); "
        "sys.exit(sorted(m for m in ('scipy.optimize', 'highspy', 'pymoo', 'qsched.algorithms.optimizers.milq')"
        " if m in sys.modules) or None)"
    )
    completed = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr

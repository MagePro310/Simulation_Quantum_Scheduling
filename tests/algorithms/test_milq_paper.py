"""MILQ follows its paper: a time-indexed MILP over qubit-sized jobs on unrelated machines."""

import pytest
from qiskit import QuantumCircuit

from qsched.algorithms.optimizers.milq import MILQ
from qsched.pipeline.runner import run_pipeline
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.simulation_config import SchedulingConfig, SimulationConfig, WorkloadConfig


def _jobs(*specs: tuple[str, int, int]) -> dict[str, SchedulerJobInfo]:
    jobs = {}
    for name, qubits, depth in specs:
        circuit = QuantumCircuit(qubits)
        for _ in range(depth):
            circuit.h(0)
        jobs[name] = SchedulerJobInfo(job_information=JobInfo(
            job_name=name, circuit=circuit, num_qubits=qubits, shots=1024, arrival_time=0.0,
        ))
    return jobs


def _machines(*capacities: int) -> dict[str, MachineCharacteristic]:
    return {
        f"m{i}": MachineCharacteristic(name=f"m{i}", quantum_machine=None, capacity=capacity, rep_delay=0.0)
        for i, capacity in enumerate(capacities)
    }


def test_jobs_sharing_a_timestep_fit_the_machine_and_run_as_one_batch():
    algorithm = MILQ(timesteps=8, time_limit=30)
    result = algorithm.execute(_jobs(("a", 3, 10), ("b", 2, 10), ("c", 3, 10), ("d", 2, 10)), _machines(5))
    solution = algorithm.last_solution

    for t in range(solution["timesteps"]):
        running = [n for n in result if solution["start"][n] <= t < solution["start"][n] + solution["steps"][n]]
        assert sum(result[n].job_information.num_qubits for n in running) <= 5
    # Same start, same machine -> same dispatch order (one batch); later starts wait for it
    by_start = {}
    for name, job in result.items():
        by_start.setdefault(solution["start"][name], set()).add(job.dispatch_order)
    assert all(len(orders) == 1 for orders in by_start.values())
    first = min(by_start)
    for name, job in result.items():
        if solution["start"][name] > first:
            assert job.depends_on


def test_optimal_makespan_packs_two_equal_jobs_side_by_side():
    """Two 2-qubit jobs on one 5-qubit QPU: running them together halves the makespan."""
    algorithm = MILQ(timesteps=8, time_limit=30)
    result = algorithm.execute(_jobs(("a", 2, 10), ("b", 2, 10)), _machines(5))
    assert algorithm.solver_status["model_status"] == "Optimal"
    assert algorithm.last_solution["start"]["a"] == algorithm.last_solution["start"]["b"]
    assert result["a"].dispatch_order == result["b"].dispatch_order


def test_job_too_wide_for_a_machine_goes_to_one_it_fits():
    result = MILQ(timesteps=8, time_limit=30).execute(_jobs(("wide", 5, 1), ("long", 2, 50)), _machines(2, 5))
    assert result["wide"].assigned_machine == "m1"


def test_job_that_fits_no_machine_is_an_error():
    with pytest.raises(ValueError, match="fits no machine"):
        MILQ().execute(_jobs(("huge", 6, 1)), _machines(5))


def test_algorithm_params_from_config_reach_the_constructor(monkeypatch):
    seen = {}
    original = MILQ.__init__

    def spy(self, **kwargs):
        seen.update(kwargs)
        original(self, **kwargs)

    monkeypatch.setattr(MILQ, "__init__", spy)
    config = SimulationConfig(
        workload=WorkloadConfig(benchmark="ghz", jobs={"a": {"qubits": 2, "shots": 64}}),
        machines=["FakeBelemV2"],
        scheduling=SchedulingConfig(algorithm_params={"MILQ": {"timesteps": 4, "time_limit": 5}}),
    )
    summary = run_pipeline("MILQ", config=config)["execution_summary"]
    assert seen == {"timesteps": 4, "time_limit": 5}
    assert summary["succeeded_jobs"] == 1


def test_scheduling_config_reads_algorithm_params():
    config = SchedulingConfig.from_dict({"algorithm_params": {"MILQ": {"timesteps": 32}}})
    assert config.algorithm_params == {"MILQ": {"timesteps": 32}}

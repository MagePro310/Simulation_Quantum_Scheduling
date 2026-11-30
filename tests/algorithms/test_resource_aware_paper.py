"""ResourceAware follows its paper: per job, plans A (intact), B (cut, one QPU) and
C (cut, several QPUs via Alg. 1) scored by Eq. (2); the lowest score wins."""

import pytest

from qsched.algorithms.heuristics.resource_aware import ResourceAware, _Timeline
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeJakartaV2


def _job(name, qubits, benchmark="ghz"):
    circuit = load_benchmark_circuit(benchmark, qubits)
    return SchedulerJobInfo(job_information=JobInfo(
        job_name=name, circuit=circuit, num_qubits=circuit.num_qubits, shots=1024, arrival_time=0.0,
    ))


def _cluster():
    return {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "jakarta": MachineCharacteristic(name="jakarta", quantum_machine=FakeJakartaV2(), capacity=7),
    }


def test_timeline_joins_a_slot_without_lengthening_it_else_opens_a_new_one():
    timeline = _Timeline({"q": MachineCharacteristic(name="q", quantum_machine=None, capacity=5)})
    assert timeline.place("q", "a", 3, 2.0) == 0.0
    assert timeline.place("q", "b", 2, 1.0) == 0.0          # fits beside a, ends earlier
    assert timeline.place("q", "c", 2, 1.0) == 2.0          # no qubits left -> next slot
    assert timeline.place("q", "d", 3, 5.0) == 2.0          # last slot may grow
    assert [s.members for s in timeline.slots["q"]] == [["a", "b"], ["c", "d"]]
    assert timeline.slots["q"][1].end == 7.0


def test_a_lone_job_on_a_free_cluster_runs_intact():
    algorithm = ResourceAware()
    result = algorithm.execute({"g": _job("g", 3)}, _cluster())
    assert algorithm.plans == {"g": "A"}
    assert set(result) == {"g"}
    info = result["g"].job_information
    assert info.cutting_overhead == 0.0 and info.children_jobs is None  # cut for costing, then undone


def test_job_cut_by_preschedule_takes_plan_b_or_c_with_all_its_subcircuits():
    parent = _job("big", 6)
    children = SchedulingCutterHelper.cut_job(parent, cluster_sizes=[3, 3])
    algorithm = ResourceAware()
    result = algorithm.execute(children, _cluster())
    assert algorithm.plans["big"] in {"B", "C"}
    assert set(result) == set(children)
    assert all(job.assigned_machine in _cluster() for job in result.values())


def test_large_coordination_penalty_rules_out_plan_c():
    parent = _job("big", 6)
    children = SchedulingCutterHelper.cut_job(parent, cluster_sizes=[3, 3])
    algorithm = ResourceAware(delta_C=100.0)
    algorithm.execute(children, _cluster())
    assert algorithm.plans["big"] == "B"


def test_cutting_a_fitting_job_replaces_it_with_its_subcircuits():
    """With no penalty for cutting and a busy cluster, splitting a job is worth it."""
    jobs = {f"j{i}": _job(f"j{i}", 5) for i in range(4)}
    algorithm = ResourceAware(delta_F=0.0, delta_w=0.0, delta_C=0.0, w_Q=0.0)
    result = algorithm.execute(jobs, _cluster())
    cut = [name for name, plan in algorithm.plans.items() if plan != "A"]
    assert cut
    for name in cut:
        assert name not in result
        assert any(job.job_information.parent_job is jobs[name].job_information for job in result.values())


def test_assignment_spreads_subcircuits_over_the_subset():
    parent = _job("big", 6)
    children = SchedulingCutterHelper.cut_job(parent, cluster_sizes=[3, 3])
    algorithm = ResourceAware()
    algorithm._machines = _cluster()
    algorithm._estimate_cache = {}
    algorithm._errors = {"belem": (0.0, 0.0), "jakarta": (0.0, 0.0)}
    placement = algorithm._assign(children, ["belem", "jakarta"])
    assert sorted(q for _, q in placement) == ["belem", "jakarta"]  # kappa = 1 each


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        ResourceAware(top_k=0)

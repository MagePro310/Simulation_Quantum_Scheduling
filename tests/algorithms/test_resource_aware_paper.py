"""ResourceAware follows its paper: per job, plans A (intact), B (cut, one QPU) and
C (cut, several QPUs via Alg. 1) scored by Eq. (2); the lowest score wins."""

import pytest
import rustworkx as rx

from helpers import belem_jakarta, scheduler_job
from qsched.algorithms.heuristics import resource_aware
from qsched.algorithms.heuristics.resource_aware import ResourceAware, _Timeline
from qsched.algorithms.placement import Device, Placement
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper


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
    result = algorithm.execute({"g": scheduler_job("g", 3)}, belem_jakarta())
    assert algorithm.plans == {"g": "A"}
    assert set(result) == {"g"}
    info = result["g"].job_info
    assert info.cutting_overhead == 0.0 and info.children_jobs is None  # cut for costing, then undone


def test_job_cut_by_preschedule_takes_plan_b_or_c_with_all_its_subcircuits():
    parent = scheduler_job("big", 6)
    children = SchedulingCutterHelper.cut_job(parent, cluster_sizes=[3, 3])
    algorithm = ResourceAware()
    result = algorithm.execute(children, belem_jakarta())
    assert algorithm.plans["big"] in {"B", "C"}
    assert set(result) == set(children)
    assert all(job.assigned_machine in belem_jakarta() for job in result.values())


def test_large_coordination_penalty_rules_out_plan_c():
    parent = scheduler_job("big", 6)
    children = SchedulingCutterHelper.cut_job(parent, cluster_sizes=[3, 3])
    algorithm = ResourceAware(delta_C=100.0)
    algorithm.execute(children, belem_jakarta())
    assert algorithm.plans["big"] == "B"


def test_cutting_a_fitting_job_replaces_it_with_its_subcircuits():
    """With no penalty for cutting and a busy cluster, splitting a job is worth it."""
    jobs = {f"j{i}": scheduler_job(f"j{i}", 5) for i in range(4)}
    algorithm = ResourceAware(delta_F=0.0, delta_w=0.0, delta_C=0.0, w_Q=0.0)
    result = algorithm.execute(jobs, belem_jakarta())
    cut = [name for name, plan in algorithm.plans.items() if plan != "A"]
    assert cut
    for name in cut:
        assert name not in result
        assert any(job.job_info.parent_job is jobs[name].job_info for job in result.values())


def test_assignment_spreads_subcircuits_over_the_subset():
    parent = scheduler_job("big", 6)
    children = SchedulingCutterHelper.cut_job(parent, cluster_sizes=[3, 3])
    algorithm = ResourceAware()
    algorithm._machines = belem_jakarta()
    algorithm._devices = {}      # the compiler places the subcircuits
    algorithm._estimate_cache = {}
    algorithm._errors = {"belem": (0.0, 0.0), "jakarta": (0.0, 0.0)}
    placement = algorithm._assign(children, ["belem", "jakarta"])
    assert sorted(q for _, q in placement) == ["belem", "jakarta"]  # kappa = 1 each


def test_invalid_top_k_is_rejected():
    with pytest.raises(ValueError):
        ResourceAware(top_k=0)


def test_a_job_never_gets_the_estimate_of_a_freed_one(monkeypatch):
    """A cut that isn't kept frees its subcircuits, and a later job can get their id()."""
    monkeypatch.setattr(resource_aware, "id", lambda _: 1, raising=False)   # as if every id were reused
    algorithm = ResourceAware()
    algorithm.execute({"first": scheduler_job("first", 2)}, belem_jakarta())   # sets the caches up
    for width in (2, 3):
        places = algorithm._places(scheduler_job(f"j{width}", width).job_info, "belem")
        assert {len(place.layout) for place in places} == {width}


def _regions_on_a_line(*regions):
    """Free regions of a job on qubits 0-1-2-3-4, best first, one second each."""
    return [(Placement(layout=r, qubits=frozenset(r), compiled=None, fidelity=1.0 - i / 10), 1.0) for i, r in enumerate(regions)]


def test_a_job_takes_the_best_free_region_or_the_one_that_leaves_the_most_room():
    machines = {"q": MachineCharacteristic(name="q", quantum_machine=None, capacity=5)}
    line = Device.__new__(Device)
    line.graph = rx.generators.path_graph(5)
    options = _regions_on_a_line((1, 2), (3, 4), (0, 1))      # (1, 2) leaves 2 connected qubits, the others 3

    by_fidelity = _Timeline(machines)
    by_fidelity.place("q", "a", 2, 1.0, options=options)
    assert by_fidelity.placements["a", "q"].layout == (1, 2)

    by_room = _Timeline(machines, {"q": line}).copy()
    by_room.place("q", "a", 2, 1.0, options=options)
    assert by_room.placements["a", "q"].layout == (3, 4)      # ties go to the better region
    by_room.place("q", "b", 2, 1.0, options=options)
    assert by_room.placements["b", "q"].layout == (1, 2)      # both free regions leave one qubit
    assert len(by_room.slots["q"]) == 1


def test_an_unknown_region_choice_is_rejected():
    with pytest.raises(ValueError):
        ResourceAware(region_choice="largest")

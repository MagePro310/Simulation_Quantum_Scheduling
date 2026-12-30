"""Where a job's qubits go: the placement helpers, QuCloud+'s mapping (arXiv:2207.14483, Sec. 4)
and the algorithms whose papers place qubits themselves."""

from itertools import combinations

import pytest
from qiskit import QuantumCircuit
from qiskit_ibm_runtime.fake_provider import FakeJakartaV2, FakeMumbaiV2, FakeVigoV2

from helpers import benchmark_job, cluster, scheduler_job
from qsched.algorithms.baselines.qucloud_mapping import allocate, hierarchy_tree, map_workload, profile
from qsched.algorithms.baselines.reference_policies import QuCloudPlus
from qsched.algorithms.estimators import estimated_fidelity
from qsched.algorithms.heuristics.mtmb import MTMB
from qsched.algorithms.heuristics.qos import QOS
from qsched.algorithms.heuristics.resource_aware import ResourceAware
from qsched.algorithms.optimizers.notads import NoTaDS
from qsched.algorithms.placement import Device, best_placement, region_placements
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit

PLACING = (MTMB, NoTaDS, QOS, QuCloudPlus, ResourceAware)


def _device(backend_class) -> Device:
    return Device(cluster(m=backend_class)["m"])


def _connected(device: Device, qubits) -> bool:
    return frozenset(qubits) in device.regions(len(set(qubits)))


# ---------------------------------------------------------------- helpers


def test_regions_are_the_connected_sets_of_a_width():
    vigo = _device(FakeVigoV2)   # 0-1, 1-2, 1-3, 3-4
    assert [sorted(r) for r in vigo.regions(2)] == [[0, 1], [1, 2], [1, 3], [3, 4]]
    assert [sorted(r) for r in vigo.regions(3)] == [[0, 1, 2], [0, 1, 3], [1, 2, 3], [1, 3, 4]]
    assert len(vigo.regions(5)) == 1


def test_separation_counts_the_qubits_between_two_sets():
    jakarta = _device(FakeJakartaV2)   # 0-1, 1-2, 1-3, 3-5, 4-5, 5-6
    assert jakarta.separation({0, 1}, {1, 2}) == -1
    assert jakarta.separation({0, 1}, {3, 5}) == 0
    assert jakarta.separation({0, 1}, {4, 5}) == 1
    assert jakarta.separation({0}, {6}) == 3


def test_t_shaped_machines_have_no_buffer_for_any_pair():
    """The finding behind QOS never bundling there: every two connected regions of 2 or more touch."""
    vigo = _device(FakeVigoV2)
    pairs = [(a, b) for a in vigo.regions(2) for b in vigo.regions(2) + vigo.regions(3)]
    assert max(vigo.separation(a, b) for a, b in pairs) == 0


@pytest.mark.parametrize("backend", [FakeVigoV2, FakeJakartaV2, FakeMumbaiV2])
@pytest.mark.parametrize("benchmark_name", ["ghz", "dj"])
def test_best_placement_is_at_least_as_good_as_the_compilers(backend, benchmark_name):
    device = _device(backend)
    job = benchmark_job("j", 3, benchmark_name)
    placement = best_placement(job, device)
    assert len(set(placement.layout)) == 3 and set(placement.layout) <= placement.qubits
    assert placement.fidelity >= estimated_fidelity(job, device.machine) - 1e-9


def test_region_placements_stay_in_connected_regions_best_first():
    device = _device(FakeJakartaV2)
    placements = region_placements(benchmark_job("j", 3), device)
    assert len(placements) == len(device.regions(3))
    assert all(_connected(device, p.layout) and p.qubits == set(p.layout) for p in placements)
    fidelities = [p.fidelity for p in placements]
    assert fidelities == sorted(fidelities, reverse=True)


def test_one_qubit_jobs_and_unused_qubits_can_be_placed():
    device = _device(FakeVigoV2)
    single = QuantumCircuit(1, 1)
    single.h(0)
    single.measure(0, 0)
    idle = QuantumCircuit(3, 3)
    idle.h(0)
    idle.cx(0, 1)
    idle.measure(range(3), range(3))
    for circuit in (single, idle):
        job = benchmark_job("j", 2)
        job.circuit, job.num_qubits = circuit, circuit.num_qubits
        for placement in (best_placement(job, device), region_placements(job, device)[0]):
            assert len(set(placement.layout)) == circuit.num_qubits


# ---------------------------------------------------------------- QuCloud+'s mapping


def _qft4() -> QuantumCircuit:
    circuit = QuantumCircuit(4)
    for a, b in combinations(range(4), 2):
        circuit.cx(a, b)
        circuit.cx(a, b)
    return circuit


def test_profile_finds_runs_of_consecutive_cnots_up_to_the_first_full_cover():
    program = profile(_qft4())
    assert program.density == 12 / 4
    assert program.involvement[0] == [(1, 5)]            # q0 is in every gate set until q3 is covered
    assert program.involvement[1] == [(1, 2), (5, 1)]    # its run ends when q0 goes on without it
    assert program.strength[0, 1] == 2 and program.strength[0, 3] == 1


def test_hierarchy_tree_merges_coupled_communities_up_to_the_whole_device():
    device = _device(FakeVigoV2)
    leaves = hierarchy_tree(device)
    assert [leaf.qubits for leaf in leaves] == [{q} for q in range(5)]
    for leaf in leaves:
        path = leaf.path_up()
        assert path[-1].qubits == set(range(5))
        assert all(small.qubits < large.qubits for small, large in zip(path, path[1:], strict=False))
        assert all(_connected(device, node.qubits) for node in path)


@pytest.mark.parametrize("backend", [FakeVigoV2, FakeJakartaV2, FakeMumbaiV2])
def test_workloads_get_disjoint_connected_qubits_and_leave_the_tree_unchanged(backend):
    device = _device(backend)
    tree = hierarchy_tree(device)
    circuits = {"a": load_benchmark_circuit("ghz", 2), "b": load_benchmark_circuit("dj", 3)}
    layouts = map_workload(circuits, device, tree)
    assert list(layouts) == ["a", "b"]
    assert not set(layouts["a"]) & set(layouts["b"])
    assert all(_connected(device, layout) for layout in layouts.values())
    assert map_workload(circuits, device, tree) == layouts


def test_a_workload_without_room_is_refused():
    device = _device(FakeVigoV2)
    circuits = {name: load_benchmark_circuit("ghz", 3) for name in "ab"}
    assert map_workload(circuits, device, hierarchy_tree(device)) is None


def test_allocation_puts_the_busiest_program_qubit_on_a_qubit_with_enough_links():
    device = _device(FakeVigoV2)   # only qubit 1 has three neighbours
    star = QuantumCircuit(4)
    for leaf in (0, 1, 2):
        star.cx(leaf, 3)
    layout = allocate(profile(star), set(range(5)), device)
    assert layout[3] == 1


# ---------------------------------------------------------------- the algorithms


def _batches(schedule):
    """Jobs sharing a machine without waiting for one another, as the engine batches them."""
    batches: dict[tuple, list] = {}
    for name, job in schedule.items():
        waits = frozenset(id(d) for d in job.depends_on or [])
        batches.setdefault((job.assigned_machine, waits), []).append(name)
    return batches


@pytest.mark.parametrize("algorithm", PLACING)
def test_every_job_gets_qubits_that_exist_and_that_its_batch_mates_do_not_have(algorithm):
    machines = cluster(vigo=FakeVigoV2, jakarta=FakeJakartaV2)
    jobs = {f"j{i}": scheduler_job(f"j{i}", 2 + i % 2) for i in range(6)}
    schedule = algorithm().execute(jobs, machines)
    for (machine, _), names in _batches(schedule).items():
        used = [q for name in names for q in schedule[name].initial_layout]
        assert len(used) == len(set(used)) <= machines[machine].capacity
        assert set(used) <= set(range(machines[machine].quantum_machine.num_qubits))


@pytest.mark.parametrize("algorithm", PLACING)
def test_placement_can_be_left_to_the_compiler(algorithm):
    jobs = {f"j{i}": scheduler_job(f"j{i}", 2) for i in range(4)}
    schedule = algorithm(qubit_placement=False).execute(jobs, cluster(vigo=FakeVigoV2, jakarta=FakeJakartaV2))
    assert all(job.initial_layout is None for job in schedule.values())


def test_resource_aware_shares_a_machine_only_between_connected_regions():
    """Howe et al.: a QPU is free for a job of width w once it has "a connected free component" of w qubits."""
    machines = cluster(jakarta=FakeJakartaV2)
    device = Device(machines["jakarta"])
    jobs = {f"j{i}": scheduler_job(f"j{i}", 2) for i in range(6)}
    schedule = ResourceAware(allow_cutting=False).execute(jobs, machines)
    assert all(_connected(device, job.initial_layout) for job in schedule.values())
    # 7 qubits would hold three pairs, but no three of the H's links are disjoint
    assert max(len(names) for names in _batches(schedule).values()) == 2
    unplaced = ResourceAware(allow_cutting=False, qubit_placement=False).execute(
        {f"j{i}": scheduler_job(f"j{i}", 2) for i in range(6)}, machines)
    assert max(len(names) for names in _batches(unplaced).values()) == 3


def test_qos_leaves_a_free_qubit_between_bundled_jobs_or_does_not_bundle():
    def pair():
        return {"a": scheduler_job("a", 2), "b": scheduler_job("b", 2)}

    machines = cluster(jakarta=FakeJakartaV2)
    algorithm = QOS(threshold=0.0)
    schedule = algorithm.execute(pair(), machines)
    assert algorithm.bundles == [("a", "b")]
    layouts = [schedule[name].initial_layout for name in "ab"]
    assert Device(machines["jakarta"]).separation(*layouts) >= 1

    on_t_shape = QOS(threshold=0.0)
    on_t_shape.execute(pair(), cluster(vigo=FakeVigoV2))
    assert on_t_shape.bundles == []


def test_qos_re_evaluation_refuses_a_pair_that_loses_more_than_epsilon():
    """Both jobs want the same best qubits, so one of them must move and loses some fidelity."""
    machines = cluster(jakarta=FakeJakartaV2)
    jobs = {"a": scheduler_job("a", 3), "b": scheduler_job("b", 3)}
    exact = QOS(threshold=0.0, epsilon=0.0)
    exact.execute(jobs, machines)
    assert exact.bundles == []
    with pytest.raises(ValueError, match="epsilon"):
        QOS(epsilon=-0.1)


def test_notads_scores_a_device_by_its_best_layout():
    machines = cluster(vigo=FakeVigoV2, jakarta=FakeJakartaV2)
    algorithm = NoTaDS(cut=False)
    schedule = algorithm.execute({"a": scheduler_job("a", 3)}, machines)
    chosen = schedule["a"].assigned_machine
    placement = best_placement(schedule["a"].job_info, Device(machines[chosen]))
    assert schedule["a"].initial_layout == placement.layout
    assert algorithm.decisions["a"]["score"] == pytest.approx(1 - placement.fidelity)

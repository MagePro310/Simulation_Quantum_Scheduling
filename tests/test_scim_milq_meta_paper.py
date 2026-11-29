"""SCIM_MILQ_Meta follows its paper: scatter search over timeslots, seeded by cut choices."""

import pytest
from qiskit import QuantumCircuit

from source.algorithm.heuristic.scim_milq_meta import SCIM_MILQ_Meta
from source.models.job import JobInfo, SchedulerJobInfo
from source.models.machine import MachineCharacteristic


def _job(name: str, circuit: QuantumCircuit, priority: int | None = None) -> SchedulerJobInfo:
    return SchedulerJobInfo(job_information=JobInfo(
        job_name=name, circuit=circuit, num_qubits=circuit.num_qubits, shots=1024,
        arrival_time=0.0, priority=priority,
    ))


def _chain(qubits: int, depth: int) -> QuantumCircuit:
    circuit = QuantumCircuit(qubits)
    for _ in range(depth):
        circuit.h(0)
    return circuit


def _machines(*capacities: int) -> dict[str, MachineCharacteristic]:
    return {
        f"m{i}": MachineCharacteristic(name=f"m{i}", quantum_machine=None, capacity=capacity, rep_delay=0.0)
        for i, capacity in enumerate(capacities)
    }


def _slots(result):
    """machine -> dispatch order -> job names."""
    slots = {}
    for name, job in result.items():
        slots.setdefault(job.assigned_machine, {}).setdefault(job.dispatch_order, []).append(name)
    return slots


def test_swap_moves_the_long_job_off_the_first_fit_machine():
    """FFD stacks short x and long L on m0; one swap across machines balances them."""
    jobs = {"x": _job("x", _chain(3, 10)), "y": _job("y", _chain(3, 10)), "L": _job("L", _chain(3, 100))}
    algorithm = SCIM_MILQ_Meta(num_iterations=20)
    result = algorithm.execute(jobs, _machines(3, 3))

    assert algorithm.best_cost < algorithm.initial_costs["greedy"]  # never worse than MILQ's FFD
    machine_of_long = result["L"].assigned_machine
    assert all(result[n].assigned_machine != machine_of_long for n in ("x", "y"))
    assert algorithm.history == sorted(algorithm.history, reverse=True)


def test_timeslots_fit_their_machine_and_run_in_order_behind_a_barrier():
    jobs = {f"j{i}": _job(f"j{i}", _chain(q, 10 * (i + 1))) for i, q in enumerate([3, 2, 2, 3, 1, 2])}
    machines = _machines(5, 3)
    result = SCIM_MILQ_Meta(num_iterations=10).execute(jobs, machines)

    for machine, orders in _slots(result).items():
        for order, names in orders.items():
            assert sum(result[n].job_information.num_qubits for n in names) <= machines[machine].capacity
            earlier = {id(result[n].job_information) for o, ns in orders.items() if o < order for n in ns}
            for name in names:
                depends = {id(d) for d in result[name].depends_on or []}
                assert (earlier <= depends) and (order == 0 or depends)


def test_priority_weights_completion_time_in_eq7():
    """One 3-qubit QPU runs a then b; rho_b = 20 makes the search run b first."""
    jobs = {"a": _job("a", _chain(3, 100), priority=1), "b": _job("b", _chain(3, 10), priority=20)}
    result = SCIM_MILQ_Meta(num_iterations=10).execute(jobs, _machines(3))
    assert result["b"].dispatch_order < result["a"].dispatch_order
    assert result["b"].job_information in result["a"].depends_on


def test_cut_choice_that_shortens_the_schedule_is_generated():
    """J1 is two independent pairs: the even scheme cuts it for free onto the 2-qubit QPUs.
    J2 couples every pair, so its cut is over budget and it stays whole on m0."""
    free = QuantumCircuit(4)
    for _ in range(50):
        free.cx(0, 1)
        free.cx(2, 3)
    free.measure_all()
    dense = QuantumCircuit(4)
    for _ in range(25):
        for a in range(4):
            dense.cx(a, (a + 1) % 4)
    dense.measure_all()
    jobs = {"J1": _job("J1", free), "J2": _job("J2", dense)}
    algorithm = SCIM_MILQ_Meta(num_iterations=10, schemes=("greedy", "even"))
    result = algorithm.execute(jobs, _machines(4, 2, 2))

    assert algorithm.best_scheme == "even"
    assert algorithm.cuts == {"J1": [2, 2]}
    assert set(result) == {"J1_sub_A", "J1_sub_B", "J2"}
    assert result["J2"].assigned_machine == "m0"
    assert {result["J1_sub_A"].assigned_machine, result["J1_sub_B"].assigned_machine} == {"m1", "m2"}
    assert algorithm.best_cost < algorithm.initial_costs["greedy"]


def test_same_seed_same_schedule():
    jobs = lambda: {f"j{i}": _job(f"j{i}", _chain(q, 5 * (i + 2))) for i, q in enumerate([3, 2, 4, 1, 2])}  # noqa: E731
    first = SCIM_MILQ_Meta(num_iterations=15).execute(jobs(), _machines(5, 4))
    second = SCIM_MILQ_Meta(num_iterations=15).execute(jobs(), _machines(5, 4))
    assert {n: (j.assigned_machine, j.dispatch_order) for n, j in first.items()} == {
        n: (j.assigned_machine, j.dispatch_order) for n, j in second.items()
    }


@pytest.mark.parametrize("kwargs", [{"aggregation": "mean"}, {"schemes": ("informed",)}, {"num_elite_solutions": 0}])
def test_invalid_parameters_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SCIM_MILQ_Meta(**kwargs)


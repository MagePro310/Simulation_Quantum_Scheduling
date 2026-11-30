"""QuFlex follows its paper: Eq. (6) groups, Eq. (7) idle slots, Eq. (8) cut test (Algorithm 1)."""

from types import SimpleNamespace

import pytest
from qiskit import QuantumCircuit

from qsched.algorithms.optimizers.qgroup import QGroupAssignment, QGroupJob, QGroupMachine, QGroupPlan
from qsched.algorithms.optimizers.quflex import QuFlex, eq6_partition
from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic


def _job(name: str, circuit: QuantumCircuit) -> SchedulerJobInfo:
    return SchedulerJobInfo(job_information=JobInfo(
        job_name=name, circuit=circuit, num_qubits=circuit.num_qubits, shots=1024, arrival_time=0.0,
    ))


def _machines(*capacities: int) -> dict[str, MachineCharacteristic]:
    return {
        f"m{i}": MachineCharacteristic(name=f"m{i}", quantum_machine=None, capacity=capacity, rep_delay=0.0)
        for i, capacity in enumerate(capacities)
    }


def _chain_plus_idle() -> QuantumCircuit:
    """cx chain on qubits 0-2 and a lone qubit 3: the cut [3, 1] needs no cut gate."""
    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.cx(1, 2)
    circuit.h(3)
    circuit.measure_all()
    return circuit


def test_eq6_groups_never_exceed_the_capacity():
    jobs = [QGroupJob("a", 2, 1024), QGroupJob("b", 2, 1024), QGroupJob("c", 2, 1024), QGroupJob("d", 1, 1024)]
    runtimes = [1.0, 1.0, 1.0, 10.0]

    groups = eq6_partition(jobs, runtimes, capacity=4)
    assert all(sum(j.qubits for j in g) <= 4 for g in groups)
    assert sorted(len(g) for g in groups) == [1, 1, 2]  # two equal runtimes share a group (cost 0)
    assert ("d",) in [tuple(j.id for j in g) for g in groups]  # 10x the runtime: alone

    assert sorted(len(g) for g in eq6_partition(jobs, runtimes, capacity=6)) == [1, 3]


def test_eq7_counts_idle_slots_of_the_widest_subcircuit_per_group():
    m0, m1 = QGroupMachine("m0", 5, "m0"), QGroupMachine("m1", 7, "m1")

    def assignment(machine, *qubits):
        jobs = tuple(QGroupJob(f"{machine.id}{i}", q, 1024) for i, q in enumerate(qubits))
        return QGroupAssignment(machine, SimpleNamespace(jobs=jobs), 0.0, 1.0)

    plan = QGroupPlan({"m0": [assignment(m0, 3, 1), assignment(m0, 1)], "m1": [assignment(m1, 2)]})
    # floor(1/2) + floor(4/2) + floor(5/2)
    assert QuFlex().free_slots(plan, [m0, m1], max_sub=2) == 0 + 2 + 2


def test_try_cut_takes_the_two_way_cut_with_fewest_subexperiments():
    chain = QuantumCircuit(4)
    for q in range(3):
        chain.cx(q, q + 1)
    chain.measure_all()
    assert QuFlex._cheapest_cut(_job("chain", chain)) == [2, 2]  # every split costs one cut: balanced
    assert QuFlex._cheapest_cut(_job("lone", _chain_plus_idle())) == [3, 1]  # no cut gate at all


def test_eq8_gates_the_cut_on_free_slots(monkeypatch):
    for slots, expect_cut in ((0, False), (10, True)):
        algorithm = QuFlex(require_improvement=False)
        monkeypatch.setattr(algorithm, "free_slots", lambda *args, slots=slots: slots)
        result = algorithm.execute({"big": _job("big", _chain_plus_idle())}, _machines(5))

        assert ("big" in algorithm.cuts) is expect_cut
        assert ("big" in result) is not expect_cut
        assert all(job.assigned_machine == "m0" for job in result.values())
        if expect_cut:
            assert algorithm.cuts["big"] == [3, 1]
            assert {j.job_information.num_qubits for j in result.values()} == {3, 1}


def test_a_cut_that_does_not_shorten_the_makespan_is_undone(monkeypatch):
    """A deep chain plus a lone qubit on one machine: the pieces' runtimes differ 30x, so
    Eq. (6) puts them in two batches, which together take longer than the whole job."""
    circuit = QuantumCircuit(4)
    for _ in range(30):
        circuit.cx(0, 1)
        circuit.cx(1, 2)
    circuit.h(3)
    circuit.measure_all()
    algorithm = QuFlex()
    monkeypatch.setattr(algorithm, "free_slots", lambda *args: 10)
    job = _job("big", circuit)
    result = algorithm.execute({"big": job}, _machines(5))

    assert algorithm.cuts == {} and set(result) == {"big"}
    assert not job.job_information.children_jobs
    assert job.job_information.cutting_overhead == 0.0
    assert job.job_information.cutting_context is None


def test_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        QuFlex(max_iterations=-1)
    with pytest.raises(ValueError):
        QuFlex(eta=0.0)


def test_engine_makespan_sums_each_workload_s_longest_member_per_machine():
    """Two jobs sharing one machine in one workload: the batch lasts the longer one."""
    short, long = QuantumCircuit(2), QuantumCircuit(2)
    short.h(0)
    for _ in range(40):
        long.cx(0, 1)
    jobs = {"s": _job("s", short), "l": _job("l", long)}
    machines = _machines(5)
    algorithm = QuFlex()
    algorithm.execute(jobs, machines)

    from qsched.algorithms.estimators import processing_time
    times = {n: processing_time(j.job_information, machines["m0"]) for n, j in jobs.items()}
    segments = [s for rows in algorithm.plan.assignments.values() for a in rows for s in a.schedule.jobs]
    assert len(segments) == 2
    expected = max(times.values()) if len(algorithm.plan.assignments["m0"]) == 1 else sum(times.values())
    assert algorithm.makespan_estimate == pytest.approx(expected)


def test_the_cut_decision_follows_the_engine_time_not_qgroup_s_model(monkeypatch):
    """Accept iff engine_makespan drops, whatever QGroup's model makespan says."""
    for engine_prefers_cut in (True, False):
        algorithm = QuFlex()
        monkeypatch.setattr(algorithm, "free_slots", lambda *args: 10)
        sign = -1 if engine_prefers_cut else 1
        monkeypatch.setattr(algorithm, "engine_makespan", lambda plan, jobs, sign=sign: sign * len(jobs))
        result = algorithm.execute({"big": _job("big", _chain_plus_idle())}, _machines(5))
        assert ("big" in algorithm.cuts) is engine_prefers_cut
        assert ("big" in result) is not engine_prefers_cut

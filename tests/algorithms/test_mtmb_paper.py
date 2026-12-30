"""MTMB against its paper (Zheng et al., CMC 79(2), 2024, doi 10.32604/cmc.2024.048956)."""

import pytest
from qiskit import QuantumCircuit
from qiskit_ibm_runtime.fake_provider import FakeBogotaV2, FakeJakartaV2, FakeMumbaiV2, FakeVigoV2

from helpers import abstract_machines, circuit_job, cluster, machine_queue, scheduled, scheduler_job
from qsched.algorithms.estimators import compile_alone
from qsched.algorithms.heuristics.mtmb import MTMB, multi_qubit_gates
from qsched.algorithms.placement import Device
from qsched.core.simulation_config import SimulationConfig, WorkloadConfig
from qsched.pipeline.runner import run_pipeline


def _job(name: str, qubits: int, layers: int, cx: int = 0, arrival: float = 0.0):
    """A job of depth `layers` + `cx`: that many H on qubit 0, then CNOTs on qubits 0-1."""
    circuit = QuantumCircuit(qubits)
    for _ in range(layers):
        circuit.h(0)
    for _ in range(cx):
        circuit.cx(0, 1)
    return scheduled(circuit_job(name, circuit, arrival_time=arrival))


def _jobs(*specs) -> dict:
    return {spec[0]: _job(*spec) for spec in specs}


def _device(backend_class) -> Device:
    return Device(cluster(m=backend_class)["m"])


# ---------------------------------------------------------------- parallelism selector (Sec. 4.1)


def test_main_circuit_is_the_longest_waiting_one():
    jobs = _jobs(("late", 2, 5, 0, 3.0), ("early", 2, 5, 0, 1.0), ("middle", 2, 5, 0, 2.0))
    algorithm = MTMB(parallelism=0)
    algorithm.execute(jobs, abstract_machines(5))
    assert [batch for _, batch, _ in algorithm.rounds] == [("early",), ("middle",), ("late",)]


def test_partners_are_ranked_by_depth_difference_then_qubits_then_gates():
    jobs = _jobs(
        ("main", 2, 10), ("deep", 1, 30), ("near", 3, 11), ("wide", 3, 10), ("gates", 2, 8, 2), ("best", 2, 9, 1),
    )
    algorithm = MTMB()
    algorithm.execute(jobs, abstract_machines(20))
    assert algorithm._ranked("main", ["deep", "near", "wide", "gates", "best"]) == [
        "best", "gates",   # the main circuit's depth, 2 qubits, 1 and 2 CNOTs
        "wide",            # its depth too, 3 qubits
        "near", "deep",    # 1 and 20 layers away
    ]


@pytest.mark.parametrize(
    ("queued", "waiting", "expected"),
    [(0, 10, 2), (10, 10, 2), (11, 10, 4), (20, 10, 4), (21, 10, 6)],
)
def test_parallelism_grows_with_the_backend_queues(queued, waiting, expected):
    """Sec. 5.1.5: 2 up to the submission queue's size, 6 above twice that, 4 in between."""
    assert MTMB()._partners_allowed(queued, waiting) == expected


def test_a_batch_is_the_main_circuit_and_at_most_k_others():
    jobs = _jobs(*((f"j{i}", 1, 3) for i in range(20)))
    algorithm = MTMB()
    algorithm.execute(jobs, abstract_machines(40, 40))
    assert all(len(batch) <= allowed + 1 for _, batch, allowed in algorithm.rounds)
    # 20 waiting; then 17 (3 queued), 14 (6), 11 (9), 8 (12), 3 (17)
    assert [allowed for _, _, allowed in algorithm.rounds] == [2, 2, 2, 2, 4, 6]


# ---------------------------------------------------------------- hardware selector (Sec. 4.2)


def test_the_backend_is_chosen_by_the_main_circuits_width_and_the_shortest_queue():
    jobs = _jobs(("wide", 5, 3), ("a", 2, 3), ("b", 2, 3), ("c", 2, 3))
    algorithm = MTMB(parallelism=0)
    algorithm.execute(jobs, abstract_machines(3, 5))
    assert [backend for backend, _, _ in algorithm.rounds] == ["m1", "m0", "m0", "m1"]


def test_a_cut_subcircuit_counts_once_per_subexperiment_in_its_queue():
    jobs = _jobs(("cut", 2, 3), ("a", 2, 3), ("b", 2, 3), ("c", 2, 3))
    jobs["cut"].job_info.subexperiments = [jobs["cut"].job_info.circuit] * 6
    algorithm = MTMB(parallelism=0)
    algorithm.execute(jobs, abstract_machines(5, 5))
    assert [backend for backend, _, _ in algorithm.rounds] == ["m0", "m1", "m1", "m1"]


def test_a_job_wider_than_every_backend_is_refused_by_name():
    with pytest.raises(ValueError, match="MTMB: job 'big'"):
        MTMB().execute(_jobs(("big", 6, 1)), abstract_machines(5, 5))


# ---------------------------------------------------------------- mapping optimizer (Sec. 4.3)


def test_score_weighs_two_qubit_one_qubit_and_readout_fidelity():
    device = _device(FakeVigoV2)
    region = frozenset({0, 1})
    parts = (
        1 - device.link_error(0, 1),
        1 - (device.error("sx", (0,)) + device.error("sx", (1,))) / 2,
        1 - (device.readout_error(0) + device.readout_error(1)) / 2,
    )
    assert MTMB()._score(device, region) == pytest.approx(0.4 * parts[0] + 0.3 * parts[1] + 0.3 * parts[2])


def test_the_main_circuit_gets_the_best_region():
    machines = cluster(mumbai=FakeMumbaiV2)
    device = Device(machines["mumbai"])
    jobs = {f"j{i}": scheduler_job(f"j{i}", 3) for i in range(3)}
    algorithm = MTMB()
    algorithm.execute(jobs, machines)
    best = max(device.regions(3), key=lambda region: algorithm._score(device, region))
    assert set(jobs["j0"].initial_layout) == best


def test_circuits_with_more_two_qubit_gates_are_mapped_first_after_the_main_one():
    jobs = _jobs(("main", 2, 9), ("few", 2, 8, 1), ("many", 2, 4, 5))
    algorithm = MTMB()
    algorithm.execute(jobs, cluster(mumbai=FakeMumbaiV2))
    assert [batch for _, batch, _ in algorithm.rounds] == [("main", "many", "few")]


@pytest.mark.parametrize("hops", [0, 1, 2])
def test_circuits_of_a_batch_keep_n_hops_between_them(hops):
    machines = cluster(mumbai=FakeMumbaiV2)
    device = Device(machines["mumbai"])
    jobs = {f"j{i}": scheduler_job(f"j{i}", 3) for i in range(3)}
    algorithm = MTMB(buffer_hops=hops)
    algorithm.execute(jobs, machines)
    (_, batch, _), *rest = algorithm.rounds
    assert len(batch) == 3 and not rest
    layouts = [jobs[name].initial_layout for name in batch]
    gaps = [device.separation(a, b) for i, a in enumerate(layouts) for b in layouts[i + 1:]]
    assert min(gaps) >= hops


def test_a_circuit_without_room_waits_for_a_later_round():
    """No two pairs of a T-shaped machine have a free qubit between them, those of an H do."""
    def batches(backend):
        jobs = {name: scheduler_job(name, 2) for name in "ab"}
        algorithm = MTMB()
        algorithm.execute(jobs, cluster(m=backend))
        return [batch for _, batch, _ in algorithm.rounds]

    assert batches(FakeVigoV2) == [("a",), ("b",)]
    assert batches(FakeJakartaV2) == [("a", "b")]


def test_the_main_circuit_takes_the_best_region_even_if_it_shuts_the_others_out():
    """A line of five holds 2 + 2 with a buffer, but not if the first pair is in the middle."""
    device = _device(FakeBogotaV2)
    jobs = {name: scheduler_job(name, 2) for name in "ab"}
    algorithm = MTMB()
    algorithm.execute(jobs, {"m": device.machine})
    best = max(device.regions(2), key=lambda region: algorithm._score(device, region))
    assert best in ({1, 2}, {2, 3})
    assert set(jobs["a"].initial_layout) == best
    assert [batch for _, batch, _ in algorithm.rounds] == [("a",), ("b",)]


@pytest.mark.parametrize("backend", [FakeBogotaV2, FakeJakartaV2])
def test_a_chain_gets_a_layout_without_swaps_where_its_region_is_a_line(backend):
    """The region is MTMB's choice; inside it the compiler places the qubits."""
    machines = cluster(m=backend)
    device = Device(machines["m"])
    jobs = {"chain": scheduler_job("chain", 3)}
    MTMB().execute(jobs, machines)
    assert frozenset(jobs["chain"].initial_layout) in device.regions(3)
    compiled = compile_alone(jobs["chain"].job_info, machines["m"], jobs["chain"].initial_layout)
    assert compiled.count_ops()["cx"] == 2


def test_multi_qubit_gates_leaves_out_barriers_and_measurements():
    circuit = QuantumCircuit(3, 3)
    circuit.h(0)
    circuit.cx(1, 0)
    circuit.barrier()
    circuit.ccx(0, 1, 2)
    circuit.measure(range(3), range(3))
    assert multi_qubit_gates(circuit) == 2


# ---------------------------------------------------------------- the schedule


def test_batches_run_one_after_another_on_each_backend():
    jobs = {f"j{i}": scheduler_job(f"j{i}", 2) for i in range(8)}
    algorithm = MTMB()
    schedule = algorithm.execute(jobs, cluster(bogota=FakeBogotaV2, jakarta=FakeJakartaV2))
    assert set(schedule) == set(jobs)
    for machine in ("bogota", "jakarta"):
        expected = [batch for backend, batch, _ in algorithm.rounds if backend == machine]
        queue = machine_queue(schedule, machine)
        assert [{j.job_info.job_name for j in queue if j.dispatch_order == i} for i in range(len(expected))] == [
            set(batch) for batch in expected
        ]
        for job in queue:
            waits = {d.job_name for d in job.depends_on}
            assert waits == (set(expected[job.dispatch_order - 1]) if job.dispatch_order else set())


def test_without_placement_a_batch_leaves_n_qubits_per_extra_circuit():
    jobs = _jobs(("a", 2, 3), ("b", 2, 3), ("c", 2, 3))
    algorithm = MTMB(qubit_placement=False)
    algorithm.execute(jobs, abstract_machines(5))
    assert [batch for _, batch, _ in algorithm.rounds] == [("a", "b"), ("c",)]
    assert all(job.initial_layout is None for job in jobs.values())


@pytest.mark.parametrize(
    "arguments",
    [{"weights": (0.5, 0.5)}, {"weights": (0.5, 0.5, 0.5)}, {"weights": (1.2, -0.1, -0.1)},
     {"buffer_hops": -1}, {"parallelism": -1}],
)
def test_invalid_parameters_are_refused(arguments):
    with pytest.raises(ValueError, match=next(iter(arguments))):
        MTMB(**arguments)


def test_batches_of_the_engine_are_those_of_the_schedule():
    config = SimulationConfig(
        workload=WorkloadConfig(benchmark="ghz", jobs={f"j{i}": {"qubits": 2, "shots": 128} for i in range(4)}),
        machines=["FakeBogotaV2", "FakeJakartaV2"],
    )
    summary = run_pipeline("MTMB", config=config)["execution_summary"]
    assert summary["succeeded_jobs"] == 4
    assert max(batch["logical_qubits"] for batch in summary["batches"]) == 4

"""Tests for the Cut&Shoot algorithm: cut, allocate fragment shots, split fairly, merge."""

from collections import defaultdict

import pytest
from mqt.bench import BenchmarkLevel, get_benchmark

from qsched.algorithms.heuristics.cut_and_shoot import CutAndShoot
from qsched.algorithms.registry import get_algorithm, list_algorithms
from qsched.pipeline.runner import run_pipeline
from qsched.pipeline.schedule.schedule_phase import SchedulePhase
from qsched.core.job import JobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ResultOfSchedule
from qsched.core.simulation_config import ExecutionConfig, SimulationConfig, WorkloadConfig
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeBogotaV2, FakeJakartaV2


def _ghz(name: str, qubits: int, shots: int = 1024) -> JobInfo:
    circuit = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=qubits)
    return JobInfo(job_name=name, circuit=circuit, num_qubits=qubits, shots=shots, arrival_time=0)


def _two_machines():
    return {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }


def _schedule(algorithm, jobs, machines):
    capture = ResultOfSchedule()
    scheduled = SchedulePhase(algorithm=algorithm).execute(jobs, machines, capture)
    return scheduled, capture


def test_registered_under_one_name():
    assert "CutAndShoot" in list_algorithms()
    assert isinstance(get_algorithm("CutAndShoot"), CutAndShoot)


def test_every_fragment_is_split_fairly_over_all_machines():
    jobs = {"a": _ghz("a", 3), "b": _ghz("b", 7)}
    scheduled, capture = _schedule(CutAndShoot(), jobs, _two_machines())

    assert capture.shot_distribution is True
    shards_by_fragment = defaultdict(list)
    for name, s_job in scheduled.items():
        info = s_job.job_information
        assert info.shot_parent is not None, f"{name} was not split"
        assert s_job.assigned_machine in {"belem", "bogota"}
        shards_by_fragment[info.shot_parent.job_name].append(s_job)

    # a (3q) is cut into halves, b (7q) is cut by PreSchedule: 4 fragments in all
    assert set(shards_by_fragment) == {"a_sub_A", "a_sub_B", "b_sub_A", "b_sub_B"}
    for shards in shards_by_fragment.values():
        assert sorted(s.assigned_machine for s in shards) == ["belem", "bogota"]
        assert sorted(s.job_information.shots for s in shards) == [512, 512]


def test_dispatch_order_is_fifo_per_machine():
    jobs = {"first": _ghz("first", 3), "second": _ghz("second", 3)}
    scheduled, _ = _schedule(CutAndShoot(), jobs, _two_machines())

    for machine in ("belem", "bogota"):
        queue = sorted(
            (s for s in scheduled.values() if s.assigned_machine == machine),
            key=lambda s: s.dispatch_order,
        )
        assert [s.dispatch_order for s in queue] == list(range(len(queue)))
        roots = [s.job_information.shot_parent.parent_job.job_name for s in queue]
        assert roots == sorted(roots, key=["first", "second"].index)


def test_fragment_only_goes_to_machines_that_fit_it():
    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "jakarta": MachineCharacteristic(name="jakarta", quantum_machine=FakeJakartaV2(), capacity=7),
    }
    jobs = {"wide": _ghz("wide", 6), "narrow": _ghz("narrow", 3)}
    scheduled, _ = _schedule(CutAndShoot(cut_all=False), jobs, machines)

    assert scheduled["wide"].assigned_machine == "jakarta"  # 6 qubits fit only jakarta: not split
    narrow = [s for s in scheduled.values() if s.job_information.shot_parent is not None]
    assert sorted(s.assigned_machine for s in narrow) == ["belem", "jakarta"]


@pytest.mark.parametrize(
    ("policy", "expected"),
    [("multiplier", [1024, 1024]), ("divider", [512, 512]), ("qubit_proportional", [512, 512])],
)
def test_fragment_shot_policies(policy, expected):
    scheduled, _ = _schedule(
        CutAndShoot(fragment_shot_policy=policy, shot_wise=False), {"j": _ghz("j", 4)}, _two_machines()
    )
    assert sorted(s.job_information.shots for s in scheduled.values()) == expected


def test_without_shot_wise_jobs_run_whole_on_least_loaded_machine():
    jobs = {"a": _ghz("a", 2), "b": _ghz("b", 2)}
    scheduled, capture = _schedule(CutAndShoot(cut_all=False, shot_wise=False), jobs, _two_machines())

    assert capture.shot_distribution is False
    assert {s.assigned_machine for s in scheduled.values()} == {"belem", "bogota"}


def test_unknown_policies_rejected():
    with pytest.raises(ValueError):
        CutAndShoot(fragment_shot_policy="nope")
    with pytest.raises(ValueError):
        CutAndShoot(split_policy="hellinger")


def _config(seed: int) -> SimulationConfig:
    return SimulationConfig(
        workload=WorkloadConfig(
            benchmark="ghz",
            jobs={"small": {"qubits": 3, "shots": 512}, "large": {"qubits": 7, "shots": 512}},
        ),
        machines=["FakeBelemV2", "FakeBogotaV2"],
        execution=ExecutionConfig(seed=seed),
    )


def test_end_to_end_reconstructs_every_job_reproducibly():
    first = run_pipeline("CutAndShoot", config=_config(seed=3))
    second = run_pipeline("CutAndShoot", config=_config(seed=3))

    summary = first["execution_summary"]
    assert (summary["succeeded_jobs"], summary["failed_jobs"], summary["blocked_jobs"]) == (2, 0, 0)
    assert first["shot_distribution"] is True
    assert {b["machine_name"] for b in summary["batches"]} == {"fake_belem", "fake_bogota"}
    assert 0.0 < summary["average_fidelity"] <= 1.0
    assert summary["average_fidelity"] == second["execution_summary"]["average_fidelity"]


# ------------------------------------------------- TQE 2026: allocation policies, ablations

from qsched.algorithms.heuristics.cut_and_shoot import (  # noqa: E402
    FRAGMENT_SHOT_POLICIES,
    TWO_QUBIT_ALPHA,
    CutOnly,
    ShotwiseOnly,
    Vanilla,
)


def _fragment(qubits, two_qubit_gates):
    circuit = get_benchmark("ghz", level=BenchmarkLevel.INDEP, circuit_size=max(qubits, 2))
    info = JobInfo(job_name=f"f{qubits}_{two_qubit_gates}", circuit=circuit, num_qubits=qubits, shots=1000)
    info._two_qubit = two_qubit_gates
    return info


def test_two_qubit_policies_mix_in_an_even_share_so_gate_free_fragments_still_run(monkeypatch):
    import qsched.algorithms.heuristics.cut_and_shoot as module
    monkeypatch.setattr(module, "_num_2q_gates", lambda info: info._two_qubit)
    frags = [_fragment(3, 0), _fragment(3, 4)]
    shares = FRAGMENT_SHOT_POLICIES["2qgates_proportional"](frags, 1000)
    even = (1 - TWO_QUBIT_ALPHA) * 1000 / 2
    assert shares == [int(even), int(TWO_QUBIT_ALPHA * 1000 + even)]     # alpha g_i/sum g S + (1-alpha) S/F
    exp_shares = FRAGMENT_SHOT_POLICIES["2qgates_exponential"](frags, 1000)
    assert exp_shares[0] >= int(even) and exp_shares[1] > exp_shares[0]
    q_shares = FRAGMENT_SHOT_POLICIES["qubit_exponential"]([_fragment(2, 1), _fragment(4, 1)], 1000)
    assert q_shares[1] > q_shares[0] and sum(q_shares) <= 1000


def test_ablations_switch_off_cutting_and_shot_splitting():
    machines = _two_machines()
    vanilla = _schedule(Vanilla(), {"j": _ghz("j", 4)}, machines)[0]
    assert list(vanilla) == ["j"]                                   # whole, one machine
    shotwise = _schedule(ShotwiseOnly(), {"j": _ghz("j", 4)}, machines)[0]
    assert all(j.job_information.parent_job is None for j in shotwise.values())
    assert {j.assigned_machine for j in shotwise.values()} == set(machines)   # shots split
    cut_only = _schedule(CutOnly(), {"j": _ghz("j", 4)}, machines)[0]
    assert all(j.job_information.parent_job is not None for j in cut_only.values())
    assert len({j.assigned_machine for j in cut_only.values()}) == 1          # fragments together

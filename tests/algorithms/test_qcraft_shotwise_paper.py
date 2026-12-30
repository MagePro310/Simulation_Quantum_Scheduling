"""QCRAFT_Shotwise against its paper (Bisicchia et al., IST 191, 2026, doi 10.1016/j.infsof.2025.108005)."""

from helpers import belem_bogota, belem_jakarta, machine_queue, scheduler_job
from qsched.algorithms.heuristics.cut_and_shoot import ShotwiseOnly
from qsched.algorithms.heuristics.qcraft_shotwise import QCRAFT_Shotwise, al_fifo
from qsched.core.simulation_config import SimulationConfig, WorkloadConfig
from qsched.pipeline.runner import run_pipeline

WIDTHS = {"a": 3, "b": 4, "c": 2, "d": 1, "e": 5, "f": 2}


def _root(job) -> str:
    """The submitted job a shard's shots belong to."""
    return (job.job_info.shot_parent or job.job_info).job_name


def _jobs() -> dict:
    return {name: scheduler_job(name, qubits) for name, qubits in WIDTHS.items() if qubits > 1}


def test_an_envelope_takes_the_head_then_everything_that_still_fits():
    """AL-FIFO passes b and e, which do not fit beside a, and goes on to the queue's end."""
    assert al_fifo(list("abcdef"), WIDTHS, 5) == [["a", "c"], ["b", "d"], ["e"], ["f"]]
    assert al_fifo(list("abcdef"), WIDTHS, 7) == [["a", "b"], ["c", "d", "f"], ["e"]]
    assert al_fifo([], {}, 5) == []


def test_the_head_of_the_queue_is_never_passed_over():
    queue = list("abcdef")
    for envelope in al_fifo(queue, WIDTHS, 5):
        assert envelope[0] == queue[0]
        queue = [name for name in queue if name not in envelope]


def test_shots_are_split_evenly_over_the_qpus_as_shotwise_only_does():
    schedule = QCRAFT_Shotwise().execute(_jobs(), belem_bogota())
    bare = ShotwiseOnly().execute(_jobs(), belem_bogota())
    assert {n: (j.assigned_machine, j.job_info.shots) for n, j in schedule.items()} == {
        n: (j.assigned_machine, j.job_info.shots) for n, j in bare.items()
    }
    assert {j.job_info.shots for j in schedule.values()} == {512}


def test_each_qpu_runs_its_own_queue_one_envelope_after_another():
    machines = belem_jakarta()
    schedule = QCRAFT_Shotwise().execute(_jobs(), machines)
    for machine, expected in {
        "belem": [["a", "c"], ["b"], ["e"], ["f"]],
        "jakarta": [["a", "b"], ["c", "e"], ["f"]],
    }.items():
        queue = machine_queue(schedule, machine)
        envelopes = [[_root(j) for j in queue if j.dispatch_order == i] for i in range(len(expected))]
        assert envelopes == expected
        for job in queue:
            waits = [d for d in job.depends_on if d is not None]
            previous = [j.job_info for j in queue if j.dispatch_order == job.dispatch_order - 1]
            assert [id(d) for d in waits] == [id(p) for p in previous]


def test_the_qubits_of_an_envelope_are_left_to_the_compiler():
    schedule = QCRAFT_Shotwise().execute(_jobs(), belem_bogota())
    assert all(job.initial_layout is None for job in schedule.values())


def test_the_engine_runs_the_envelopes_and_merges_the_shots():
    config = SimulationConfig(
        workload=WorkloadConfig(
            benchmark="ghz", jobs={"a": {"qubits": 3, "shots": 256}, "b": {"qubits": 4, "shots": 256},
                                   "c": {"qubits": 2, "shots": 256}},
        ),
        machines=["FakeBelemV2", "FakeBogotaV2"],
    )
    summary = run_pipeline("QCRAFT_Shotwise", config=config)["execution_summary"]
    assert summary["succeeded_jobs"] == 3
    assert sorted(batch["logical_qubits"] for batch in summary["batches"]) == [4, 4, 5, 5]

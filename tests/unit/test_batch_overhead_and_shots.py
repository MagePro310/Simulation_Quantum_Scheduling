"""Three settings that change what a shot count costs: execution.batch_overhead (a fixed time per
batch), a list of workload.generator.shots (jobs with different counts) and scheduling.cut_shots
(subexperiments run as many times the shots as their cut multiplies the variance). All leave a default run as it was."""

import math

import pytest

from helpers import benchmark_job
from qsched.algorithms.estimators import processing_time
from qsched.core.schedule_result import ResultOfSchedule
from qsched.core.simulation_config import SimulationConfig
from qsched.pipeline.input.input_phase import InputPhase
from qsched.pipeline.runner import run_pipeline

MACHINES = ["FakeVigoV2", "FakeValenciaV2"]
SHOTS = 200


def _config(*, generator=None, jobs=None, scheduling=None, **execution):
    workload = {"benchmark": "ghz"}
    workload |= {"generator": generator} if generator else {"jobs": jobs or {"a": [3, SHOTS], "b": [2, SHOTS]}}
    return {"workload": workload, "machines": MACHINES, "scheduling": scheduling or {},
            "execution": {"seed": 3, **execution}}


def _run(algorithm, **settings):
    return run_pipeline(algorithm, _config(**settings), draw_gantt=False)["execution_summary"]


def _input(config):
    return InputPhase(config).create_input(ResultOfSchedule())


def test_every_batch_takes_the_overhead_once_and_no_qubit_works_during_it():
    jobs = {"a": [3, SHOTS], "b": [2, SHOTS], "cut": [6, SHOTS]}
    before, after = (_run("RoundRobin", jobs=jobs, batch_overhead=c) for c in (0.0, 1.5))
    batches = before["batches"], after["batches"]
    assert len(batches[0]) == len(batches[1]) > 1
    assert any(any("sub" in name for name in b["job_ids"]) for b in batches[0])  # both execution paths ran
    for old, new in zip(*batches, strict=True):
        assert new["end_time"] - new["start_time"] == pytest.approx(old["end_time"] - old["start_time"] + 1.5)

        def busy(b):
            used = b.get("qubit_time")
            return used if used is not None else b["logical_qubits"] * (b["end_time"] - b["start_time"])

        assert busy(new) == pytest.approx(busy(old))


def test_the_estimate_charges_the_overhead_once_per_batch_whatever_the_circuits():
    _, plain = _input(_config())
    jobs, slow = _input(_config(batch_overhead=1.5))
    name = next(iter(plain))
    for runs in (None, 6):
        with_overhead = processing_time(jobs["a"], slow[name], runs)
        assert with_overhead == pytest.approx(processing_time(jobs["a"], plain[name], runs) + 1.5)


def test_drawn_shots_differ_between_jobs_and_leave_the_widths_alone():
    generator = {"num_jobs": 30, "min_qubits": 2, "max_qubits": 5}
    same, _ = _input(_config(generator=generator))
    choices = [256, 1024, 4096]
    drawn, _ = _input(_config(generator={**generator, "shots": choices}))
    again, _ = _input(_config(generator={**generator, "shots": choices}))
    assert {j.shots for j in same.values()} == {1024}
    assert {j.shots for j in drawn.values()} == set(choices)
    assert [j.num_qubits for j in drawn.values()] == [j.num_qubits for j in same.values()]
    assert [j.shots for j in drawn.values()] == [j.shots for j in again.values()]
    with pytest.raises(ValueError, match="positive shot counts"):
        _input(_config(generator={**generator, "shots": [0, 5]}))


@pytest.mark.parametrize(("algorithm", "cut_type", "factor"), [
    ("RoundRobin", "gate", 1.5), ("CutAndShoot", "gate", 1.5), ("RoundRobin", "wire", 2.0),
])
def test_gamma_shots_scale_with_the_variance_of_the_cut(algorithm, cut_type, factor):
    results = [
        _run(algorithm, jobs={"cut": [6, SHOTS]}, scheduling={"cut_type": cut_type, "cut_shots": policy})
        for policy in ("job", "gamma")
    ]

    def shots_run(result):  # by subcircuit: shot shards add up
        total = {}
        for batch in result["batches"]:
            for name in batch["job_ids"]:
                piece = name.split("_shot")[0]
                total[piece] = total.get(piece, 0) + batch["shots"]
        return sum(total.values())

    assert shots_run(results[1]) == pytest.approx(shots_run(results[0]) * factor)
    assert results[1]["makespan"] > results[0]["makespan"]


def test_gamma_shots_leave_uncut_jobs_alone():
    before, after = (_run("FFD", scheduling={"cut_shots": policy}) for policy in ("job", "gamma"))
    assert before["batches"] == after["batches"]


def test_scim_milq_estimates_a_planned_cut_with_the_shots_it_will_run():
    from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper as Helper

    job = benchmark_job("j", 3, "qftentangled", shots=1000)
    plan = Helper.estimate_cut(job, [2, 1])
    assert Helper.subexperiment_shots(1000, plan.variance_factor) == 1000  # outside a session: the job's own
    with Helper.session(cut_shots="gamma"):
        planned = Helper.subexperiment_shots(1000, plan.variance_factor)
        assert {child.job_info.shots for child in Helper.cut_job(job, [2, 1]).values()} == {planned}
        assert planned == math.ceil(1000 * plan.variance_factor) > 2000
        assert Helper.subexperiment_shots(1000, 1.0) == 1000  # nothing cut


@pytest.mark.parametrize(("benchmark", "qubits", "sizes", "shots"), [
    ("ghz", 6, [5, 1], 1536),           # one CNOT
    ("dj", 6, [3, 3], 3456),            # three CNOTs
    ("grover", 2, [1, 1], 1536),        # a controlled phase of pi, whose 1.5 is not exact in floating point
    ("qftentangled", 3, [2, 1], 2061),  # coefficients of different size: gamma/rho would be 0.76, i.e. 1024
])
def test_gamma_shots_follow_the_squared_coefficients(benchmark, qubits, sizes, shots):
    from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper as Helper

    job = benchmark_job("j", qubits, benchmark, shots=1024)
    with Helper.session(cut_shots="gamma"):
        assert {child.job_info.shots for child in Helper.cut_job(job, sizes).values()} == {shots}


def test_gamma_shots_give_a_cut_the_variance_bound_of_the_whole_circuit():
    """The bound of the paper's proposition, worst case over the subexperiments' values: sum a^2 / shots <= 1 / s."""
    from qsched.pipeline.schedule.cutting.schedule_cutter_helper import SchedulingCutterHelper as Helper

    job = benchmark_job("j", 3, "qftentangled", shots=1024)
    with Helper.session(cut_shots="gamma"):
        child = next(iter(Helper.cut_job(job, [2, 1]).values())).job_info
    squares = [weight**2 for weight, _ in job.cutting_context.coefficients]
    assert len(squares) == len(child.subexperiments) == 216
    assert sum(squares) / child.shots <= 1 / 1024 < sum(squares) / (child.shots - 1)


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError, match="batch_overhead"):
        SimulationConfig.from_dict({"execution": {"batch_overhead": -1}})
    with pytest.raises(ValueError, match="cut_shots"):
        SimulationConfig.from_dict({"scheduling": {"cut_shots": "twice"}})

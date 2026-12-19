"""Both batch paths compile the same way, and scheduling latency is measured the same way
for every algorithm."""

import time

from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeBogotaV2

from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ResultOfSchedule
from qsched.pipeline.execution.circuit_composer import CircuitPreparation
from qsched.pipeline.execution.orchestrator import ExecutionPhase
from qsched.pipeline.execution.timeline_reporter import TimelineReporter
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper
from qsched.pipeline.schedule.schedule_phase import SchedulePhase


def _ghz(name: str, qubits: int) -> JobInfo:
    circuit = get_benchmark("ghz", level=BenchmarkLevel.INDEP, circuit_size=qubits)
    return JobInfo(job_name=name, circuit=circuit, num_qubits=qubits, shots=256, arrival_time=0)


def _belem() -> MachineCharacteristic:
    return MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5)


class RecordingLayout:
    """Records each call and leaves the layout to Qiskit."""

    def __init__(self):
        self.calls: list[tuple[str, ...]] = []

    def get_initial_layout(self, backend, jobs):
        self.calls.append(tuple(jobs))


def test_standard_path_uses_layout_and_alap_schedule():
    prepared = CircuitPreparation().prepare_batch(
        _belem(), {"a": _ghz("a", 2)}, seed=1, initial_layout=[4, 3]
    )
    layout = prepared.transpiled_circuit.layout.initial_virtual_layout(filter_ancillas=True)
    assert [layout[q] for q in prepared.merged_circuit.qubits] == [4, 3]
    assert prepared.transpiled_circuit.op_start_times is not None  # scheduled


def test_machine_optimization_level_drives_engine_and_estimates(monkeypatch):
    """build_pass_manager takes the level from the machine, so the engine's batches and the
    algorithms' estimates (estimators.compile_jobs) compile at the same level."""
    import pytest

    from qsched.algorithms import estimators
    from qsched.pipeline.execution import circuit_composer

    levels = []
    original = circuit_composer.generate_preset_pass_manager

    def recording(**kwargs):
        levels.append(kwargs["optimization_level"])
        return original(**kwargs)

    monkeypatch.setattr(circuit_composer, "generate_preset_pass_manager", recording)
    for level in (0, 1, 2, 3):
        machine = MachineCharacteristic(
            name="belem", quantum_machine=FakeBelemV2(), capacity=5, optimization_level=level
        )
        CircuitPreparation().prepare_batch(machine, {"a": _ghz("a", 3)}, seed=1)
        estimators.compile_jobs(machine, {"a": _ghz("a", 3)})
    assert levels == [0, 0, 1, 1, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="optimization_level"):
        MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5, optimization_level=4)


def test_layout_strategy_is_called_on_both_paths():
    big = SchedulingCutterHelper.cut_job(_ghz("big", 7), cluster_sizes=[5, 2])
    scheduler_job = {**big, "plain": SchedulerJobInfo(job_info=_ghz("plain", 3))}
    placement = {"plain": "belem", "big_sub_A": "bogota", "big_sub_B": "bogota"}
    for order, (name, machine) in enumerate(placement.items()):
        scheduler_job[name].assigned_machine = machine
        scheduler_job[name].dispatch_order = order
    machines = {
        "belem": _belem(),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    layout = RecordingLayout()
    phase = ExecutionPhase(layout_strategy=layout, reporter=TimelineReporter())
    results = phase.execute(machines, scheduler_job, seed=0)

    assert ("plain",) in layout.calls           # standard path
    assert ("big_sub_A",) in layout.calls       # joint path
    assert results["big"].status == "SUCCEEDED"


class CuttingAlgorithm:
    """Cuts one job (made slow on purpose), prints, and assigns everything to one machine."""

    def execute(self, scheduler_job, machines):
        print("noisy algorithm output")
        jobs = dict(scheduler_job)
        jobs.update(SchedulingCutterHelper.cut_job(jobs.pop("wide"), cluster_sizes=[2, 2]))
        for order, s_job in enumerate(jobs.values()):
            s_job.assigned_machine = "belem"
            s_job.dispatch_order = order
        return jobs


def test_latency_excludes_subexperiment_generation(monkeypatch, capsys):
    cutter = SchedulingCutterHelper._cutter
    original = cutter.cut_by_partition_sizes

    def slow_cut(*args, **kwargs):
        time.sleep(0.3)
        return original(*args, **kwargs)

    monkeypatch.setattr(cutter, "cut_by_partition_sizes", slow_cut)
    capture = ResultOfSchedule()
    SchedulePhase(algorithm=CuttingAlgorithm()).execute(
        {"wide": _ghz("wide", 4), "small": _ghz("small", 2)}, {"belem": _belem()}, capture
    )

    assert capture.cutting_time >= 0.3
    assert capture.schedule_latency < 0.3
    assert "noisy algorithm output" in capsys.readouterr().out  # held back, then printed


class SlowLoadingAlgorithm:
    """Loads a 'model' in prepare(), as the learned algorithms do."""

    def __init__(self):
        self.prepared_with = None

    def prepare(self, machines):
        time.sleep(0.3)
        self.prepared_with = list(machines)

    def execute(self, scheduler_job, machines):
        for order, job in enumerate(scheduler_job.values()):
            job.assigned_machine, job.dispatch_order = "belem", order
        return scheduler_job


def test_prepare_runs_before_the_clock_and_counts_as_setup_time():
    algorithm = SlowLoadingAlgorithm()
    capture = ResultOfSchedule()
    SchedulePhase(algorithm=algorithm).execute({"small": _ghz("small", 2)}, {"belem": _belem()}, capture)

    assert algorithm.prepared_with == ["belem"]
    assert capture.setup_time >= 0.3
    assert capture.schedule_latency < 0.3


class MustNotRun:
    def execute(self, scheduler_job, machines):
        raise AssertionError("execute was called with an empty batch")


def test_an_empty_batch_never_reaches_the_algorithm():
    capture = ResultOfSchedule()
    assert SchedulePhase(algorithm=MustNotRun()).execute({}, {"belem": _belem()}, capture) == {}

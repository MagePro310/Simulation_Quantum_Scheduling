"""LO wire cutting (scheduling.cut_type = wire | auto) through qiskit-addon-cutting.

Wire cuts only serve cuts that need every subcircuit to fit a width (mandatory cuts and
cut_jobs); cuts into caller-fixed sizes stay gate cuts. Correctness is checked without
noise: the reconstruction from ideal subexperiment samples must match the exact output.
"""

import pytest
from qiskit_aer.primitives import SamplerV2

from qsched.pipeline.execution.circuit_reconstructor import CircuitReconstructor
from qsched.pipeline.input.benchmark_circuits import load_benchmark_circuit
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper
from qsched.pipeline.schedule.cutting.cut_placement import CutBudgetExceeded
from qsched.pipeline.schedule.pre_schedule import PreSchedulePhase
from qsched.core.job import JobInfo
from qsched.core.simulation_config import SchedulingConfig


@pytest.fixture
def cut_type():
    """Set SchedulingCutterHelper.cut_type for one test and restore the default after."""
    saved = (SchedulingCutterHelper.cut_type, SchedulingCutterHelper.max_subexperiments)

    def set_type(value):
        SchedulingCutterHelper.cut_type = value

    yield set_type
    SchedulingCutterHelper.cut_type, SchedulingCutterHelper.max_subexperiments = saved


def _job(benchmark, qubits, name="j"):
    circuit = load_benchmark_circuit(benchmark, qubits)
    return JobInfo(job_name=name, circuit=circuit, num_qubits=qubits, shots=1024)


def test_wire_cut_fits_the_width_and_adds_a_qubit_per_cut(cut_type):
    cut_type("wire")
    job = _job("ghz", 7)
    children = SchedulingCutterHelper.cut_to_fit(job, 5)
    widths = sorted(c.job_information.num_qubits for c in children.values())
    context = job.cutting_context
    assert max(widths) <= 5
    assert sum(widths) == 7 + context.num_wire_cuts       # each wire cut adds a qubit
    assert context.num_wire_cuts == context.num_cuts == 1
    assert job.cutting_overhead == pytest.approx(16.0)    # LO wire cut: gamma^2 = 16
    for child in children.values():                      # 8 QPD terms per wire
        assert len(child.job_information.subexperiments) == 8


def test_plan_predicts_the_generated_subexperiments(cut_type):
    cut_type("wire")
    job = _job("ghz", 10)
    plan = SchedulingCutterHelper.estimate_fit(job, 5)
    children = SchedulingCutterHelper.cut_to_fit(job, 5)
    assert plan.kind == "lo" and plan.num_wire_cuts == 2
    assert sorted(plan.widths) == sorted(c.job_information.num_qubits for c in children.values())
    assert all(len(c.job_information.subexperiments) == plan.num_subexperiments == 64 for c in children.values())


def test_auto_keeps_the_cheaper_gate_cut(cut_type):
    cut_type("auto")
    plan = SchedulingCutterHelper.estimate_fit(_job("ghz", 7), 5, cluster_sizes=[5, 2])
    assert plan.num_wire_cuts == 0 and plan.num_subexperiments == 6     # 1 CNOT (9) beats 1 wire (16)


def test_gate_type_is_the_unchanged_default(cut_type):
    assert SchedulingConfig().cut_type == "gate"
    cut_type("gate")
    job = _job("ghz", 7)
    children = SchedulingCutterHelper.cut_to_fit(job, 5, cluster_sizes=[5, 2])
    assert sorted(c.job_information.num_qubits for c in children.values()) == [2, 5]
    assert job.cutting_context.num_wire_cuts == 0


@pytest.mark.parametrize("benchmark, qubits, width", [("ghz", 6, 4), ("dj", 5, 3)])
def test_noiseless_reconstruction_of_a_wire_cut_matches_the_exact_output(cut_type, benchmark, qubits, width):
    cut_type("wire")
    job = _job(benchmark, qubits)
    children = SchedulingCutterHelper.cut_to_fit(job, width)
    assert job.cutting_context.num_wire_cuts >= 1
    sampler = SamplerV2(seed=7)
    context = job.cutting_context
    for child in children.values():
        info = child.job_information
        context.sub_results[info.partition_label] = sampler.run(info.subexperiments, shots=20000).result()
    _, _, fidelity, _, _ = CircuitReconstructor.reconstruct_distribution(context, shots=20000, seed=0)
    assert fidelity > 0.99


def test_mandatory_cut_uses_the_cut_type_and_rejects_what_it_cannot_cut(cut_type):
    cut_type("wire")
    phase = PreSchedulePhase(exceed_cutting_policy="greedy")
    jobs = {"g": _job("ghz", 7, "g"), "small": _job("ghz", 3, "small")}
    scheduled = phase.execute_mandatory_cut(jobs, max_capacity=5)
    assert "small" in scheduled and "g" not in scheduled
    assert all(j.job_information.num_qubits <= 5 for j in scheduled.values())
    assert jobs["g"].cutting_context.num_wire_cuts == 1

    SchedulingCutterHelper.max_subexperiments = 7        # below one wire cut's 8
    phase = PreSchedulePhase(exceed_cutting_policy="greedy")
    phase.execute_mandatory_cut({"g": _job("ghz", 7, "g")}, max_capacity=5)
    assert "g" in phase.rejected


def test_wire_mode_refuses_rather_than_falling_back_to_gate_cuts(cut_type):
    cut_type("wire")
    with pytest.raises(CutBudgetExceeded):
        SchedulingCutterHelper.cut_to_fit(_job("grover", 5), 4)    # no usable wire cut


def test_invalid_cut_type_is_rejected():
    with pytest.raises(ValueError):
        SchedulingConfig(cut_type="locc")
    assert SchedulingConfig.from_dict({"cut_type": "WIRE"}).cut_type == "wire"

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from mqt.bench import BenchmarkLevel, get_benchmark

from qsched.core.job import JobInfo, SchedulerJobInfo
from qsched.core.machine import MachineCharacteristic
from qsched.core.schedule_result import ResultOfSchedule
from qiskit_ibm_runtime.fake_provider import FakeBelemV2, FakeBogotaV2
from qsched.pipeline.schedule.cutting import CircuitCutter, SchedulingCutterHelper
from qsched.pipeline.schedule.pre_schedule import PreSchedulePhase
from qsched.pipeline.schedule.schedule_phase import SchedulePhase
from qsched.algorithms.ffd import FFD
from qsched.algorithms.ffd_v2 import FFD_v2
from qsched.algorithms.adaptive_ffd import Adaptive_FFD


def test_circuit_cutter_decomposition():
    cutter = CircuitCutter()
    qc = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)
    parent_job = JobInfo(job_name="job_test_7q", circuit=qc, num_qubits=7, shots=1024)

    children = cutter.cut_by_partition_sizes(parent_job, partition_sizes=[5, 2])

    assert len(children) == 2
    assert "job_test_7q_sub_A" in children
    assert "job_test_7q_sub_B" in children

    child_A = children["job_test_7q_sub_A"]
    child_B = children["job_test_7q_sub_B"]

    assert child_A.num_qubits == 5
    assert child_B.num_qubits == 2
    assert child_A.parent_job is parent_job
    assert child_B.parent_job is parent_job
    assert parent_job.children_jobs == children
    assert parent_job.cutting_context is not None
    assert parent_job.cutting_overhead == 9.0
    assert child_A.cutting_overhead == 9.0
    assert child_B.cutting_overhead == 9.0


def test_pre_schedule_phase_integration():
    """Test PreSchedulePhase with default greedy policy on oversized circuits."""
    pre_phase = PreSchedulePhase()
    qc_small = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)
    qc_large = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)

    origin_jobs = {
        "job_small": JobInfo(job_name="job_small", circuit=qc_small, num_qubits=3, shots=1024),
        "job_large": JobInfo(job_name="job_large", circuit=qc_large, num_qubits=7, shots=1024),
    }

    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    scheduled = pre_phase.execute(origin_jobs, machines)

    # job_small fits within 5 qubits and must remain uncut in PreSchedulePhase
    assert "job_small" in scheduled
    assert scheduled["job_small"].job_information.num_qubits == 3

    # job_large exceeds 5 qubits and must be cut with greedy policy -> [5, 2]
    assert "job_large" not in scheduled
    assert "job_large_sub_A" in scheduled
    assert "job_large_sub_B" in scheduled
    assert scheduled["job_large_sub_A"].job_information.num_qubits == 5
    assert scheduled["job_large_sub_B"].job_information.num_qubits == 2
    assert origin_jobs["job_large"].cutting_overhead == 9.0


def test_pre_schedule_phase_half_policy():
    """Test PreSchedulePhase with half cutting policy on oversized circuits."""
    pre_phase = PreSchedulePhase(exceed_cutting_policy="half")
    qc_large = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)

    origin_jobs = {
        "job_large": JobInfo(job_name="job_large", circuit=qc_large, num_qubits=7, shots=1024),
    }

    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    scheduled = pre_phase.execute(origin_jobs, machines)

    assert "job_large" not in scheduled
    assert "job_large_sub_A" in scheduled
    assert "job_large_sub_B" in scheduled
    # Half cut policy yields 4 qubits and 3 qubits
    assert scheduled["job_large_sub_A"].job_information.num_qubits == 4
    assert scheduled["job_large_sub_B"].job_information.num_qubits == 3


def test_pre_schedule_phase_set_policy_and_invariant():
    """Test policy setter and capacity invariant check in PreSchedulePhase."""
    pre_phase = PreSchedulePhase(exceed_cutting_policy="greedy")
    assert pre_phase.exceed_cutting_policy == "greedy"
    pre_phase.set_exceed_cutting_policy("half")
    assert pre_phase.exceed_cutting_policy == "half"

    # Test invariant validation raises ValueError when a job exceeds max_capacity
    violating_job = JobInfo(job_name="huge_job", num_qubits=10)
    scheduler_jobs = {
        "huge_job": SchedulerJobInfo(job_information=violating_job)
    }
    with pytest.raises(ValueError, match="Invariant violated"):
        PreSchedulePhase._verify_capacity_invariant(scheduler_jobs, max_capacity=5)


def test_scheduling_cutter_helper():
    """Test SchedulingCutterHelper chops eligible uncut circuits into smaller halves."""
    qc2 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=2)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    jobs = {
        "j2": SchedulerJobInfo(job_information=JobInfo(job_name="j2", circuit=qc2, num_qubits=2, shots=1024)),
        "j3": SchedulerJobInfo(job_information=JobInfo(job_name="j3", circuit=qc3, num_qubits=3, shots=1024)),
    }

    chopped = SchedulingCutterHelper.cut_jobs(jobs, target_qubits=5)

    # j2 (2 qubits) chopped into 2 subcircuits of 1 qubit
    assert "j2" not in chopped
    assert "j2_sub_A" in chopped
    assert "j2_sub_B" in chopped
    assert chopped["j2_sub_A"].job_information.num_qubits == 1
    assert chopped["j2_sub_B"].job_information.num_qubits == 1

    # j3 (3 qubits) chopped into [2, 1] qubits
    assert "j3" not in chopped
    assert "j3_sub_A" in chopped
    assert "j3_sub_B" in chopped
    assert chopped["j3_sub_A"].job_information.num_qubits == 2
    assert chopped["j3_sub_B"].job_information.num_qubits == 1


def test_ffd_v2_cutting_and_reordering():
    """Test FFD_v2 autonomously chops incoming circuits and re-orders largest-first."""
    qc2 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=2)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    scheduler_job = {
        "j2": SchedulerJobInfo(job_information=JobInfo(job_name="j2", circuit=qc2, num_qubits=2, shots=1024)),
        "j3": SchedulerJobInfo(job_information=JobInfo(job_name="j3", circuit=qc3, num_qubits=3, shots=1024)),
    }

    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    ffd_v2 = FFD_v2()
    result = ffd_v2.execute(scheduler_job, machines)

    # All jobs were chopped: j3 -> [2, 1], j2 -> [1, 1]
    assert len(result) == 4
    assert "j3_sub_A" in result  # 2 qubits
    assert "j3_sub_B" in result  # 1 qubit
    assert "j2_sub_A" in result  # 1 qubit
    assert "j2_sub_B" in result  # 1 qubit

    # All subjobs must have an assigned machine and dispatch order
    for s_job in result.values():
        assert s_job.assigned_machine in machines
        assert s_job.dispatch_order is not None


def test_ffd_v2_end_to_end_flow():
    """Test full pipeline with PreSchedule, FFD_v2, and ExecutionPhase."""
    from qsched.pipeline.execution.orchestrator import ExecutionPhase

    qc2 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=2)
    qc7 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)

    origin_jobs = {
        "j2": JobInfo(job_name="j2", circuit=qc2, num_qubits=2, shots=1024),
        "j7": JobInfo(job_name="j7", circuit=qc7, num_qubits=7, shots=1024),
    }

    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    capture_res = ResultOfSchedule()
    phase = SchedulePhase(algorithm=FFD_v2(), exceed_cutting_policy="greedy")
    scheduled = phase.execute(origin_jobs, machines, capture_res)

    # PreSchedule cuts j7 into [5, 2]
    # FFD_v2 cuts j2 into [1, 1] (j7's subcircuits are already cut, so they are not nested)
    assert "j7_sub_A" in scheduled
    assert "j7_sub_B" in scheduled
    assert "j2_sub_A" in scheduled
    assert "j2_sub_B" in scheduled

    # Run execution phase to ensure reconstruction succeeds
    exec_phase = ExecutionPhase()
    results = exec_phase.execute(machines, scheduled, capture_result_schedule=capture_res)

    # Both parent jobs must have reconstructed results
    assert "j7" in results
    assert "j2" in results
    assert results["j7"].status == "SUCCEEDED"
    assert results["j2"].status == "SUCCEEDED"
    assert results["j7"].reconstructed_distribution is not None
    assert results["j2"].reconstructed_distribution is not None


def test_cutting_overhead_aggregation():
    from qsched.core.schedule_result import ExecutionSummary
    from qsched.pipeline.execution.metrics_calculator import MetricsCalculator
    from qsched.core.job import ExecutionResult

    summary = ExecutionSummary()
    # Simulate two cut jobs: one with overhead 81, another with overhead 30, and one uncut job (overhead 0)
    job1 = JobInfo(job_name="job1", cutting_overhead=81.0)
    job2 = JobInfo(job_name="job2", cutting_overhead=30.0)
    job3 = JobInfo(job_name="job3", cutting_overhead=0.0)

    results = {
        "job1": ExecutionResult(job_info=job1, status="SUCCEEDED", cutting_overhead=81.0, start_time=0.0, end_time=1.0),
        "job2": ExecutionResult(job_info=job2, status="SUCCEEDED", cutting_overhead=30.0, start_time=1.0, end_time=2.0),
        "job3": ExecutionResult(job_info=job3, status="SUCCEEDED", cutting_overhead=0.0, start_time=2.0, end_time=3.0),
    }

    MetricsCalculator.calculate_metrics(summary, results, machines={}, now=3.0)
    # Total cutting overhead must sum: 81 + 30 + 0 = 111
    assert summary.total_cutting_overhead == 111.0


def test_cutter_pipeline_helpers():
    from qiskit import QuantumCircuit

    cutter = CircuitCutter()

    # _prepare_clean_circuit
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    assert qc.num_clbits == 2
    clean = cutter._prepare_clean_circuit(qc)
    assert clean.num_clbits == 0
    assert clean.num_qubits == 2

    # _build_computational_observables
    pauli_list, z_strings = cutter._build_computational_observables(2)
    assert len(z_strings) == 4
    assert set(z_strings) == {"II", "IZ", "ZI", "ZZ"}
    assert len(pauli_list) == 4


def test_pre_schedule_phase_decomposed_helpers():
    from qsched.core.job import JobInfo
    from qsched.core.machine import MachineCharacteristic
    from qiskit_ibm_runtime.fake_provider import FakeBelemV2

    machines = {"belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5)}
    assert SchedulingCutterHelper.get_max_capacity(machines) == 5
    assert SchedulingCutterHelper.get_max_capacity({}) == 0

    pre_phase = PreSchedulePhase(exceed_cutting_policy="half")
    job_7q = JobInfo(job_name="j7", num_qubits=7)
    job_3q = JobInfo(job_name="j3", num_qubits=3)

    # _is_oversized:
    assert pre_phase._is_oversized(job_7q, 5) is True
    assert pre_phase._is_oversized(job_3q, 5) is False

    # _wrap_uncut_job
    wrapped = pre_phase._wrap_uncut_job(job_3q)
    assert wrapped.job_information is job_3q
    assert wrapped.assigned_machine is None


def test_pre_schedule_phase_preserves_smaller_circuits():
    """Verify that PreSchedulePhase only cuts oversized circuits and preserves smaller ones."""
    qc7 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    origin_jobs = {
        "job_large": JobInfo(job_name="job_large", circuit=qc7, num_qubits=7, shots=1024),
        "job_small": JobInfo(job_name="job_small", circuit=qc3, num_qubits=3, shots=1024),
    }
    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    pre_phase = PreSchedulePhase(exceed_cutting_policy="greedy")
    scheduled = pre_phase.execute(origin_jobs, machines)

    # 1. job_large (7q > 5q) was cut in PreSchedule using greedy into [5, 2]
    assert "job_large" not in scheduled
    assert "job_large_sub_A" in scheduled
    assert "job_large_sub_B" in scheduled
    assert scheduled["job_large_sub_A"].job_information.num_qubits == 5
    assert scheduled["job_large_sub_B"].job_information.num_qubits == 2

    # 2. job_small (3q <= 5q) is preserved UNCUT in PreSchedulePhase
    assert "job_small" in scheduled
    assert scheduled["job_small"].job_information.num_qubits == 3


def test_scheduling_cutter_helper_cut_jobs_with_target_qubits():
    """Verify SchedulingCutterHelper.cut_jobs cuts eligible circuits with target_qubits."""
    qc7 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    jobs = {
        "job_large": SchedulerJobInfo(job_information=JobInfo(job_name="job_large", circuit=qc7, num_qubits=7, shots=1024)),
        "job_small": SchedulerJobInfo(job_information=JobInfo(job_name="job_small", circuit=qc3, num_qubits=3, shots=1024)),
    }

    # Cut with target_qubits=5
    cut_res = SchedulingCutterHelper.cut_jobs(jobs, target_qubits=5)

    # job_large (7q) -> split into [4, 3] (balanced <= 5)
    assert "job_large" not in cut_res
    assert "job_large_sub_A" in cut_res
    assert "job_large_sub_B" in cut_res

    # job_small (3q) -> split into [2, 1]
    assert "job_small" not in cut_res
    assert "job_small_sub_A" in cut_res
    assert "job_small_sub_B" in cut_res


def test_scheduling_cutter_helper_cut_job_preserves_constraints():
    """Verify SchedulingCutterHelper.cut_job preserves dependencies, shots, and sets parent/child links."""
    qc4 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=4)
    dep_job = JobInfo(job_name="dep_job", num_qubits=2)
    parent_job = JobInfo(
        job_name="test_p4",
        circuit=qc4,
        num_qubits=4,
        shots=2048,
        arrival_time=1.5,
        priority=3,
    )
    s_job = SchedulerJobInfo(
        job_information=parent_job,
        depends_on=[dep_job],
    )

    # Cut into cluster_sizes=[2, 2]
    sub_jobs = SchedulingCutterHelper.cut_job(s_job, cluster_sizes=[2, 2])

    assert len(sub_jobs) == 2
    assert "test_p4_sub_A" in sub_jobs
    assert "test_p4_sub_B" in sub_jobs

    child_A = sub_jobs["test_p4_sub_A"]
    child_B = sub_jobs["test_p4_sub_B"]

    # Check qubit sizes
    assert child_A.job_information.num_qubits == 2
    assert child_B.job_information.num_qubits == 2

    # Check preserved constraints
    assert child_A.job_information.shots == 2048
    assert child_B.job_information.shots == 2048
    assert child_A.job_information.arrival_time == 1.5
    assert child_B.job_information.arrival_time == 1.5
    assert child_A.job_information.priority == 3
    assert child_B.job_information.priority == 3
    assert child_A.depends_on == [dep_job]
    assert child_B.depends_on == [dep_job]

    # Check parent/child links
    assert child_A.job_information.parent_job is parent_job
    assert child_B.job_information.parent_job is parent_job
    assert parent_job.children_jobs == {
        "test_p4_sub_A": child_A.job_information,
        "test_p4_sub_B": child_B.job_information,
    }
    assert parent_job.cutting_context is not None


def test_scheduling_cutter_helper_can_cut():
    """Verify can_cut checks 1-level hierarchy and minimum qubits."""
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)
    root_job = JobInfo(job_name="root", circuit=qc3, num_qubits=3)
    already_cut = JobInfo(job_name="child", circuit=qc3, num_qubits=3, parent_job=root_job)
    one_qubit_job = JobInfo(job_name="q1", circuit=None, num_qubits=1)

    assert SchedulingCutterHelper.can_cut(root_job, min_qubits=2) is True
    assert SchedulingCutterHelper.can_cut(already_cut, min_qubits=2) is False
    assert SchedulingCutterHelper.can_cut(one_qubit_job, min_qubits=2) is False


def test_scheduling_cutter_helper_calculate_cluster_sizes():
    """Verify calculation of cluster sizes for half and greedy modes."""
    # Half mode
    assert SchedulingCutterHelper.calculate_cluster_sizes(7, 5, mode="half") == [4, 3]
    assert SchedulingCutterHelper.calculate_cluster_sizes(12, 5, mode="half") == [4, 4, 4]
    assert SchedulingCutterHelper.calculate_cluster_sizes(4, 5, mode="half") == [2, 2]

    # Greedy mode
    assert SchedulingCutterHelper.calculate_cluster_sizes(7, 5, mode="greedy") == [5, 2]
    assert SchedulingCutterHelper.calculate_cluster_sizes(12, 5, mode="greedy") == [5, 5, 2]
    assert SchedulingCutterHelper.calculate_cluster_sizes(4, 5, mode="greedy") == [2, 2]

    with pytest.raises(ValueError, match="Unknown cutting mode"):
        SchedulingCutterHelper.calculate_cluster_sizes(7, 5, mode="balanced")


def test_circuit_cutter_cut_by_partition_sizes():
    """Verify CircuitCutter.cut_by_partition_sizes directly cuts into explicit sizes."""
    cutter = CircuitCutter()
    qc = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)
    parent_job = JobInfo(job_name="j7", circuit=qc, num_qubits=7, shots=1024)

    children = cutter.cut_by_partition_sizes(parent_job, partition_sizes=[4, 3])
    assert len(children) == 2
    assert children["j7_sub_A"].num_qubits == 4
    assert children["j7_sub_B"].num_qubits == 3


def test_concrete_schedule_phase_auto_detects_optional_cutting():
    """Verify SchedulePhase auto-detects optional cutting performed by FFD_v2."""
    qc7 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    origin_jobs = {
        "job_large": JobInfo(job_name="job_large", circuit=qc7, num_qubits=7, shots=1024),
        "job_small": JobInfo(job_name="job_small", circuit=qc3, num_qubits=3, shots=1024),
    }
    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    # Case 1: Standard FFD does not perform optional cutting on job_small
    capture_ffd = ResultOfSchedule()
    phase_ffd = SchedulePhase(algorithm=FFD(), exceed_cutting_policy="greedy")
    res_ffd = phase_ffd.execute(origin_jobs, machines, capture_ffd)
    assert capture_ffd.optional_cutting is False
    assert "job_small" in res_ffd  # Kept uncut

    # Case 2: FFD_v2 performs circuit cutting on job_small
    capture_v2 = ResultOfSchedule()
    phase_v2 = SchedulePhase(algorithm=FFD_v2(), exceed_cutting_policy="greedy")
    res_v2 = phase_v2.execute(origin_jobs, machines, capture_v2)
    assert capture_v2.optional_cutting is True
    assert "job_small_sub_A" in res_v2
    assert "job_small_sub_B" in res_v2


def test_ffd_v2_end_to_end_simulation_and_reconstruction():
    """Full end-to-end integration test: PreSchedule -> FFD_v2 -> Execution -> Reconstruct."""
    from qsched.pipeline.execution.orchestrator import ExecutionPhase

    qc7 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    origin_jobs = {
        "job_large": JobInfo(job_name="job_large", circuit=qc7, num_qubits=7, shots=1024),
        "job_small": JobInfo(job_name="job_small", circuit=qc3, num_qubits=3, shots=1024),
    }
    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    capture_res = ResultOfSchedule()
    phase = SchedulePhase(algorithm=FFD_v2(), exceed_cutting_policy="greedy")
    scheduled = phase.execute(origin_jobs, machines, capture_res)

    # 4 subcircuits generated:
    # job_large -> [5, 2] (PreSchedule mandatory cut)
    # job_small -> [2, 1] (FFD_v2 cutting helper)
    assert len(scheduled) == 4
    assert "job_large_sub_A" in scheduled
    assert "job_large_sub_B" in scheduled
    assert "job_small_sub_A" in scheduled
    assert "job_small_sub_B" in scheduled

    # Execute simulation and reconstruction
    exec_phase = ExecutionPhase()
    results = exec_phase.execute(machines, scheduled, capture_result_schedule=capture_res)

    # Both parent circuits must succeed and have reconstructed distributions
    assert results["job_large"].status == "SUCCEEDED"
    assert results["job_small"].status == "SUCCEEDED"
    assert results["job_large"].reconstructed_distribution is not None
    assert results["job_small"].reconstructed_distribution is not None


def test_estimate_overhead_fast_calculation():
    """Verify estimate_overhead accurately calculates QPD overhead without full experiment generation."""
    qc = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=5)
    job = JobInfo(job_name="test_ghz", circuit=qc, num_qubits=5)

    # Estimate overhead for cutting into [3, 2]
    overhead_3_2 = SchedulingCutterHelper.estimate_overhead(job, [3, 2])
    assert overhead_3_2 > 0.0

    # Compare with actual cut_job overhead
    subcircuits = SchedulingCutterHelper.cut_job(job, [3, 2])
    assert job.cutting_overhead == overhead_3_2


def test_adaptive_ffd_on_the_fly_slack_cutting():
    """Verify Adaptive_FFD dynamically cuts a circuit into [slack, remainder] to fill idle machine capacity."""
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)
    qc4 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=4)

    # Machine capacity = 5.
    # Job 1 needs 3 qubits -> leaves 2 qubits slack in round 0.
    # Job 2 needs 4 qubits -> cannot fit directly in 2 qubits slack.
    # Adaptive_FFD should cut Job 2 into [2, 2]:
    # - 2 qubits fills the slack in round 0 (3 + 2 = 5 qubits, 100% full!).
    # - The other 2 qubits goes to round 1.
    origin_jobs = {
        "j_fit": JobInfo(job_name="j_fit", circuit=qc3, num_qubits=3, shots=1024),
        "j_slack_cut": JobInfo(job_name="j_slack_cut", circuit=qc4, num_qubits=4, shots=1024),
    }
    machines = {
        "m1": MachineCharacteristic(name="m1", quantum_machine=FakeBelemV2(), capacity=5),
    }

    capture = ResultOfSchedule()
    phase = SchedulePhase(algorithm=Adaptive_FFD(), exceed_cutting_policy="greedy")
    scheduled = phase.execute(origin_jobs, machines, capture)

    # j_slack_cut (4q) was scheduled first into the 5q machine uncut
    assert "j_slack_cut" in scheduled
    # j_fit (3q) did not fit into the 1q remaining slack, so it was cut into [1, 2] to fill round 0
    assert "j_fit_sub_A" in scheduled
    assert "j_fit_sub_B" in scheduled
    assert scheduled["j_fit_sub_A"].job_information.num_qubits == 1
    assert scheduled["j_fit_sub_B"].job_information.num_qubits == 2

    # Round 0 is packed with j_slack_cut (4q) and j_fit_sub_A (1q) -> exactly 5 qubits (100% full)
    round0_jobs = [j for j in scheduled.values() if not j.depends_on]
    total_q_r0 = sum(j.job_information.num_qubits for j in round0_jobs)
    assert total_q_r0 == 5

    # Auto-detection should mark optional cutting as True with 'algorithm_defined' policy
    assert capture.optional_cutting is True
    assert capture.optional_cutting_policy == "algorithm_defined"


def test_adaptive_ffd_no_unnecessary_cuts():
    """Verify Adaptive_FFD does NOT cut when circuits naturally fit into bins."""
    qc2 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=2)
    qc3 = get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3)

    origin_jobs = {
        "j1": JobInfo(job_name="j1", circuit=qc2, num_qubits=2, shots=1024),
        "j2": JobInfo(job_name="j2", circuit=qc3, num_qubits=3, shots=1024),
    }
    machines = {
        "m1": MachineCharacteristic(name="m1", quantum_machine=FakeBelemV2(), capacity=5),
    }

    capture = ResultOfSchedule()
    phase = SchedulePhase(algorithm=Adaptive_FFD(), exceed_cutting_policy="greedy")
    scheduled = phase.execute(origin_jobs, machines, capture)

    # Both jobs fit perfectly (2 + 3 = 5), so no cutting occurred
    assert "j1" in scheduled
    assert "j2" in scheduled
    assert capture.optional_cutting is False


def test_joint_batch_runs_uncut_circuit_once():
    """Joint circuit i runs subexperiment variant i; an uncut job sharing the batch must
    appear only in the first one, or its time is charged once per variant."""
    from qsched.pipeline.execution.circuit_composer import CircuitPreparation

    big = JobInfo(job_name="big", circuit=get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7), num_qubits=7, shots=1024)
    sub_b = SchedulingCutterHelper.cut_job(big, cluster_sizes=[5, 2])["big_sub_B"].job_information
    small = JobInfo(job_name="small", circuit=get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=2), num_qubits=2, shots=1024)

    circuits, meta = CircuitPreparation.compose_joint_cutting_batch({"big_sub_B": sub_b, "small": small})

    assert len(circuits) == len(sub_b.subexperiments) > 1
    with_small = [i for i, qc in enumerate(circuits) if any(cr.name == "meas_small" for cr in qc.cregs)]
    assert with_small == [0]
    assert all(any(cr.name == "obs_big_sub_B" for cr in qc.cregs) for qc in circuits)
    assert meta["small"] == {"type": "uncut", "meas": "meas_small"}


def test_uncut_job_in_joint_batch_keeps_all_its_shots():
    from qsched.pipeline.execution import SilentTimelineReporter
    from qsched.pipeline.execution.orchestrator import ExecutionPhase

    big = JobInfo(job_name="big", circuit=get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=7), num_qubits=7, shots=512)
    subs = SchedulingCutterHelper.cut_job(big, cluster_sizes=[5, 2])
    small = SchedulerJobInfo(job_information=JobInfo(
        job_name="small", circuit=get_benchmark("ghz", level=BenchmarkLevel.ALG, circuit_size=3), num_qubits=3, shots=512))
    scheduled = {**subs, "small": small}
    for order, (name, machine) in enumerate({"big_sub_A": "belem", "big_sub_B": "bogota", "small": "bogota"}.items()):
        scheduled[name].assigned_machine = machine
        scheduled[name].dispatch_order = order
    machines = {
        "belem": MachineCharacteristic(name="belem", quantum_machine=FakeBelemV2(), capacity=5),
        "bogota": MachineCharacteristic(name="bogota", quantum_machine=FakeBogotaV2(), capacity=5),
    }

    phase = ExecutionPhase(reporter=SilentTimelineReporter())
    results = phase.execute(machines, scheduled)

    joint = next(b for b in phase.execution_summary.batches if "small" in b.job_ids)
    assert "big_sub_B" in joint.job_ids
    # small (3q) runs only in the first of the joint circuits, big_sub_B (2q) in all of them
    duration = joint.end_time - joint.start_time
    assert 2 * duration < joint.occupied_qubit_time < joint.logical_qubits * duration
    assert results["small"].status == "SUCCEEDED"
    assert sum(results["small"].distribution_with_noise.values()) == 512
    assert results["big"].status == "SUCCEEDED"

"""QOS follows its paper and code: fidelity estimates per QPU, pairs bundled by
compatibility on a shared best QPU, and the balanced scheduling score."""


import pytest
from qiskit import QuantumCircuit

from helpers import assert_one_at_a_time, belem_jakarta, scheduler_job
from qsched.algorithms.heuristics.qos import QOS, entanglement_ratio, parallelism


def test_supermarq_features():
    ghz = QuantumCircuit(3)
    ghz.h(0)
    ghz.cx(0, 1)
    ghz.cx(1, 2)
    ghz.measure_all()
    assert entanglement_ratio(ghz) == pytest.approx(2 / 3)
    assert parallelism(ghz) == pytest.approx(0.0)  # 3 gates in 3 layers: fully serial
    wide = QuantumCircuit(4)
    wide.h(range(4))
    assert parallelism(wide) == pytest.approx(1.0)  # 4 gates in 1 layer


def test_compatibility_follows_the_paper_with_the_codes_er_pa_terms():
    algorithm = QOS()
    algorithm._machines = belem_jakarta()
    jobs = {"a": scheduler_job("a", 2), "b": scheduler_job("b", 3)}
    algorithm._jobs = jobs
    a, b = jobs["a"].job_info.circuit, jobs["b"].job_info.circuit
    long, short = (a, b) if a.depth() >= b.depth() else (b, a)
    u_eff = long.num_qubits / 7 + short.depth() / long.depth() * short.num_qubits / 7
    expected = (
        0.25 * u_eff
        + 0.25 * (1 - entanglement_ratio(a)) * (1 - entanglement_ratio(b))
        + 0.5 * (1 - parallelism(a)) * (1 - parallelism(b))
    )
    assert algorithm.compatibility("a", "b", "jakarta") == pytest.approx(expected)


def test_compatible_pair_on_its_best_qpu_runs_as_one_batch():
    algorithm = QOS(threshold=0.0)
    result = algorithm.execute({"a": scheduler_job("a", 2), "b": scheduler_job("b", 2)}, belem_jakarta())
    assert algorithm.bundles == [("a", "b")]
    assert result["a"].assigned_machine == result["b"].assigned_machine
    assert result["a"].dispatch_order == result["b"].dispatch_order


def test_no_bundle_below_the_threshold_or_without_room_for_the_buffer():
    strict = QOS(threshold=2.0)  # qc never exceeds 1
    strict.execute({"a": scheduler_job("a", 2), "b": scheduler_job("b", 2)}, belem_jakarta())
    assert strict.bundles == []
    algorithm = QOS(threshold=0.0)
    algorithm.execute({"a": scheduler_job("a", 3), "b": scheduler_job("b", 4)}, belem_jakarta())  # 3 + 4 + 1 > 7
    assert algorithm.bundles == []


def test_multiprogramming_can_be_switched_off():
    algorithm = QOS(threshold=0.0, multiprogramming=False)
    algorithm.execute({"a": scheduler_job("a", 2), "b": scheduler_job("b", 2)}, belem_jakarta())
    assert algorithm.bundles == []


def test_balanced_score_keeps_the_best_qpu_until_its_queue_outweighs_the_fidelity_gain():
    algorithm = QOS()
    algorithm._machines = belem_jakarta()
    best, other = ("belem", 0.9, 1.0), ("jakarta", 0.8, 1.0)
    assert algorithm.score(best, other, {"belem": 0.0, "jakarta": 0.0}, 2) <= 0   # equal queues: stay
    assert algorithm.score(best, other, {"belem": 5.0, "jakarta": 0.0}, 2) > 0    # busy best QPU: move


def test_jobs_on_one_qpu_run_one_unit_at_a_time():
    jobs = {f"j{i}": scheduler_job(f"j{i}", 3) for i in range(4)}
    result = QOS(multiprogramming=False).execute(jobs, belem_jakarta())
    assert_one_at_a_time(result, consecutive_orders=True)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        QOS(alpha=0.5, beta=0.5, gamma=0.5)
    with pytest.raises(ValueError):
        QOS(fid_weight=1.5)

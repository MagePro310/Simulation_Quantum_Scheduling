"""Qonductor follows its paper: NSGA-II over job-to-QPU vectors minimising mean JCT and
mean error (Eq. 1), then pseudo-weight selection by a user preference (Eq. 2)."""


import numpy as np
import pytest

from helpers import assert_one_at_a_time, belem_jakarta, scheduler_job
from qsched.algorithms.optimizers.qonductor import Qonductor, _CycleProblem, pseudo_weight_choice


def test_objectives_follow_equation_1():
    exec_time = np.array([[1.0, 2.0], [3.0, 1.0], [2.0, 2.0]])
    error = np.array([[0.1, 0.2], [0.3, 0.1], [0.2, 0.4]])
    waiting = np.array([0.5, 0.0])
    problem = _CycleProblem(exec_time, error, np.array([1, 1, 1]), np.array([5, 5]), waiting)
    f1, f2 = problem.objectives(np.array([[0, 1, 0]]))[0]
    # QPU 0 holds jobs 0 and 2 (1 + 2 s), QPU 1 holds job 1 (1 s); every job's JCT is its
    # QPU's waiting time plus all execution times on that QPU
    assert f1 == pytest.approx(((0.5 + 3.0) * 2 + (0.0 + 1.0)) / 3)
    assert f2 == pytest.approx((0.1 + 0.1 + 0.2) / 3)


def test_pseudo_weights_follow_equation_2():
    F = np.array([[1.0, 0.3], [2.0, 0.2], [3.0, 0.1]])
    assert pseudo_weight_choice(F, (1.0, 0.0)) == 0   # JCT priority: lowest f1
    assert pseudo_weight_choice(F, (0.0, 1.0)) == 2   # fidelity priority: lowest error
    assert pseudo_weight_choice(F, (0.5, 0.5)) == 1
    assert pseudo_weight_choice(np.array([[1.0, 0.3]]), (0.5, 0.5)) == 0  # one-point front


def test_preference_moves_the_choice_along_one_front():
    jobs = lambda: {f"j{i}": scheduler_job(f"j{i}", q) for i, q in enumerate((2, 3, 4, 5, 2, 3, 6))}
    results = {}
    for preference in [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]:
        algorithm = Qonductor(preference=preference, pop_size=40, max_generations=80)
        algorithm.execute(jobs(), belem_jakarta())
        results[preference] = algorithm.cycles[0]["objectives"]
    jct = [results[p][0] for p in [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]]
    error = [results[p][1] for p in [(1.0, 0.0), (0.5, 0.5), (0.0, 1.0)]]
    assert jct == sorted(jct)
    assert error == sorted(error, reverse=True)


def test_jobs_beyond_one_cycle_see_the_earlier_cycles_as_waiting_time():
    jobs = {f"j{i}": scheduler_job(f"j{i}", 2) for i in range(5)}
    algorithm = Qonductor(cycle_size=2, pop_size=20, max_generations=20)
    result = algorithm.execute(jobs, belem_jakarta())
    assert [c["jobs"] for c in algorithm.cycles] == [2, 2, 1]
    assert all(c["objectives"][0] > 0 for c in algorithm.cycles)
    assert_one_at_a_time(result)


def test_capacity_is_respected():
    result = Qonductor(pop_size=30, max_generations=40).execute(
        {"wide": scheduler_job("wide", 6), "a": scheduler_job("a", 2), "b": scheduler_job("b", 3)}, belem_jakarta()
    )
    assert result["wide"].assigned_machine == "jakarta"


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        Qonductor(preference=(0.7, 0.7))
    with pytest.raises(ValueError):
        Qonductor(cycle_size=0)

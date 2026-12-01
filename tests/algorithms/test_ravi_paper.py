"""Ravi follows its paper: per job, the machine maximising a signed sum of predicted
fidelity and queue time (Sec. V-C), with the Only-Fid and Only-WT baselines."""


import pytest

from helpers import assert_one_at_a_time, belem_jakarta, scheduler_job
from qsched.algorithms.heuristics.ravi import Ravi


def _jobs(n, qubits=3):
    return {f"j{i}": scheduler_job(f"j{i}", qubits) for i in range(n)}


def test_only_fid_sends_every_job_to_its_best_fidelity_machine():
    algorithm = Ravi(policy="only_fid")
    algorithm.execute(_jobs(4), belem_jakarta())
    best = {name: max(d["utility"], key=d["utility"].get) for name, d in algorithm.decisions.items()}
    assert all(d["machine"] == best[name] for name, d in algorithm.decisions.items())
    assert len({d["machine"] for d in algorithm.decisions.values()}) == 1  # same circuits, same best QPU


def test_only_wt_alternates_onto_the_shortest_queue():
    algorithm = Ravi(policy="only_wt")
    algorithm.execute(_jobs(4), belem_jakarta())
    for decision in algorithm.decisions.values():
        assert decision["queue"][decision["machine"]] == min(decision["queue"].values())


def test_utility_is_fidelity_minus_normalised_queue_time():
    algorithm = Ravi(max_queue_time=2.0)
    assert algorithm._utility(0.8, 1.0, 2.0) == pytest.approx(0.8 - 0.5)


def test_utility_starts_on_the_best_machine_and_spreads_as_its_queue_grows():
    algorithm = Ravi()
    algorithm.execute(_jobs(6), belem_jakarta())
    decisions = list(algorithm.decisions.values())
    first = decisions[0]
    assert first["machine"] == max(first["utility"], key=first["utility"].get)
    assert len({d["machine"] for d in decisions}) == 2


def test_jobs_wider_than_a_machine_go_where_they_fit_and_run_one_at_a_time():
    jobs = {"wide": scheduler_job("wide", 6), **_jobs(3)}
    result = Ravi().execute(jobs, belem_jakarta())
    assert result["wide"].assigned_machine == "jakarta"
    assert_one_at_a_time(result)


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        Ravi(policy="random")
    with pytest.raises(ValueError):
        Ravi(queue_coefficient=-0.5)
    with pytest.raises(ValueError):
        Ravi(max_queue_time=0)

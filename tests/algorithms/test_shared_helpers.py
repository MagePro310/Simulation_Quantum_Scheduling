"""Helpers the algorithms share (`algorithms/common.py`, `algorithms/estimators.py`)."""

import pytest
from qiskit_ibm_runtime.fake_provider import FakeBelemV2

from helpers import abstract_machines, cluster, scheduler_job
from qsched.algorithms.common import arrival_order, round_robin
from qsched.algorithms.estimators import fits, fitting_machines, representative_job
from qsched.core.machine import MachineCharacteristic
from qsched.pipeline.schedule.cutting import SchedulingCutterHelper


def test_usable_qubits_is_the_smaller_of_capacity_and_backend_width():
    backend = FakeBelemV2()     # 5 qubits
    assert MachineCharacteristic("wide", backend, capacity=9).usable_qubits == 5
    assert MachineCharacteristic("narrow", backend, capacity=3).usable_qubits == 3
    assert abstract_machines(7)["m0"].usable_qubits == 7     # no backend: the capacity


def test_fitting_machines_keeps_machine_order_and_names_the_algorithm_when_none_fits():
    machines = abstract_machines(5, 3, 7)
    assert fitting_machines("j", scheduler_job("j", 4), machines, "X") == ["m0", "m2"]
    with pytest.raises(ValueError, match="X: job 'j' fits no machine"):
        fitting_machines("j", scheduler_job("j", 8), machines, "X")


def test_round_robin_skips_machines_that_are_not_candidates():
    candidates = {"a": ["m0", "m1"], "b": ["m0"], "c": ["m0", "m1"], "d": ["m0", "m1"]}
    assert round_robin("abcd", candidates, ["m0", "m1"]) == {"a": "m0", "b": "m0", "c": "m1", "d": "m0"}


def test_arrival_order_breaks_ties_by_input_order():
    jobs = {n: scheduler_job(n, 2, arrival_time=t) for n, t in [("late", 2.0), ("b", 0.0), ("a", None)]}
    assert arrival_order(jobs) == ["b", "a", "late"]


def test_representative_job_of_a_cut_piece_is_one_plain_subexperiment():
    piece = SchedulingCutterHelper.cut_job(scheduler_job("big", 6), cluster_sizes=[4, 2])["big_sub_A"].job_info
    single = representative_job(piece)
    assert single.circuit is piece.subexperiments[0]
    assert single.subexperiments is None and single.parent_job is None
    assert fits(piece, cluster(belem=FakeBelemV2)["belem"])

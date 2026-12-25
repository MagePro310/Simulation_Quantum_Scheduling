"""What the algorithms do in each case of analysis.yaml, and whether its predictions hold.

A case changes one characteristic of its reference case. A prediction says who gains or loses
what by it, and `through` which mechanism: the outcome alone cannot tell why it changed. Both
are read from the runs, seed by seed:

- A case that only changes a setting runs the same workloads as its reference, so an
  algorithm is compared with itself.
- Otherwise the workloads differ (24 jobs take longer than 6 for everyone), or the setting
  changes everyone's value (`relative: true`, e.g. a fixed time per batch), so makespan and
  fidelity are first taken relative to RoundRobin on the same workload. RoundRobin reacts to no
  characteristic and always runs one job at a time.
"""

from __future__ import annotations

import functools
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from analysis_stats import _default_of, holm, wilcoxon_pair
from summarize import _float

from qsched.analysis.metrics import parse_batches_json

BLIND = "RoundRobin"  # the algorithm workloads are compared through
MIN_SEEDS = 6  # with fewer, no signed-rank test reaches p < 0.05
OUTCOMES = {"makespan": -1, "average_fidelity": 1}  # the sign of "better"

Cell = dict[str, dict[str, dict]]  # algorithm -> seed -> row
Index = dict[tuple[str, str, str], Cell]  # (scenario, benchmark, factors that are not the default)


class Quantity(NamedTuple):
    """How a value of a run is compared between two cases."""

    label: str
    scale: Callable[[float], float]  # differences are taken on this scale
    relative: bool  # to BLIND on the same workload, when the two cases' workloads differ or the case asks for it
    flat: float  # a mean change smaller than this is none


def _same(value: float) -> float:
    return value


QUANTITIES = {
    "makespan": Quantity("makespan", math.log, True, 0.05),  # less than one batch more or less in any case
    "average_fidelity": Quantity("fidelity", _same, True, 0.002),
    "jobs_per_batch": Quantity("jobs per batch", _same, False, 0.05),
    "busiest_batches": Quantity("batches on the busiest machine", math.log, True, 0.05),
    "load_imbalance": Quantity("busy time of the busiest machine over the mean", math.log, True, 0.05),
    "batch_shots": Quantity("shots per batch", math.log, False, 0.01),
    "crosstalk_exposure": Quantity("crosstalk exposure", _same, False, 0.01),
    "best_machine_share": Quantity("share of the qubit time on the machine with the lowest error", _same, False, 0.01),
    "used_error": Quantity("error of the machines used", math.log, False, 0.01),
    "gates_per_job": Quantity("two-qubit gates per job and shot", math.log1p, False, 0.01),
    "cutting_overhead": Quantity("cutting overhead", math.log1p, False, 0.01),
}
MECHANISMS = [name for name in QUANTITIES if name not in OUTCOMES]


# ----------------------------------------------------------------------
# Reading the runs
# ----------------------------------------------------------------------

def factors_key(factors: dict, study: dict) -> str:
    """The varied settings that are not at their default, as a key."""
    return json.dumps({k: v for k, v in factors.items() if v != _default_of(study, k)}, sort_keys=True)


def index_rows(rows: list[dict], study: dict) -> Index:
    """Rows by cell, algorithm and seed; a run that several experiments use counts once."""
    index: Index = defaultdict(lambda: defaultdict(dict))
    keys: dict[str, str] = {}
    for row in rows:
        text = row["factors"] or "{}"
        if text not in keys:
            keys[text] = factors_key(json.loads(text), study)
        index[row["scenario"], row["benchmark"], keys[text]][row["algorithm"]].setdefault(str(row["seed"]), row)
    return index


def cell_of(case: dict, index: Index, study: dict) -> Cell:
    """The runs of one case: its scenario, circuit family and varied settings."""
    key = case["scenario"], case["benchmark"], factors_key(case.get("factors") or {}, study)
    return index.get(key, {})


@functools.cache
def machine_errors(backend_class: str) -> tuple[str, float, float]:
    """(machine name, median two-qubit error, median readout error) of a fake backend."""
    from qsched.backends import get_fake_backend

    backend = get_fake_backend(backend_class)
    target = backend.target
    gates, readout = [], []
    for name in target.operation_names:
        errors = [p.error for p in (target[name] or {}).values() if p is not None and p.error is not None]
        if name == "measure":
            readout = errors
        elif getattr(target.operation_from_name(name), "num_qubits", 0) == 2:
            gates += [e for e in errors if e < 1]  # 1: the gate is marked as broken
    return backend.name, statistics.median(gates), statistics.median(readout)


def machine_error(backend_class: str) -> tuple[str, float]:
    """(machine name, median two-qubit error + median readout error) of a fake backend."""
    name, gate, readout = machine_errors(backend_class)
    return name, gate + readout


def mechanisms_of(row: dict, study: dict) -> dict[str, float]:
    """The mechanism variables of one run; {} if it has no complete result."""
    batches = [b for b in parse_batches_json(row.get("batches_json") or "") if b.get("status") == "SUCCEEDED"]
    if row.get("timed_out") or row.get("incomplete") or not batches:
        return {}
    errors = dict(machine_error(m) for m in study["machine_sets"][row["machine_set"]])
    per_machine: dict[str, int] = defaultdict(int)
    busy: dict[str, float] = defaultdict(float)
    qubit_time: dict[str, float] = defaultdict(float)
    for b in batches:
        per_machine[b["machine_name"]] += 1
        busy[b["machine_name"]] += b["end_time"] - b["start_time"]
        used = b.get("qubit_time")
        qubit_time[b["machine_name"]] += used if used is not None else b["logical_qubits"] * (b["end_time"] - b["start_time"])
    total = sum(qubit_time.values())
    job_shots = sum(b["shots"] * len(b["job_ids"]) for b in batches)
    return {
        "jobs_per_batch": sum(len(b["job_ids"]) for b in batches) / len(batches),
        "busiest_batches": max(per_machine.values()),
        "load_imbalance": max(busy.values()) * len(errors) / sum(busy.values()),
        "batch_shots": sum(b["shots"] for b in batches) / len(batches),
        "crosstalk_exposure": _float(row["crosstalk_exposure"]) or 0.0,
        "best_machine_share": qubit_time.get(min(errors, key=errors.__getitem__), 0.0) / total,
        "used_error": sum(errors[name] * t for name, t in qubit_time.items()) / total,
        "gates_per_job": sum(b["shots"] * b["two_qubit_gates"] for b in batches) / job_shots,
        "cutting_overhead": _float(row["total_cutting_overhead"]) or 0.0,
    }


def value_of(row: dict | None, quantity: str, study: dict) -> float | None:
    """A quantity of one run on its scale of comparison; None if the run has no value for it."""
    if row is None:
        return None
    if quantity in OUTCOMES:
        value = _float(row[quantity])
    else:
        if "_mechanisms" not in row:
            row["_mechanisms"] = mechanisms_of(row, study)
        value = row["_mechanisms"].get(quantity)
    return None if value is None else QUANTITIES[quantity].scale(value)


# ----------------------------------------------------------------------
# From case to case
# ----------------------------------------------------------------------

def changes(case: dict, reference: dict, algorithm: str, quantity: str, index: Index, study: dict) -> dict[str, float]:
    """seed -> change of a quantity from the reference case to the case (see the module docstring)."""
    same_workload = all(case[k] == reference[k] for k in ("scenario", "benchmark"))
    relative = QUANTITIES[quantity].relative and (case.get("relative", False) or not same_workload)
    cells = cell_of(case, index, study), cell_of(reference, index, study)

    def level(cell: Cell, seed: str) -> float | None:
        value = value_of(cell.get(algorithm, {}).get(seed), quantity, study)
        if value is None or not relative:
            return value
        blind = value_of(cell.get(BLIND, {}).get(seed), quantity, study)
        return None if blind is None else value - blind

    out = {}
    for seed in cells[0].get(algorithm, {}):
        now, before = level(cells[0], seed), level(cells[1], seed)
        if now is not None and before is not None:
            out[seed] = now - before
    return out


def case_mechanisms(cases: list[dict], order: list[str], index: Index, study: dict) -> list[dict]:
    """Per case and algorithm: the mean of every quantity, and its mean change against the reference.

    A change of a quantity compared on a log scale is given as a ratio minus 1.
    """
    by_name = {c["name"]: c for c in cases}
    records = []
    for case in cases:
        cell = cell_of(case, index, study)
        reference = by_name.get(case.get("reference", ""))
        for algorithm in (a for a in order if a in cell):
            record = {"case": case["name"], "reference": case.get("reference", ""), "algorithm": algorithm,
                      "seeds": len(cell[algorithm])}
            for name in QUANTITIES:
                raw = [_raw(row, name, study) for row in cell[algorithm].values()]
                known = [v for v in raw if v is not None]
                record[name] = float(np.mean(known)) if known else ""
                if reference:
                    change = list(changes(case, reference, algorithm, name, index, study).values())
                    record[f"{name}_change"] = _readable(float(np.mean(change)), name) if change else ""
            records.append(record)
    return records


def _raw(row: dict, quantity: str, study: dict) -> float | None:
    """A quantity of one run as measured."""
    if value_of(row, quantity, study) is None:
        return None
    return _float(row[quantity]) if quantity in OUTCOMES else row["_mechanisms"][quantity]


def _readable(change: float, quantity: str) -> float:
    return change if QUANTITIES[quantity].scale is _same else math.expm1(change)


# ----------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------

def members(names: list[str], decisions: dict[str, list[str]], order: list[str]) -> list[str]:
    """The algorithms named; a decision stands for its algorithms, "all" for every one."""
    named = [a for name in names for a in (order if name == "all" else decisions.get(name, [name]))]
    return [a for a in order if a in named]


def _group_change(case: dict, reference: dict, who: list[str], quantity: str, index: Index, study: dict) -> tuple[list[str], np.ndarray]:
    """(the algorithms with runs in both cases, the group's mean change per seed they all completed)."""
    each = {a: changes(case, reference, a, quantity, index, study) for a in who}
    each = {a: by_seed for a, by_seed in each.items() if by_seed}
    if not each:
        return [], np.array([])
    seeds = sorted(set.intersection(*(set(by_seed) for by_seed in each.values())), key=int)
    return list(each), np.array([np.mean([by_seed[s] for by_seed in each.values()]) for s in seeds])


def _sign(direction: str, quantity: str) -> int:
    """The predicted sign of a change: 0 for `same`."""
    if quantity in OUTCOMES:
        return {"better": 1, "worse": -1, "same": 0}[direction] * OUTCOMES[quantity]
    return {"up": 1, "down": -1, "same": 0}[direction]


def _holds(change: float, p: float, sign: int, flat: float, alpha: float) -> bool | None:
    """A change is as predicted (True), the contrary (False), or neither shown (None)."""
    if sign == 0:
        if abs(change) < flat:
            return True
        return False if p < alpha else None
    if abs(change) < flat or p >= alpha:
        return None
    return bool(change * sign > 0)


def _verdict(seeds: int, outcome: bool | None, through: bool | None) -> str:
    if seeds < MIN_SEEDS:
        return "too few seeds"
    if outcome is None:
        return "no effect shown"
    if not outcome:
        return "contradicted"
    return "confirmed" if through else "right outcome, other cause"


def predictions(cases: list[dict], decisions: dict[str, list[str]], order: list[str], index: Index, study: dict, alpha: float) -> list[dict]:
    """Every prediction of the cases against the runs.

    One test per prediction and one for its mechanism: Wilcoxon signed-rank on the group's
    mean change per seed, Holm over all of them together. `confirmed` needs both to change as
    predicted; `same` means a mean change below the quantity's `flat`.
    """
    by_name = {c["name"]: c for c in cases}
    records, p_values = [], []
    for case in cases:
        for expect in case.get("expect") or []:
            reference = by_name[case["reference"]]
            (mechanism, mechanism_direction), = expect["through"].items()
            who, outcome = _group_change(case, reference, members(expect["who"], decisions, order), expect["metric"], index, study)
            _, through = _group_change(case, reference, who, mechanism, index, study)
            if not len(outcome) or not len(through):
                continue
            p_values += [wilcoxon_pair(x, np.zeros(len(x)), False)["p"] for x in (outcome, through)]
            records.append({
                "case": case["name"], "reference": reference["name"], "who": " ".join(expect["who"]),
                "algorithms": len(who), "seeds": len(outcome),
                "metric": expect["metric"], "expected": expect["direction"], "change": float(outcome.mean()),
                "through": mechanism, "through_expected": mechanism_direction, "through_change": float(through.mean()),
            })
    corrected = holm(p_values)
    for i, r in enumerate(records):
        r["p_holm"], r["through_p_holm"] = corrected[2 * i], corrected[2 * i + 1]
        held = [
            _holds(r[change], r[p], _sign(r[direction], r[name]), QUANTITIES[r[name]].flat, alpha)
            for name, direction, change, p in (
                ("metric", "expected", "change", "p_holm"),
                ("through", "through_expected", "through_change", "through_p_holm"),
            )
        ]
        r["verdict"] = _verdict(r["seeds"], *held)
        r["change"], r["through_change"] = _readable(r["change"], r["metric"]), _readable(r["through_change"], r["through"])
    return records

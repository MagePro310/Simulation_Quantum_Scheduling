#!/usr/bin/env python3
"""Do the proxies that schedulers decide by order schedules as the measured outcome does?

Algorithms choose machines by calibration error or by an estimated success probability, pack
jobs to raise utilization, and many papers report such quantities instead of running the
circuits. Within one block (a cell of analysis.yaml at one seed: same workload, same settings),
every algorithm's schedule has a proxy value and a measured outcome; Kendall's tau between the
two says whether the proxy orders the schedules as the measurement does.

Post-hoc and exploratory: analysis.yaml has no prediction about it. Each proxy has the sign of
the relation it is read with (a higher success probability means a higher fidelity, more jobs
per batch a shorter makespan, ...), and tau is multiplied by it: > 0 means the proxy orders the
schedules as it is assumed to. A block whose proxy or outcome is the same for every algorithm
tells nothing and is left out; so are timed-out runs and runs that lost jobs.

Writes <csv dir>/analysis/proxies.csv: per proxy, outcome and experiment (and `all`), the
number of blocks, mean and median tau, and the share of blocks with a significant tau of the
assumed sign (`agree`) and of the other sign (`against`). Each experiment has a row that pools
its scenarios (`scenario` = `all`) and one row per scenario.

    python experiments/analysis/proxies.py experiments/results/full/runs.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from mechanisms import Index, index_rows, machine_errors, mechanisms_of
from scipy import stats
from summarize import _float, load, load_study, write_csv

from qsched.analysis.metrics import parse_batches_json

MIN_ALGORITHMS = 5  # with fewer, no Kendall tau reaches p < 0.05


class Proxy(NamedTuple):
    """A quantity a scheduler or an abstract evaluation reads in place of a measured outcome."""

    name: str
    outcome: str
    sign: int  # the sign of the relation the proxy is read with


PROXIES = (
    Proxy("used_error", "average_fidelity", -1),
    Proxy("success_probability", "average_fidelity", 1),
    Proxy("crosstalk_exposure", "average_fidelity", -1),
    Proxy("jobs_per_batch", "average_fidelity", -1),
    Proxy("cluster_qubit_utilization", "average_fidelity", -1),
    Proxy("busiest_batches", "makespan", 1),
    Proxy("jobs_per_batch", "makespan", -1),
    Proxy("cluster_qubit_utilization", "makespan", -1),
)
FROM_MECHANISMS = ("used_error", "crosstalk_exposure", "jobs_per_batch", "busiest_batches")


def success_probability(row: dict, study: dict) -> float | None:
    """Mean estimated success probability of the jobs of a run, prod(1 - error) from calibration.

    A job in a batch of n jobs is given 1/n of the batch's two-qubit gates and measured qubits,
    each failing with the machine's median two-qubit and readout error. The engine measures
    something else: per-edge errors, crosstalk and the reconstruction of cut jobs.
    """
    batches = [b for b in parse_batches_json(row.get("batches_json") or "") if b.get("status") == "SUCCEEDED"]
    if not batches:
        return None
    errors = {name: (gate, readout) for name, gate, readout in map(machine_errors, study["machine_sets"][row["machine_set"]])}
    total, jobs = 0.0, 0
    for b in batches:
        gate, readout = errors[b["machine_name"]]
        n = len(b["job_ids"])
        log_success = b["two_qubit_gates"] * math.log1p(-gate) + b["logical_qubits"] * math.log1p(-readout)
        total += n * math.exp(log_success / n)
        jobs += n
    return total / jobs


def proxy_value(row: dict, name: str, study: dict) -> float | None:
    """One proxy of one run; None if the run has no complete result."""
    if row.get("timed_out") or row.get("incomplete"):
        return None
    if name in FROM_MECHANISMS:
        if "_mechanisms" not in row:
            row["_mechanisms"] = mechanisms_of(row, study)
        return row["_mechanisms"].get(name)
    if name == "success_probability":
        if "_success_probability" not in row:
            row["_success_probability"] = success_probability(row, study)
        return row["_success_probability"]
    return _float(row.get(name, ""))


def block_tau(rows: list[dict], proxy: Proxy, study: dict) -> tuple[float, float] | None:
    """(signed tau, p) between a proxy and its outcome over the algorithms of one block."""
    pairs = [
        (x, y) for row in rows
        if (x := proxy_value(row, proxy.name, study)) is not None and (y := _float(row[proxy.outcome])) is not None
    ]
    if len(pairs) < MIN_ALGORITHMS:
        return None
    x, y = np.array(pairs).T
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    tau, p = stats.kendalltau(x, y)
    return proxy.sign * float(tau), float(p)


def proxy_agreement(index: Index, study: dict, alpha: float) -> list[dict]:
    """Per proxy, experiment and scenario (each also `all`): how often the proxy orders a block's schedules right."""
    found: dict[tuple[Proxy, str, str], list[tuple[float, float]]] = defaultdict(list)
    for (scenario, *_), cell in index.items():
        experiment = next(iter(next(iter(cell.values())).values()))["experiment"]
        for seed in sorted({s for by_seed in cell.values() for s in by_seed}, key=int):
            rows = [by_seed[seed] for by_seed in cell.values() if seed in by_seed]
            for proxy in PROXIES:
                result = block_tau(rows, proxy, study)
                if result is not None:
                    for group in (("all", "all"), (experiment, "all"), (experiment, scenario)):
                        found[proxy, *group].append(result)
    order = {name: i for i, name in enumerate(dict.fromkeys(p.name for p in PROXIES))}
    records = [_summary(*group, results, alpha) for group, results in found.items()]
    return sorted(records, key=lambda r: (
        r["outcome"], order[r["proxy"]], r["experiment"] != "all", r["experiment"], r["scenario"] != "all", r["scenario"],
    ))


def _summary(proxy: Proxy, experiment: str, scenario: str, results: list[tuple[float, float]], alpha: float) -> dict:
    taus = np.array([tau for tau, _ in results])
    significant = np.array([p < alpha for _, p in results])
    return {
        "proxy": proxy.name, "outcome": proxy.outcome, "sign": proxy.sign, "experiment": experiment,
        "scenario": scenario, "blocks": len(results), "tau_mean": float(taus.mean()), "tau_median": float(np.median(taus)),
        "agree": float(np.mean(significant & (taus > 0))), "against": float(np.mean(significant & (taus < 0))),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <csv dir>/analysis")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    rows = load(args.csv)
    study = load_study(args.csv)
    records = proxy_agreement(index_rows(rows, study), study, args.alpha)
    if not records:
        print(f"No block with {MIN_ALGORITHMS} complete runs in {args.csv}")
        return 1
    out = args.out or args.csv.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "proxies.csv", records)
    print(f"proxies.csv ({len(records)} rows) in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

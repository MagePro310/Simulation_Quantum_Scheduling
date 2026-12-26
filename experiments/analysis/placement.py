#!/usr/bin/env python3
"""What choosing the physical qubits is worth to the algorithms that do it.

Pairs each of them with itself placing no qubits (`qubit_placement: false`: Qiskit's layout) on
the same workloads. Experiment `placement_regions` pairs ResourceAware with itself choosing its
regions by another rule; there "without" is the other rule. Two sources, both of collect.py:

- suite `placement`: one runs.csv holds both sides, at transpiler levels 1 and 3;
- suite `full`: `--without` names a runs.csv whose rows of these algorithms were computed with
  the placement off, or before the algorithms had one (the same decisions).

    python experiments/analysis/placement.py RESULTS/placement/runs.csv
    python experiments/analysis/placement.py WITH/runs.csv --without WITHOUT/runs.csv --experiment composite

Writes placement.csv: per block and metric the mean advantage of placing (positive = better; the
log ratio of a time, else the difference), its interval and signed-rank test over the cells
(scenario x circuit family; over the seeds where a block has one cell), Holm over the algorithms.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from analysis_stats import holm
from cells import bootstrap_interval, signed_rank_p
from summarize import METRICS, _float, load, write_csv

SHOWN = ("makespan", "average_turnaround_time", "average_fidelity", "cluster_qubit_utilization", "crosstalk_exposure")
TIMES = ("makespan", "average_turnaround_time")
SWITCH = "scheduling.algorithm_params"
Pair = tuple[dict, dict]  # one workload: the row with the placement, the row without


def _as_default(row: dict) -> bool:
    """Whether the algorithm ran with its own settings: placement on, regions by fidelity."""
    return not json.loads(row["factors"]).get(SWITCH, {}).get(row["algorithm"])


def _setting(row: dict) -> str:
    """The run's factors but the switch, e.g. "optimization_level=1"."""
    factors = {k: v for k, v in json.loads(row["factors"]).items() if k != SWITCH}
    return " ".join(f"{k.rsplit('.', 1)[-1]}={v}" for k, v in sorted(factors.items()))


def pairs_of(with_rows: list[dict], without_rows: list[dict]) -> dict[tuple, list[Pair]]:
    """(experiment, setting, algorithm) -> the workloads present on both sides."""
    def key(row: dict) -> tuple:
        return (row["experiment"], _setting(row), row["algorithm"], row["scenario"], row["benchmark"], row["seed"])

    without = {key(row): row for row in without_rows}
    pairs: dict[tuple, list[Pair]] = defaultdict(list)
    for row in with_rows:
        if other := without.get(key(row)):
            if row["workload_fingerprint"] != other["workload_fingerprint"]:
                raise ValueError(f"{row['run_id']}: the two sides ran different workloads")
            pairs[key(row)[:3]].append((row, other))
    return dict(pairs)


def _advantage(pair: Pair, metric: str) -> float | None:
    on, off = (_float(row.get(metric)) for row in pair)
    if on is None or off is None:
        return None
    if metric in TIMES:
        return float(np.log(off / on))
    return off - on if METRICS[metric] else on - off


def compare(pairs: list[Pair], metric: str, alpha: float) -> dict | None:
    by_cell: dict[tuple, list[float]] = defaultdict(list)
    for pair in pairs:
        if (value := _advantage(pair, metric)) is not None:
            by_cell[pair[0]["scenario"], pair[0]["benchmark"]].append(value)
    if not by_cell:
        return None
    unit = "cell" if len(by_cell) > 1 else "seed"
    values = np.array([np.mean(v) for v in by_cell.values()] if unit == "cell" else next(iter(by_cell.values())))
    low, high = bootstrap_interval(values, alpha)
    used = [p for p in pairs if _advantage(p, metric) is not None]
    return {
        "metric": metric, "workloads": len(used), "unit": unit, "units": len(values),
        "with": float(np.mean([float(on[metric]) for on, _ in used])),
        "without": float(np.mean([float(off[metric]) for _, off in used])),
        "advantage": float(values.mean()), "low": float(low), "high": float(high),
        "units_better": int((values > 1e-9).sum()), "units_worse": int((values < -1e-9).sum()),
        "p": signed_rank_p(values),
    }


def table(pairs: dict[tuple, list[Pair]], alpha: float) -> list[dict]:
    """Every block x metric, over all its cells and in each scenario on its own."""
    blocks: dict[tuple, list[Pair]] = {}
    for (experiment, setting, algorithm), members in pairs.items():
        scenarios = sorted({on["scenario"] for on, _ in members})
        for scenario in ("all", *(scenarios if len(scenarios) > 1 else ())):
            chosen = [p for p in members if scenario in ("all", p[0]["scenario"])]
            blocks[experiment, setting, scenario, algorithm] = chosen
    families: dict[tuple, list[dict]] = defaultdict(list)
    for (experiment, setting, scenario, algorithm), members in blocks.items():
        for metric in SHOWN:
            if record := compare(members, metric, alpha):
                head = {"experiment": experiment, "setting": setting, "scenario": scenario, "algorithm": algorithm}
                families[experiment, setting, scenario, metric].append({**head, **record})
    for records in families.values():
        for record, adjusted in zip(records, holm([r["p"] for r in records]), strict=True):
            record["p_holm"] = adjusted
            better = "with" if record["advantage"] > 0 else "without"
            record["better"] = better if adjusted < alpha else "none"
    return [record for records in families.values() for record in records]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--without", type=Path, help="runs.csv of the side without placement (default: the same file)")
    parser.add_argument("--experiment", action="append", help="only these experiments")
    parser.add_argument("--algorithm", action="append", help="default: NoTaDS, QOS, ResourceAware, QuCloudPlus")
    parser.add_argument("--out", type=Path, default=None, help="default: placement.csv next to the CSV")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    algorithms = args.algorithm or ["NoTaDS", "QOS", "ResourceAware", "QuCloudPlus"]
    sides = []
    for path in (args.csv, args.without or args.csv):
        rows = [r for r in load(path) if r["algorithm"] in algorithms]
        sides.append([r for r in rows if not args.experiment or r["experiment"] in args.experiment])
    with_rows, without_rows = sides
    if args.without is None:
        with_rows, without_rows = [r for r in with_rows if _as_default(r)], [r for r in without_rows if not _as_default(r)]
    records = table(pairs_of(with_rows, without_rows), args.alpha)
    if not records:
        print("No workload was run both with and without placement")
        return 1
    out = args.out or args.csv.with_name("placement.csv")
    write_csv(out, records)
    for r in records:
        if r["metric"] in ("makespan", "average_fidelity", "crosstalk_exposure"):
            print(f"{r['experiment']:10} {r['setting']:22} {r['scenario']:12} {r['algorithm']:14} {r['metric']:19} "
                  f"{r['without']:.4f} -> {r['with']:.4f}  {r['advantage']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}] "
                  f"{r['units_better']}/{r['units_worse']} of {r['units']} {r['unit']}s  p {r['p_holm']:.4f} {r['better']}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

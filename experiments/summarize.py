#!/usr/bin/env python3
"""Aggregate a runs.csv from run_experiments.py into the paper's tables.

Writes next to the CSV:
- summary.csv: per experiment x scenario x benchmark x factors x algorithm, the number
  of seeds and mean, standard deviation and 95% confidence half-width of each metric,
  plus the success rate (succeeded jobs / submitted jobs).
- ranks.csv: per algorithm group (matrix.yaml's algorithm_groups and analysis.extra_groups,
  plus "all"), block
  (experiment x scenario x benchmark x factors) and metric, the Friedman test across the
  group's algorithms over the seeds every one of them completed, and each algorithm's
  average rank (1 = best), as used for critical-difference diagrams.
- group_ranks.csv: per group and metric, each algorithm's rank averaged over the blocks
  (the combined table), with the number of blocks.

Groups come from the matrix.yaml run_experiments.py copied next to the CSV, or from
experiments/matrix.yaml if that copy has none (--matrix overrides both).

Time and fidelity averages only cover succeeded jobs (see the paper's metric
definitions), so read them together with success_rate.

    python experiments/summarize.py experiments/results/local/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

MATRIX = Path(__file__).resolve().parent / "matrix.yaml"

# metric -> True if lower is better
METRICS = {
    "makespan": True,
    "average_turnaround_time": True,
    "average_waiting_time": True,
    "average_fidelity": False,
    "cluster_qubit_utilization": False,
    "total_cutting_overhead": True,
    "crosstalk_exposure": True,
    "schedule_latency": True,
    "cutting_time": True,
    "setup_time": True,
    "success_rate": False,
}
BLOCK = ("experiment", "scenario", "benchmark", "factors")


def _float(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load(csv_path: Path) -> list[dict]:
    """Rows of successful runs, the last attempt of each run_id."""
    latest: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            latest[row["run_id"]] = row
    rows = []
    for row in latest.values():
        if row["process_status"] != "SUCCESS":
            continue
        submitted = sum(int(row[k] or 0) for k in ("succeeded_jobs", "failed_jobs", "blocked_jobs"))
        row["success_rate"] = str(int(row["succeeded_jobs"] or 0) / submitted) if submitted else ""
        rows.append(row)
    return rows


def _ci95(values: np.ndarray) -> float:
    if len(values) < 2:
        return float("nan")
    return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / math.sqrt(len(values)))


def summarize(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in BLOCK) + (row["algorithm"],)].append(row)
    out = []
    for key, members in sorted(groups.items()):
        record = dict(zip(BLOCK + ("algorithm",), key, strict=True))
        record["seeds"] = len(members)
        for metric in METRICS:
            values = np.array([v for v in (_float(m[metric]) for m in members) if v is not None])
            record[f"{metric}_mean"] = float(values.mean()) if len(values) else ""
            record[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else ""
            record[f"{metric}_ci95"] = _ci95(values) if len(values) > 1 else ""
        out.append(record)
    return out


def load_groups(path: Path | None, *, extra: bool = False) -> dict[str, list[str]]:
    """algorithm_groups of a matrix (a partition); with extra, analysis.extra_groups after them."""
    if path is None or not path.is_file():
        return {}
    matrix = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    groups = dict(matrix.get("algorithm_groups") or {})
    if extra:
        groups.update(expand_extra_groups(groups, (matrix.get("analysis") or {}).get("extra_groups")))
    return groups


def expand_extra_groups(groups: dict[str, list[str]], extra: dict | None) -> dict[str, list[str]]:
    """Each extra group's algorithms; a member naming a group of algorithm_groups stands for its algorithms."""
    out = {}
    for name, members in (extra or {}).items():
        algorithms: list[str] = []
        for member in members:
            algorithms += [a for a in groups.get(member, [member]) if a not in algorithms]
        out[name] = algorithms
    return out


def groups_for(csv_path: Path, override: Path | None, *, extra: bool = False) -> dict[str, list[str]]:
    """Groups of the matrix the runs used (the copy next to the CSV), else experiments/matrix.yaml."""
    if override:
        return load_groups(override, extra=extra)
    return load_groups(csv_path.parent / "matrix.yaml", extra=extra) or load_groups(MATRIX, extra=extra)


def rank(rows: list[dict], groups: dict[str, list[str]] | None = None) -> list[dict]:
    """Friedman tests and average ranks per block, for all algorithms and per group."""
    blocks: dict[tuple, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        blocks[tuple(row[k] for k in BLOCK)][row["seed"]][row["algorithm"]] = row
    selections = {"all": None, **(groups or {})}
    out = []
    for group, members in selections.items():
        for block, by_seed in sorted(blocks.items()):
            present = sorted({a for seed_rows in by_seed.values() for a in seed_rows})
            algorithms = [a for a in present if members is None or a in members]
            if not algorithms:
                continue
            complete = [s for s in by_seed.values() if set(algorithms) <= set(s)]
            for metric, lower_is_better in METRICS.items():
                out.append(_rank_block(group, block, metric, lower_is_better, algorithms, complete))
    return out


def _rank_block(group, block, metric, lower_is_better, algorithms, complete) -> dict:
    table = []
    for seed_rows in complete:
        values = [_float(seed_rows[a][metric]) for a in algorithms]
        if all(v is not None for v in values):
            table.append(values)
    record = {"group": group, **dict(zip(BLOCK, block, strict=True))}
    record.update({"metric": metric, "seeds": len(table)})
    if len(table) >= 2 and len(algorithms) >= 3:
        data = np.array(table)
        ranks = stats.rankdata(data if lower_is_better else -data, axis=1)
        for algorithm, average in zip(algorithms, ranks.mean(axis=0), strict=True):
            record[f"rank_{algorithm}"] = float(average)
        if np.ptp(data, axis=1).any():
            record["friedman_p"] = float(stats.friedmanchisquare(*data.T).pvalue)
        else:
            record["friedman_p"] = 1.0
    return record


def group_ranks(ranks: list[dict]) -> list[dict]:
    """Per group and metric: each algorithm's average rank over the blocks that ranked it."""
    pooled: dict[tuple, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    blocks: dict[tuple, int] = defaultdict(int)
    for record in ranks:
        key = (record["group"], record["metric"])
        ranked = {k[len("rank_"):]: v for k, v in record.items() if k.startswith("rank_")}
        if ranked:
            blocks[key] += 1
        for algorithm, value in ranked.items():
            pooled[key][algorithm].append(value)
    out = []
    for (group, metric), by_algorithm in sorted(pooled.items()):
        record = {"group": group, "metric": metric, "blocks": blocks[(group, metric)]}
        for algorithm, values in sorted(by_algorithm.items()):
            record[f"rank_{algorithm}"] = float(np.mean(values))
        out.append(record)
    return out


def _write(path: Path, records: list[dict]) -> None:
    fields: list[str] = []
    for record in records:
        fields += [k for k in record if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--matrix", type=Path, default=None,
                        help="matrix.yaml with algorithm_groups and analysis.extra_groups "
                             "(default: the copy next to the CSV, else experiments/)")
    args = parser.parse_args()

    rows = load(args.csv)
    if not rows:
        print("No successful runs in", args.csv)
        return 1
    # the matrix the runs used (run_experiments.py copies it), else the current one
    groups = groups_for(args.csv, args.matrix, extra=True)
    summary = summarize(rows)
    ranks = rank(rows, groups)
    combined = group_ranks(ranks)
    _write(args.csv.parent / "summary.csv", summary)
    _write(args.csv.parent / "ranks.csv", ranks)
    _write(args.csv.parent / "group_ranks.csv", combined)

    print(f"{len(rows)} successful runs -> summary.csv, ranks.csv, group_ranks.csv in {args.csv.parent}")
    print(f"groups: {', '.join(['all', *groups])}")
    print(f"\n{'block':70s} {'algorithm':13s} {'seeds':>5s} {'makespan':>16s} {'fidelity':>16s} {'success':>8s}")
    for r in summary:
        factors = json.loads(r["factors"] or "{}")
        block = "/".join(str(r[k]) for k in BLOCK[:3]) + "".join(
            f" {name.split('.')[-1]}={value}" for name, value in factors.items()
        )
        mk = f"{r['makespan_mean']:.3f}±{r['makespan_ci95']:.3f}" if r["makespan_ci95"] != "" else f"{r['makespan_mean']:.3f}"
        fid = f"{r['average_fidelity_mean']:.4f}±{r['average_fidelity_ci95']:.4f}" if r["average_fidelity_ci95"] != "" else f"{r['average_fidelity_mean']:.4f}"
        print(f"{block[:70]:70s} {r['algorithm']:13s} {r['seeds']:5d} {mk:>16s} {fid:>16s} {r['success_rate_mean']:8.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

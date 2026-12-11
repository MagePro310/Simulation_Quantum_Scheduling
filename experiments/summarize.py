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

Runs that rank last. No ranking may favour an algorithm for not finishing:
- Timed out: the run outlasted the matrix's timeout, so it has no metric at all.
  load() keeps it (other failed runs are left out: a crash is a bug to fix and rerun,
  not a property of the algorithm) and the rankings place it last on every metric.
- Incomplete: the run finished but its schedule lost a job (failed or blocked; rejected
  jobs don't count, since PreSchedule rejects the same circuits for every algorithm).
  The engine averages times and fidelity over the jobs that succeeded, and a job that
  fails early also shortens the makespan, so such a run would look better on these
  OUTCOME_METRICS than one that ran every job. load() blanks them and the rankings
  place it last on them; its cost metrics keep their values.
Means and the other statistics on values leave these out; the rankings (Friedman,
Nemenyi, critical differences) see them through rank_value. summary.csv counts both
kinds per cell, next to success_rate.

    python experiments/summarize.py experiments/results/local/runs.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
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
# Metrics measured on the jobs that ran, which a run that lost jobs would improve on:
# averages over succeeded jobs, the makespan, utilization and crosstalk of the batches
# that ran. The cost metrics (latency, cutting time, setup, cutting overhead) don't depend on it.
OUTCOME_METRICS = (
    "makespan",
    "average_turnaround_time",
    "average_waiting_time",
    "average_fidelity",
    "cluster_qubit_utilization",
    "crosstalk_exposure",
)
BLOCK = ("experiment", "scenario", "benchmark", "factors")
RUN_ID_SEED = re.compile(r"__s(\d+)__")  # run_experiments.py's run ids: ...__s<seed>__<algorithm>


def _float(value: str) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _count(row: dict, column: str) -> int:
    return int(row.get(column) or 0)


def lost_jobs(row: dict) -> int:
    """Jobs the run's schedule lost: failed or blocked, apart from PreSchedule's rejections.

    Rejections are the same for every algorithm (oversized circuits no cut within budget
    makes fit), so they don't make a run incomplete. A CSV without the rejected_jobs
    column counts them as lost.
    """
    return _count(row, "failed_jobs") - _count(row, "rejected_jobs") + _count(row, "blocked_jobs")


def timed_out(row: dict) -> bool:
    """The run outlasted its timeout (run_experiments.py records it as FAILED, reason "timeout (...)")."""
    return row["process_status"] != "SUCCESS" and (row.get("error_message") or "").startswith("timeout (")


def load(csv_path: Path) -> list[dict]:
    """Rows of successful and timed-out runs, the last attempt of each run_id.

    Adds `timed_out`, success_rate, and `incomplete` (True if the run lost jobs, see
    lost_jobs). A timed-out run's metrics and an incomplete run's OUTCOME_METRICS are
    blanked (see the module docstring).
    """
    latest: dict[str, dict] = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            latest[row["run_id"]] = row
    rows = []
    for row in latest.values():
        row["timed_out"] = timed_out(row)
        row["incomplete"] = False
        if row["timed_out"]:
            rows.append(_timed_out_row(row))
            continue
        if row["process_status"] != "SUCCESS":
            continue
        submitted = sum(_count(row, k) for k in ("succeeded_jobs", "failed_jobs", "blocked_jobs"))
        row["success_rate"] = str(_count(row, "succeeded_jobs") / submitted) if submitted else ""
        row["incomplete"] = lost_jobs(row) > 0
        if row["incomplete"]:
            for metric in OUTCOME_METRICS:
                row[metric] = ""
        rows.append(row)
    return rows


def _timed_out_row(row: dict) -> dict:
    """A timed-out run's row: no metric, and its seed taken from the run id.

    A run without a result had seed 0 in runs.csv until run_experiments.py added the
    seed to its coordinates, so it would have been ranked in the wrong block.
    """
    for metric in METRICS:
        row[metric] = ""
    match = RUN_ID_SEED.search(row["run_id"])
    if match:
        row["seed"] = match.group(1)
    return row


def ranks_last(row: dict, metric: str) -> bool:
    """A ranking places this run last on `metric`: it timed out, or lost jobs and `metric` is an outcome."""
    return bool(row.get("timed_out") or (row.get("incomplete") and metric in OUTCOME_METRICS))


def rank_value(row: dict, metric: str) -> float | None:
    """The value a ranking compares: worse than any real value for a run that ranks_last."""
    if ranks_last(row, metric):
        return math.inf if METRICS[metric] else -math.inf
    return _float(row.get(metric))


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
        record["timed_out_runs"] = sum(1 for m in members if m.get("timed_out"))
        record["incomplete_runs"] = sum(1 for m in members if m.get("incomplete"))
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
        values = [rank_value(seed_rows[a], metric) for a in algorithms]
        if all(v is not None for v in values):
            table.append(values)
    record = {"group": group, **dict(zip(BLOCK, block, strict=True))}
    record.update({"metric": metric, "seeds": len(table)})
    if len(table) >= 2 and len(algorithms) >= 3:
        data = np.array(table)
        # Friedman's test depends only on these within-seed ranks, so it runs on them:
        # an incomplete run's infinite value is just the last rank
        ranks = stats.rankdata(data if lower_is_better else -data, axis=1)
        for algorithm, average in zip(algorithms, ranks.mean(axis=0), strict=True):
            record[f"rank_{algorithm}"] = float(average)
        if np.ptp(ranks, axis=1).any():
            record["friedman_p"] = float(stats.friedmanchisquare(*ranks.T).pvalue)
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


def write_csv(path: Path, records: list[dict]) -> None:
    """Write the records as CSV, columns in first-seen order (an empty list gives an empty file)."""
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
    write_csv(args.csv.parent / "summary.csv", summary)
    write_csv(args.csv.parent / "ranks.csv", ranks)
    write_csv(args.csv.parent / "group_ranks.csv", combined)

    timeouts = sum(1 for r in rows if r["timed_out"])
    print(
        f"{len(rows) - timeouts} successful and {timeouts} timed-out runs -> "
        f"summary.csv, ranks.csv, group_ranks.csv in {args.csv.parent}"
    )
    print(f"groups: {', '.join(['all', *groups])}")
    print(
        f"\n{'block':70s} {'algorithm':13s} {'seeds':>5s} {'makespan':>16s} {'fidelity':>16s} "
        f"{'success':>8s} {'timeouts':>8s} {'incomplete':>10s}"
    )
    for r in summary:
        factors = json.loads(r["factors"] or "{}")
        block = "/".join(str(r[k]) for k in BLOCK[:3]) + "".join(
            f" {name.split('.')[-1]}={value}" for name, value in factors.items()
        )
        mk, fid, success = _mean_ci(r, "makespan", 3), _mean_ci(r, "average_fidelity", 4), _mean_ci(r, "success_rate", 3)
        print(
            f"{block[:70]:70s} {r['algorithm']:13s} {r['seeds']:5d} {mk:>16s} {fid:>16s} "
            f"{success.split('±')[0]:>8s} {r['timed_out_runs']:8d} {r['incomplete_runs']:10d}"
        )
    return 0


def _mean_ci(record: dict, metric: str, digits: int) -> str:
    """mean±ci95 of a summary record, "-" if no run of the cell has the metric (all incomplete)."""
    mean, ci = record[f"{metric}_mean"], record[f"{metric}_ci95"]
    if mean == "":
        return "-"
    return f"{mean:.{digits}f}±{ci:.{digits}f}" if ci != "" else f"{mean:.{digits}f}"


if __name__ == "__main__":
    sys.exit(main())

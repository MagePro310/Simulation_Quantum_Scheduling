"""The rankings and the planned pairs with the cell, not the workload, as the unit of evidence.

The composite experiment draws 30 workloads (seeds) in each of 12 cells (scenario x circuit
family). Workloads of one cell share machines, load and circuits, so an algorithm's advantage is
much the same in all of them: 360 workloads are not 360 independent observations, and a test that
treats them so (cd.csv, nemenyi.csv, wilcoxon.csv) answers only "would other seeds of these 12
cells agree?". Whether a result holds beyond these cells depends on how it varies between them.
Here each cell gives one number per algorithm or pair, the mean over its workloads, and:

- a mean rank gets a 95% cluster-bootstrap interval (whole cells drawn with replacement);
- "separated from the leader" and "A better than B" are an exact Wilcoxon signed-rank test on the
  cells' numbers, with Holm's correction over the algorithms or over the planned pairs.

The cells are themselves crossed (three scenarios, four families) and two scenarios share their
machines, so each result also comes with whether it survives leaving out any one family or scenario.
Post-hoc: this replaced the tests on workloads after suite `full` had been read.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
from analysis_stats import TEST_METRICS, build_metric_table, holm, hypervolume_scores
from scipy import stats
from summarize import METRICS, rank_value

CELL = ("scenario", "benchmark")
RESAMPLES = 10_000
EXACT_UP_TO = 16  # observations: 2^16 sign patterns; above, the normal approximation
OVERALL = "overall"  # hypervolume_scores of makespan and fidelity
Cells = dict[tuple[str, str], list[dict]]


def rows_by_cell(rows: list[dict]) -> Cells:
    cells: Cells = {}
    for row in rows:
        cells.setdefault(tuple(row[k] for k in CELL), []).append(row)
    return dict(sorted(cells.items()))


def signed_rank_p(values: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank p-value, exact with ties (all sign patterns), zeros left out."""
    values = np.asarray(values, dtype=float)
    values = values[np.abs(values) > 1e-12]
    n = len(values)
    if n == 0:
        return 1.0
    if n > EXACT_UP_TO:
        return float(stats.wilcoxon(values, method="approx").pvalue)
    ranks = stats.rankdata(np.round(np.abs(values), 12))
    signs = np.array(list(itertools.product((-1, 1), repeat=n)))
    observed = abs(float(ranks @ np.sign(values)))
    return float((np.abs(signs @ ranks) >= observed - 1e-9).mean())


def bootstrap_interval(values: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval of the mean over cells (axis 0), whole cells drawn with replacement."""
    draws = np.random.default_rng(0).integers(0, len(values), (RESAMPLES, len(values)))
    low, high = np.quantile(values[draws].mean(axis=1), [alpha / 2, 1 - alpha / 2], axis=0)
    return low, high


def _overall_scores(rows: list[dict], algorithms: list[str]) -> np.ndarray:
    metrics = ("makespan", "average_fidelity")
    usable = [r for r in rows if all(rank_value(r, m) is not None for m in metrics)]
    return hypervolume_scores(*(build_metric_table(usable, algorithms, m, for_ranking=True) for m in metrics))


def cell_ranks(cells: Cells, algorithms: list[str], metric: str) -> np.ndarray:
    """Cells x algorithms: mean over the cell's workloads of the rank within each (1 = best)."""
    means = []
    for rows in cells.values():
        if metric == OVERALL:
            table = -_overall_scores(rows, algorithms)
        else:
            table = build_metric_table(rows, algorithms, metric, for_ranking=True)
            table = table if METRICS[metric] else -table
        if len(table):
            means.append(stats.rankdata(table, axis=1).mean(axis=0))
    return np.array(means).reshape(len(means), len(algorithms))


def _leaves_one_out(cells: Cells, holds: Callable[[np.ndarray], bool]) -> bool:
    """`holds` of a mask of cells, for each family and each scenario left out in turn."""
    keys = list(cells)
    return all(
        holds(np.array([key[part] != left_out for key in keys]))
        for part in range(len(CELL))
        for left_out in {key[part] for key in keys}
        if any(key[part] != left_out for key in keys)
    )


def rank_table(rows: list[dict], groups: dict[str, list[str]], alpha: float) -> list[dict]:
    """Per group and metric, best first: mean rank over the cells, its interval, and whether the
    cells separate the algorithm from the leader (Holm over the group's other algorithms)."""
    cells, out = rows_by_cell(rows), []
    for group, algorithms in groups.items():
        for metric in (*TEST_METRICS, OVERALL):
            ranks = cell_ranks(cells, algorithms, metric)
            if len(ranks) < 2 or len(algorithms) < 2:
                continue
            low, high = bootstrap_interval(ranks, alpha)
            order = np.argsort(ranks.mean(axis=0), kind="stable")
            leader, others = order[0], order[1:]
            raw = [signed_rank_p(ranks[:, i] - ranks[:, leader]) for i in others]
            adjusted = [1.0, *holm(raw)]
            leads = len(ranks) == len(cells) and _leaves_one_out(
                cells, lambda keep, r=ranks, a=leader: int(r[keep].mean(axis=0).argmin()) == a
            )
            out += [
                {
                    "group": group, "metric": metric, "algorithm": algorithms[i], "cells": len(ranks),
                    "rank": float(ranks[:, i].mean()), "low": float(low[i]), "high": float(high[i]),
                    "best_cell_rank": float(ranks[:, i].min()), "worst_cell_rank": float(ranks[:, i].max()),
                    "p_vs_leader_holm": p, "top_group": p >= alpha,
                    "leads_without_any_family_or_scenario": bool(leads) if i == leader else "",
                }
                for i, p in zip(order, adjusted, strict=True)
            ]
    return out


def _advantages(rows: list[dict], a: str, b: str, metric: str) -> np.ndarray:
    """A's advantage over B in each workload both completed, positive = A better: the log ratio of a
    time (-log(A/B)), the difference of any other metric."""
    table = build_metric_table(rows, [a, b], metric, for_ranking=False)
    if metric in ("makespan", "average_turnaround_time") and len(table):
        return np.log(table[:, 1] / table[:, 0])
    return table[:, 1] - table[:, 0] if METRICS[metric] else table[:, 0] - table[:, 1]


def design_effect(samples: list[np.ndarray]) -> float:
    """How many workloads weigh as one independent observation: variance of the mean over cells, over
    what it would be if the workloads were independent. 1 = the cells do not matter."""
    sizes = [len(s) for s in samples]
    pooled = np.concatenate(samples)
    independent = pooled.var(ddof=1) / sum(sizes)
    clustered = np.var([s.mean() for s in samples], ddof=1) / len(samples)
    return float(clustered / independent) if independent > 0 else float("nan")


def pair_table(rows: list[dict], pairs: list[list[str]], alpha: float) -> list[dict]:
    """Planned pairs on the cells' mean advantages, Holm over the pairs of each metric."""
    present = {r["algorithm"] for r in rows}
    pairs = [p for p in pairs if set(p) <= present]
    cells, out = rows_by_cell(rows), []
    for metric in TEST_METRICS:
        records = []
        for a, b in pairs:
            samples = {cell: _advantages(members, a, b, metric) for cell, members in cells.items()}
            samples = {cell: s for cell, s in samples.items() if len(s)}
            if len(samples) < 2:
                continue
            means = np.array([s.mean() for s in samples.values()])
            low, high = bootstrap_interval(means, alpha)
            sign = np.sign(means.mean())
            records.append({
                "metric": metric, "A": a, "B": b, "cells": len(means),
                "advantage": float(means.mean()), "low": float(low), "high": float(high),
                "cells_A_better": int((means > 1e-12).sum()), "cells_B_better": int((means < -1e-12).sum()),
                "p": signed_rank_p(means), "design_effect": design_effect(list(samples.values())),
                "same_sign_without_any_family_or_scenario": _leaves_one_out(
                    dict.fromkeys(samples, []), lambda keep, m=means, s=sign: np.sign(m[keep].mean()) == s
                ),
            })
        for record, adjusted in zip(records, holm([r["p"] for r in records]), strict=True):
            record["p_holm"] = adjusted
            better = "A" if record["advantage"] > 0 else "B"
            record["better"] = better if adjusted < alpha else "none"
        out += records
    return out

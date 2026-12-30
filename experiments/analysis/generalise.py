"""From single mechanisms to composite workloads: do the cases predict the composite scenarios,
how much does the ranking move between them, and which features of a workload go with an
algorithm's gain?"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from mechanisms import BLIND, OUTCOMES, QUANTITIES, Index, value_of
from scipy import stats

from qsched.matrix import machine_capacity

FEATURES = ("qubit_load", "pair_fit_share", "must_cut_share")


def cross_predictions(records: list[dict], cells: list[dict], composites: dict[str, list[str]]) -> list[dict]:
    """The ranking of each composite cell against the one its single-mechanism cases predict.

    An algorithm's predicted rank is its mean rank over the scenario's component cases
    (analysis.yaml, `composites`). `tau_first_only` is the same with the first component alone:
    the components explain something only where `kendall_tau` is higher.
    """
    ranks = {(r["case"], r["metric"], r["algorithm"]): r["rank"] for r in records}
    out = []
    for cell in cells:
        components = composites[cell["scenario"]]
        for metric in OUTCOMES:
            algorithms = sorted(
                a for case, m, a in ranks
                if case == cell["name"] and m == metric and all((c, metric, a) in ranks for c in components)
            )
            if len(algorithms) < 3:
                continue
            actual = [ranks[cell["name"], metric, a] for a in algorithms]
            each = np.array([[ranks[c, metric, a] for a in algorithms] for c in components])
            tau, first = stats.kendalltau(each.mean(axis=0), actual), stats.kendalltau(each[0], actual)
            out.append({
                "scenario": cell["scenario"], "benchmark": cell["benchmark"], "metric": metric,
                "components": " ".join(components), "algorithms": len(algorithms),
                "kendall_tau": float(tau.statistic), "p": float(tau.pvalue), "tau_first_only": float(first.statistic),
            })
    return out


def rank_variation(records: list[dict], cells: list[dict]) -> list[dict]:
    """How much the ranking of the composite cells depends on the scenario and on the circuit family.

    `share`: the sum of squares of the algorithms' cell ranks, split between the algorithm (its mean
    rank), its interaction with the scenario, with the family, and the rest (needs the full grid of
    scenarios x families; the ranks of a cell have the same mean, so no cell is better than another).
    `kendall_tau`: between the rankings of two scenarios, each averaged over the families, and of
    two families, each averaged over the scenarios. Descriptive: the cells were chosen, not sampled.
    """
    ranks = {(r["case"], r["metric"], r["algorithm"]): r["rank"] for r in records}
    scenarios = list(dict.fromkeys(c["scenario"] for c in cells))
    families = list(dict.fromkeys(c["benchmark"] for c in cells))
    names = {(c["scenario"], c["benchmark"]): c["name"] for c in cells}
    out: list[dict] = []
    if len(scenarios) < 2 or len(families) < 2 or len(names) < len(scenarios) * len(families):
        return out
    for metric in OUTCOMES:
        algorithms = sorted(a for a in {a for _, _, a in ranks} if all((n, metric, a) in ranks for n in names.values()))
        grid = np.array([[[ranks[names[s, f], metric, a] for a in algorithms] for f in families] for s in scenarios])
        effect = grid - grid.mean(axis=2, keepdims=True)
        total = float((effect ** 2).sum())
        if len(algorithms) < 3 or not total:
            continue
        own = effect.mean(axis=(0, 1))
        by_scenario, by_family = effect.mean(axis=1), effect.mean(axis=0)
        shares = {
            "algorithm": effect[..., 0].size * float((own ** 2).sum()) / total,
            "algorithm x scenario": len(families) * float(((by_scenario - own) ** 2).sum()) / total,
            "algorithm x family": len(scenarios) * float(((by_family - own) ** 2).sum()) / total,
        }
        shares["rest"] = 1 - sum(shares.values())
        out += [{"metric": metric, "measure": "share", "between": k, "value": v} for k, v in shares.items()]
        for labels, means in ((scenarios, by_scenario), (families, by_family)):
            for i, j in combinations(range(len(labels)), 2):
                tau = float(stats.kendalltau(np.round(means[i], 9), np.round(means[j], 9)).statistic)
                out.append({"metric": metric, "measure": "kendall_tau", "between": f"{labels[i]} - {labels[j]}", "value": tau})
    return out


def workload_features(row: dict, study: dict) -> dict[str, float]:
    """Expected features of the workloads of a run's cell; widths are uniform on [min, max]."""
    low, high, jobs = int(row["min_qubits"]), int(row["max_qubits"]), int(row["num_jobs"])
    capacities = [machine_capacity(name) for name in study["machine_sets"][row["machine_set"]]]
    largest, widths = max(capacities), range(low, high + 1)
    return {
        "qubit_load": jobs * sum(widths) / len(widths) / sum(capacities),
        "pair_fit_share": sum(a + b <= largest for a in widths for b in widths) / len(widths) ** 2,
        "must_cut_share": sum(w > largest for w in widths) / len(widths),
    }


def moderators(index: Index, cells: list[dict], order: list[str], study: dict) -> list[dict]:
    """Per algorithm, its mean gain per cell regressed on the standardised features of the cell.

    One point per cell of default settings, all weighted alike, the gain taken relative to
    RoundRobin (log ratio of the makespans, difference of the fidelities). Exploratory: the
    cells were chosen, not sampled. A coefficient is the change of the gain for one standard
    deviation of the feature; negative is better for makespan.
    """
    found = [(index[cell["scenario"], cell["benchmark"], "{}"]) for cell in cells]
    out = []
    for metric in OUTCOMES:
        for algorithm in (a for a in order if a != BLIND):
            points, gains = [], []
            for cell in found:
                pairs = [
                    (value_of(row, metric, study), value_of(cell[BLIND].get(seed), metric, study), row)
                    for seed, row in cell.get(algorithm, {}).items()
                ]
                known = [(a - b, row) for a, b, row in pairs if a is not None and b is not None]
                if known:
                    points.append(list(workload_features(known[0][1], study).values()))
                    gains.append(float(np.mean([gain for gain, _ in known])))
            if len(gains) <= len(FEATURES) + 2 or np.ptp(gains) < QUANTITIES[metric].flat:
                continue
            x, y = np.array(points), np.array(gains)
            varies = x.std(axis=0) > 1e-9  # a feature alike in all of this algorithm's cells explains nothing
            x = (x[:, varies] - x[:, varies].mean(axis=0)) / x[:, varies].std(axis=0)
            design = np.column_stack([np.ones(len(y)), x])
            coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
            residual = y - design @ coefficients
            slopes = dict(zip(np.array(FEATURES)[varies], coefficients[1:], strict=True))
            out.append({
                "metric": metric, "algorithm": algorithm, "cells": len(y), "mean_gain": float(y.mean()),
                **{f"b_{name}": float(slopes[name]) if name in slopes else "" for name in FEATURES},
                "r2": float(1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))),
            })
    return out

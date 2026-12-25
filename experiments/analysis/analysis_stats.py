"""Statistical tests and data aggregations for experiment analysis."""

from __future__ import annotations

import itertools
import json
import math
from collections import defaultdict

import numpy as np
from scipy import stats
from summarize import METRICS, _float, rank_value, ranks_last

INSTANCE = ("experiment", "scenario", "benchmark", "factors", "seed")
# Every summarize.METRICS metric but the setup costs and the success rate
TEST_METRICS = [m for m in METRICS if m not in ("cutting_time", "setup_time", "success_rate")]
CORRELATES = ["cluster_qubit_utilization", "crosstalk_exposure", "total_cutting_overhead", "makespan"]
SCALING_METRICS = ["schedule_latency", "makespan", "cluster_qubit_utilization"]


def main_experiments(rows: list[dict], study: dict, chosen: list[str] | None) -> list[str]:
    """The experiments to rank and test: those chosen, else the first one without `grid` or `vary`."""
    present = {r["experiment"] for r in rows}
    if chosen:
        return [e for e in chosen if e in present]
    plain = [e["name"] for e in study["experiments"] if "grid" not in e and not e.get("vary")]
    return [name for name in plain if name in present][:1]


def grid_experiments(rows: list[dict], study: dict) -> list[str]:
    present = {r["experiment"] for r in rows}
    return [e["name"] for e in study["experiments"] if "grid" in e and e["name"] in present]


def vary_experiments(rows: list[dict], study: dict) -> list[str]:
    present = {r["experiment"] for r in rows}
    return [e["name"] for e in study["experiments"] if e.get("vary") and e["name"] in present]


def algorithm_order(rows: list[dict], groups: dict[str, list[str]]) -> list[str]:
    present = {r["algorithm"] for r in rows}
    ordered = [a for members in groups.values() for a in members if a in present]
    return ordered + sorted(present - set(ordered))


def group_of(groups: dict[str, list[str]]) -> dict[str, str]:
    return {a: g for g, members in groups.items() for a in members}


def build_metric_table(
    rows: list[dict], algorithms: list[str], metric: str, key=INSTANCE, *, for_ranking: bool
) -> np.ndarray:
    """Blocks x algorithms values, keeping only blocks where every algorithm has a value.

    for_ranking: a run that timed out, or lost jobs on an outcome metric, gets the worst
    possible value (summarize.rank_value), so a rank-based test places it last; only
    rank-based callers may ask for it. Otherwise its block is left out, as a test
    on the values themselves (Wilcoxon) needs.
    """
    by_block: dict[tuple, dict[str, float | None]] = defaultdict(dict)
    for row in rows:
        if row["algorithm"] in algorithms:
            value = rank_value(row, metric) if for_ranking else _float(row.get(metric))
            by_block[tuple(row[k] for k in key)][row["algorithm"]] = value
    data = [
        [block[a] for a in algorithms]
        for _, block in sorted(by_block.items())
        if all(block.get(a) is not None for a in algorithms)
    ]
    return np.array(data, dtype=float).reshape(len(data), len(algorithms))


def friedman_nemenyi(data: np.ndarray, lower_is_better: bool, alpha: float) -> dict | None:
    n, k = data.shape
    if n < 2 or k < 3:
        return None
    # Friedman's test depends only on the within-block ranks, so it runs on them
    # (data may hold an incomplete run's infinite value, see build_metric_table)
    block_ranks = stats.rankdata(data if lower_is_better else -data, axis=1)
    varies = np.ptp(block_ranks, axis=1).any()
    p = float(stats.friedmanchisquare(*block_ranks.T).pvalue) if varies else 1.0
    se = math.sqrt(k * (k + 1) / (6 * n))
    q_alpha = float(stats.studentized_range.ppf(1 - alpha, k, np.inf)) / math.sqrt(2)
    return {"blocks": n, "k": k, "ranks": block_ranks.mean(axis=0), "friedman_p": p, "se": se, "cd": q_alpha * se}


def nemenyi_p(diff: float, se: float, k: int) -> float:
    return float(stats.studentized_range.sf(diff / se * math.sqrt(2), k, np.inf))


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adjusted = np.empty(m)
    running = 0.0
    for position, index in enumerate(order):
        running = max(running, min(1.0, (m - position) * pvalues[index]))
        adjusted[index] = running
    return adjusted.tolist()


def wilcoxon_pair(a: np.ndarray, b: np.ndarray, lower_is_better: bool) -> dict:
    diff = a - b
    better = -diff if lower_is_better else diff
    nonzero = int(np.count_nonzero(better))
    record = {
        "n": len(diff),
        "median_diff_A_minus_B": float(np.median(diff)) if len(diff) else float("nan"),
        "A_wins": int((better > 0).sum()),
        "ties": int((better == 0).sum()),
        "B_wins": int((better < 0).sum()),
    }
    if nonzero == 0:
        return {**record, "W": float("nan"), "p": 1.0, "r": 0.0}
    result = stats.wilcoxon(a, b, zero_method="wilcox", method="approx")
    z = float(result.zstatistic)
    return {**record, "W": float(result.statistic), "p": float(result.pvalue), "r": abs(z) / math.sqrt(nonzero)}


def run_wilcoxon(rows: list[dict], pairs: list[list[str]], alpha: float) -> list[dict]:
    """Planned pairs, on the instances both runs completed.

    A_incomplete / B_incomplete count the instances left out because that side timed out
    or lost jobs (the latter on outcome metrics only); read them with the result, since
    dropping an instance can favour the side that failed it.
    """
    present = {r["algorithm"] for r in rows}
    pairs = [p for p in pairs if p[0] in present and p[1] in present]
    levels = [("all", rows)] + [
        (f"benchmark={b}", [r for r in rows if r["benchmark"] == b])
        for b in sorted({r["benchmark"] for r in rows})
    ]
    out = []
    for level, subset in levels:
        for metric in TEST_METRICS:
            lower = METRICS[metric]
            records = []
            for a, b in pairs:
                data = build_metric_table(subset, [a, b], metric, for_ranking=False)
                if len(data) < 2:
                    continue
                records.append({
                    "level": level,
                    "metric": metric,
                    "A": a,
                    "B": b,
                    **wilcoxon_pair(data[:, 0], data[:, 1], lower),
                    "A_incomplete": _incomplete_runs(subset, a, metric),
                    "B_incomplete": _incomplete_runs(subset, b, metric),
                })
            for record, adjusted in zip(records, holm([r["p"] for r in records]), strict=False):
                record["p_holm"] = adjusted
                if adjusted >= alpha:
                    record["better"] = "none"
                else:
                    record["better"] = "A" if record["A_wins"] > record["B_wins"] else "B"
            out += records
    return out


def _incomplete_runs(rows: list[dict], algorithm: str, metric: str) -> int:
    return sum(1 for r in rows if r["algorithm"] == algorithm and ranks_last(r, metric))


def _spearman(x: list[float], y: list[float]) -> tuple[float, float, int]:
    pairs = [(a, b) for a, b in zip(x, y, strict=False) if a is not None and b is not None]
    if len(pairs) < 3:
        return float("nan"), float("nan"), len(pairs)
    xs, ys = map(np.array, zip(*pairs, strict=False))
    if np.ptp(xs) == 0 or np.ptp(ys) == 0:
        return float("nan"), float("nan"), len(pairs)
    result = stats.spearmanr(xs, ys)
    return float(result.statistic), float(result.pvalue), len(pairs)


def run_spearman(rows: list[dict], alpha: float) -> list[dict]:
    out = []
    panels = sorted({(r["scenario"], r["benchmark"]) for r in rows})
    for other in CORRELATES:
        for scenario, benchmark in [("all", "all")] + panels:
            subset = [r for r in rows if scenario == "all" or (r["scenario"], r["benchmark"]) == (scenario, benchmark)]
            rho, p, n = _spearman([_float(r[other]) for r in subset], [_float(r["average_fidelity"]) for r in subset])
            out.append({
                "x": other,
                "y": "average_fidelity",
                "level": "pooled",
                "scenario": scenario,
                "benchmark": benchmark,
                "n": n,
                "rho": rho,
                "p": p,
            })
            by_instance: dict[tuple, list[dict]] = defaultdict(list)
            for r in subset:
                by_instance[tuple(r[k] for k in INSTANCE)].append(r)
            rhos, significant = [], 0
            for members in by_instance.values():
                value, pv, _ = _spearman(
                    [_float(r[other]) for r in members],
                    [_float(r["average_fidelity"]) for r in members],
                )
                if not math.isnan(value):
                    rhos.append(value)
                    significant += pv < alpha
            out.append({
                "x": other,
                "y": "average_fidelity",
                "level": "within_instance",
                "scenario": scenario,
                "benchmark": benchmark,
                "n": len(rhos),
                "rho": float(np.mean(rhos)) if rhos else float("nan"),
                "rho_median": float(np.median(rhos)) if rhos else float("nan"),
                "share_significant": significant / len(rhos) if rhos else float("nan"),
            })
    return out


def pareto_front(points: dict[str, tuple[float, float]]) -> list[str]:
    """Algorithms not dominated in (lower x, higher y)."""
    front = []
    for name, (x, y) in points.items():
        dominated = any(
            (ox <= x and oy >= y) and (ox < x or oy > y)
            for other, (ox, oy) in points.items()
            if other != name
        )
        if not dominated:
            front.append(name)
    return sorted(front, key=lambda n: points[n][0])


def _spread_to_unit(values: np.ndarray) -> np.ndarray:
    """Scale one block to [0, 1], 1 the best (highest); all 1 if the values do not differ."""
    spread = np.ptp(values)
    return (values - values.min()) / spread if spread > 0 else np.ones_like(values)


def hypervolume_scores(makespan: np.ndarray, fidelity: np.ndarray) -> np.ndarray:
    """Overall score in [0, 1] of each algorithm (column) in each block (row).

    In a block, log makespan and fidelity are scaled so that the best run is 1 and the worst 0.
    An algorithm then covers the rectangle between the worst corner (0, 0) and its own point;
    its score is that area over the area the whole Pareto front covers (the hypervolume of
    Zitzler & Thiele, 1999). A dominated algorithm never scores above one that dominates it.
    A run without a real value (infinite, see build_metric_table) scores 0 and sets no scale.
    """
    scores = np.zeros(makespan.shape)
    for block, (spans, fids) in enumerate(zip(makespan, fidelity, strict=True)):
        ran = np.isfinite(spans) & np.isfinite(fids)
        if not ran.any():
            continue
        speed, quality = _spread_to_unit(-np.log(spans[ran])), _spread_to_unit(fids[ran])
        covered = reached = 0.0
        for i in np.lexsort((-quality, -speed)):  # fastest first: each point adds what lies above the last ones
            if quality[i] > reached:
                covered += speed[i] * (quality[i] - reached)
                reached = quality[i]
        if covered > 0:
            scores[block, ran] = speed * quality / covered
    return scores


def metric_means(rows: list[dict], metric: str) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = _float(r[metric])
        if v is not None:
            values[r["algorithm"]].append(v)
    return {a: float(np.mean(v)) for a, v in values.items()}


def normalised_points(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """Per instance: makespan / best makespan and fidelity / best fidelity."""
    by_instance: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        by_instance[tuple(r[k] for k in INSTANCE)].append(r)
    ratios: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for members in by_instance.values():
        mk = {r["algorithm"]: _float(r["makespan"]) for r in members}
        fid = {r["algorithm"]: _float(r["average_fidelity"]) for r in members}
        best_mk = min((v for v in mk.values() if v), default=None)
        best_fid = max((v for v in fid.values() if v), default=None)
        if not best_mk or not best_fid:
            continue
        for a in mk:
            if mk[a] and fid[a] is not None:
                ratios[a].append((mk[a] / best_mk, fid[a] / best_fid))
    return {
        a: (float(np.exp(np.mean(np.log([x for x, _ in v])))), float(np.mean([y for _, y in v])))
        for a, v in ratios.items()
        if v
    }


def _lookup(node, dotted: str):
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def _default_of(study: dict, dotted: str):
    """A setting's default: the study's defaults if they set it, else SimulationConfig's."""
    from qsched.core.job import DEFAULT_SHOTS
    from qsched.core.simulation_config import SimulationConfig

    if dotted == "workload.generator.shots":  # the matrix writes it as defaults.shots (matrix.py)
        return study["defaults"].get("shots", DEFAULT_SHOTS)
    value = _lookup(study["defaults"], dotted)
    return value if value is not None else _lookup(SimulationConfig().to_dict(), dotted)


def run_factor_effects(
    all_rows: list[dict],
    experiments: list[str],
    main: list[str],
    study: dict,
    alpha: float,
) -> tuple[list[dict], list[dict]]:
    """Compare each vary-experiment setting against the default setting, paired by instance."""
    effects, stability = [], []
    for experiment in experiments:
        rows = [r for r in all_rows if r["experiment"] == experiment]
        names = sorted({k for r in rows for k in json.loads(r["factors"] or "{}")})
        default = {n: _default_of(study, n) for n in names}
        settings = sorted({r["factors"] for r in rows})
        default_rows = [r for r in rows if json.loads(r["factors"]) == default]
        if not default_rows:
            keys = {(r["scenario"], r["benchmark"], r["seed"]) for r in rows}
            default_rows = [
                r for r in all_rows if r["experiment"] in main and (r["scenario"], r["benchmark"], r["seed"]) in keys
            ]
        reference = {(r["scenario"], r["benchmark"], r["seed"], r["algorithm"]): r for r in default_rows}

        for setting in settings:
            if json.loads(setting) == default:
                continue
            current = [r for r in rows if r["factors"] == setting]
            for scenario, benchmark in sorted({(r["scenario"], r["benchmark"]) for r in current}):
                panel = [r for r in current if (r["scenario"], r["benchmark"]) == (scenario, benchmark)]
                algorithms = sorted({r["algorithm"] for r in panel})
                for metric in TEST_METRICS:
                    _collect_factor_metric(
                        effects,
                        stability,
                        experiment=experiment,
                        scenario=scenario,
                        benchmark=benchmark,
                        setting=setting,
                        default=default,
                        panel=panel,
                        reference=reference,
                        algorithms=algorithms,
                        metric=metric,
                        alpha=alpha,
                    )
    return effects, stability


def _collect_factor_metric(
    effects: list[dict],
    stability: list[dict],
    *,
    experiment: str,
    scenario: str,
    benchmark: str,
    setting: str,
    default: dict,
    panel: list[dict],
    reference: dict[tuple, dict],
    algorithms: list[str],
    metric: str,
    alpha: float,
) -> None:
    for algorithm in algorithms:
        pairs = []
        for r in panel:
            if r["algorithm"] != algorithm:
                continue
            ref = reference.get((scenario, benchmark, r["seed"], algorithm))
            a, b = _float(r[metric]), _float(ref[metric]) if ref else None
            if a is not None and b is not None:
                pairs.append((a, b))
        if not pairs:
            continue
        a, b = map(np.array, zip(*pairs, strict=False))
        test = wilcoxon_pair(a, b, METRICS[metric]) if len(pairs) >= 2 else {"p": float("nan")}
        effects.append({
            "experiment": experiment,
            "scenario": scenario,
            "benchmark": benchmark,
            "setting": setting,
            "default": json.dumps(default, sort_keys=True),
            "metric": metric,
            "algorithm": algorithm,
            "n": len(pairs),
            "mean_setting": float(a.mean()),
            "mean_default": float(b.mean()),
            "mean_change": float((a - b).mean()),
            "relative_change": float((a - b).mean() / b.mean()) if b.mean() else float("nan"),
            "p": test["p"],
        })

    ref_rows = [reference[k] for k in reference if k[:2] == (scenario, benchmark)]
    common = [a for a in algorithms if any(r["algorithm"] == a for r in ref_rows)]
    now = friedman_nemenyi(build_metric_table(panel, common, metric, for_ranking=True), METRICS[metric], alpha)
    before = friedman_nemenyi(build_metric_table(ref_rows, common, metric, for_ranking=True), METRICS[metric], alpha)
    if now and before:
        tau = stats.kendalltau(now["ranks"], before["ranks"])
        stability.append({
            "experiment": experiment,
            "scenario": scenario,
            "benchmark": benchmark,
            "setting": setting,
            "metric": metric,
            "algorithms": len(common),
            "kendall_tau": float(tau.statistic),
            "p": float(tau.pvalue),
        })


def factor_sensitivity(effects: list[dict], alpha: float) -> list[dict]:
    """Pool factor_effects over its panels (scenario x benchmark): one row per experiment,
    setting, metric and algorithm.

    relative_change is that of the pooled means, (mean at the setting - mean at the default)
    / mean at the default over every paired instance; improvement is the same number signed
    so that > 0 is better (lower makespan, higher fidelity, ...). panels_p_below_alpha counts
    the panels whose Wilcoxon p is below alpha (uncorrected: a screen, not a test).
    """
    pooled: dict[tuple, list[dict]] = defaultdict(list)
    for e in effects:
        pooled[(e["experiment"], e["setting"], e["metric"], e["algorithm"])].append(e)
    records = []
    for (experiment, setting, metric, algorithm), members in sorted(pooled.items()):
        n = sum(m["n"] for m in members)
        mean_setting = sum(m["n"] * m["mean_setting"] for m in members) / n
        mean_default = sum(m["n"] * m["mean_default"] for m in members) / n
        if mean_default:
            relative = (mean_setting - mean_default) / mean_default
        else:  # 0 -> 0 (e.g. no crosstalk without multi-programming) is no change
            relative = 0.0 if mean_setting == 0 else float("nan")
        records.append({
            "experiment": experiment,
            "setting": setting,
            "default": members[0]["default"],
            "metric": metric,
            "algorithm": algorithm,
            "n": n,
            "panels": len(members),
            "mean_setting": mean_setting,
            "mean_default": mean_default,
            "relative_change": relative,
            "improvement": -relative if METRICS[metric] else relative,
            "panels_p_below_alpha": sum(1 for m in members if m["p"] < alpha),
        })
    return records


def runs_at_solver_limit(rows: list[dict]) -> int:
    """MILQ runs whose solver used its whole time limit.

    Their schedule is the best found so far, so it depends on how fast the machine was.
    """
    from qsched.algorithms.optimizers.milq import MILQ

    limit = MILQ().time_limit
    return len({
        r["run_key"] for r in rows
        if r["algorithm"] == "MILQ" and (_float(r["schedule_latency"]) or 0.0) >= limit
    })


def by_size(records: list[dict]) -> list[str]:
    """The machine sets of scaling records, smallest cluster first."""
    return [name for _, name in sorted({(r["machines"], r["machine_set"]) for r in records})]


def compute_scaling_stats(rows: list[dict], order: list[str]) -> tuple[list[dict], list[dict]]:
    """Aggregate scaling cells and log-log latency growth slopes."""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["machine_set"], int(r["num_jobs"]), r["algorithm"])].append(r)

    records = []
    for (machine_set, n, algorithm), members in sorted(cells.items()):
        machines = int(members[0]["num_machines"])
        record = {"machine_set": machine_set, "machines": machines, "num_jobs": n, "algorithm": algorithm, "seeds": len(members)}
        for metric in SCALING_METRICS:
            values = [v for v in (_float(m[metric]) for m in members) if v is not None]
            record[f"{metric}_mean"] = float(np.mean(values)) if values else float("nan")
            record[f"{metric}_median"] = float(np.median(values)) if values else float("nan")
        records.append(record)

    slopes = []
    for machine_set, algorithm in itertools.product(by_size(records), order):
        points = [
            (r["num_jobs"], r["schedule_latency_median"])
            for r in records
            if r["machine_set"] == machine_set and r["algorithm"] == algorithm and r["schedule_latency_median"] > 0
        ]
        if len(points) >= 2:
            x, y = np.log([p[0] for p in points]), np.log([p[1] for p in points])
            slope, _intercept = np.polyfit(x, y, 1)
            slopes.append({
                "machine_set": machine_set,
                "algorithm": algorithm,
                "points": len(points),
                "latency_loglog_slope": float(slope),
                "latency_at_max_n": float(points[-1][1]),
                "max_n": int(points[-1][0]),
            })
    return records, slopes

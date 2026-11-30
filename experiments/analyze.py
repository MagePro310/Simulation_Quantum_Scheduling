#!/usr/bin/env python3
"""Statistical tests and figures for the paper, from a runs.csv of run_experiments.py.

summarize.py writes the descriptive tables (means, CIs, per-block Friedman ranks);
this script adds what Section 6's statistical analysis promises and the figures of
Section 7. Everything goes to <csv dir>/analysis/ (--out overrides):

    cd.csv             Friedman test, average ranks and Nemenyi critical difference per
                       group (all, baseline, tier1, tier2) x benchmark ("all" = pooled) x
                       metric; blocks are workload instances (scenario x benchmark x seed)
                       of the main experiment (RQ1, RQ4)
    nemenyi.csv        pairwise Nemenyi p-values, pooled over benchmarks
    cd/<group>__<metric>.pdf|png
                       critical-difference diagrams (Demsar 2006)
    wilcoxon.csv       planned pairs (matrix.yaml analysis.planned_pairs): Wilcoxon
                       signed-rank, Holm correction over the pairs of one metric and
                       level, effect size r = |z|/sqrt(n), wins/ties/losses
    spearman.csv       Spearman correlations of fidelity with utilization, crosstalk
                       exposure, cutting overhead and makespan (RQ2): pooled over runs
                       and within each workload instance
    pareto.csv, pareto_overall.pdf|png, pareto_panels.pdf|png
                       makespan-fidelity Pareto fronts (RQ2): per scenario x benchmark,
                       and overall on per-workload normalised values
    factor_effects.csv paired change of each metric against the default setting for the
                       experiments with a `vary` (RQ2 kappa, RQ5 policies), with Wilcoxon p
    rank_stability.csv Kendall tau between the algorithm ranking under each setting and
                       under the default one
    scaling.csv, scaling_slopes.csv, scaling_<metric>.pdf|png
                       grid experiments (RQ3): means per n x cluster, log-log growth slope
                       of scheduling latency in n, heatmaps
    gantt.pdf|png      Gantt charts of one workload for a few algorithms (RQ1), redrawn
                       from the per-batch records in json/

The main experiment is the suite's first experiment without `grid` or `vary`
(main_small for local, rq1_rq2_rq4 for full); --experiment overrides it.

    python experiments/analyze.py experiments/results/local/runs.csv
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import itertools
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import yaml
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from summarize import METRICS, _float, load, load_groups  # noqa: E402

MATRIX = HERE / "matrix.yaml"
INSTANCE = ("experiment", "scenario", "benchmark", "factors", "seed")
GRID_SCENARIO = re.compile(r"^n(\d+)_(\w+)$")

DEFAULT_PAIRS = [
    ["Adaptive_FFD", "FFD"],
    ["FFD_v2", "FFD"],
    ["LPT", "FFD"],
    ["QuFlex", "QGroup"],
    ["SCIM_MILQ_RL", "SCIM_MILQ_Meta"],
    ["QFOR", "DRLQ"],
]
DEFAULT_GANTT = {"scenario": "S2", "benchmark": "ghz", "seed": 1,
                 "algorithms": ["FFD", "LPT", "QGroup", "MILQ", "QOS", "CutAndShoot"]}
TEST_METRICS = ["makespan", "average_turnaround_time", "average_waiting_time", "average_fidelity",
                "cluster_qubit_utilization", "total_cutting_overhead", "crosstalk_exposure",
                "schedule_latency"]
CORRELATES = ["cluster_qubit_utilization", "crosstalk_exposure", "total_cutting_overhead", "makespan"]
SCALING_METRICS = ["schedule_latency", "makespan", "cluster_qubit_utilization"]
LABELS = {
    "makespan": "Makespan (virtual s)",
    "average_turnaround_time": "Mean turnaround (virtual s)",
    "average_waiting_time": "Mean waiting time (virtual s)",
    "average_fidelity": "Mean fidelity",
    "cluster_qubit_utilization": "Qubit utilization",
    "total_cutting_overhead": "Cutting overhead",
    "crosstalk_exposure": "Crosstalk exposure",
    "schedule_latency": "Scheduling latency (s)",
    "cutting_time": "Cutting time (s)",
    "setup_time": "Setup time (s)",
    "success_rate": "Success rate",
}

# Reference palette of the dataviz method: three categorical slots (the most a scatter
# may use), a one-hue sequential ramp, text and grid inks.
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
GROUP_STYLE = {"baseline": ("#257de0", "o"), "tier1": ("#f47230", "s"), "tier2": ("#00b894", "^"),
               # reference policies: neutral grey, not a fourth hue (a scatter carries three)
               "reference": ("#8c8c8c", "D")}
OTHER_STYLE = ("#666666", "D")
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
WHOLE_JOB, CUT_JOB = "#257de0", "#f47230"


# ----------------------------------------------------------------------
# Data selection
# ----------------------------------------------------------------------

def _matrices(csv_path: Path, override: Path | None) -> tuple[dict, dict]:
    """(matrix the runs used, matrix to take analysis settings from)."""
    def read(path: Path) -> dict:
        return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else {}
    used = read(override) if override else (read(csv_path.parent / "matrix.yaml") or read(MATRIX))
    current = read(MATRIX)
    settings = used if used.get("analysis") else current
    return used, settings


def _suite_experiments(rows: list[dict], matrix: dict) -> list[dict]:
    suites = matrix.get("suites") or {}
    names = {r["suite"] for r in rows}
    return [e for s in names for e in suites.get(s, [])]


def main_experiments(rows: list[dict], matrix: dict, chosen: list[str] | None) -> list[str]:
    present = {r["experiment"] for r in rows}
    if chosen:
        return [e for e in chosen if e in present]
    for experiment in _suite_experiments(rows, matrix):
        if experiment["name"] in present and "grid" not in experiment and not experiment.get("vary"):
            return [experiment["name"]]
    return sorted({r["experiment"] for r in rows if r["factors"] in ("", "{}")
                   and not GRID_SCENARIO.match(r["scenario"])})


def grid_experiments(rows: list[dict], matrix: dict) -> list[str]:
    present = {r["experiment"] for r in rows}
    from_matrix = [e["name"] for e in _suite_experiments(rows, matrix) if "grid" in e and e["name"] in present]
    return from_matrix or sorted({r["experiment"] for r in rows if GRID_SCENARIO.match(r["scenario"])})


def vary_experiments(rows: list[dict], matrix: dict) -> list[str]:
    present = {r["experiment"] for r in rows}
    return [e["name"] for e in _suite_experiments(rows, matrix) if e.get("vary") and e["name"] in present]


def algorithm_order(rows: list[dict], groups: dict[str, list[str]]) -> list[str]:
    present = {r["algorithm"] for r in rows}
    ordered = [a for members in groups.values() for a in members if a in present]
    return ordered + sorted(present - set(ordered))


def group_of(groups: dict[str, list[str]]) -> dict[str, str]:
    return {a: g for g, members in groups.items() for a in members}


def table(rows: list[dict], algorithms: list[str], metric: str, key=INSTANCE) -> np.ndarray:
    """Blocks x algorithms values, keeping only blocks where every algorithm has a value."""
    by_block: dict[tuple, dict[str, float | None]] = defaultdict(dict)
    for row in rows:
        if row["algorithm"] in algorithms:
            by_block[tuple(row[k] for k in key)][row["algorithm"]] = _float(row.get(metric))
    data = [[block[a] for a in algorithms] for _, block in sorted(by_block.items())
            if all(block.get(a) is not None for a in algorithms)]
    return np.array(data, dtype=float).reshape(len(data), len(algorithms))


# ----------------------------------------------------------------------
# Friedman + Nemenyi (Demsar 2006)
# ----------------------------------------------------------------------

def friedman_nemenyi(data: np.ndarray, lower_is_better: bool, alpha: float) -> dict | None:
    n, k = data.shape
    if n < 2 or k < 3:
        return None
    ranks = stats.rankdata(data if lower_is_better else -data, axis=1).mean(axis=0)
    varies = np.ptp(data, axis=1).any()
    p = float(stats.friedmanchisquare(*data.T).pvalue) if varies else 1.0
    se = math.sqrt(k * (k + 1) / (6 * n))
    q_alpha = float(stats.studentized_range.ppf(1 - alpha, k, np.inf)) / math.sqrt(2)
    return {"blocks": n, "k": k, "ranks": ranks, "friedman_p": p, "se": se, "cd": q_alpha * se}


def nemenyi_p(diff: float, se: float, k: int) -> float:
    return float(stats.studentized_range.sf(diff / se * math.sqrt(2), k, np.inf))


def cliques(names: list[str], ranks: np.ndarray, cd: float) -> list[tuple[int, int]]:
    """Maximal runs (i, j) of rank-sorted algorithms whose rank spread is below CD."""
    order = np.argsort(ranks)
    sorted_ranks = ranks[order]
    spans = []
    for i in range(len(order)):
        j = i
        while j + 1 < len(order) and sorted_ranks[j + 1] - sorted_ranks[i] < cd:
            j += 1
        if j > i and not any(a <= i and j <= b for a, b in spans):
            spans.append((i, j))
    return spans


def draw_cd(names: list[str], ranks: np.ndarray, cd: float, title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    k = len(names)
    order = np.argsort(ranks)
    spans = cliques(names, ranks, cd)
    half = math.ceil(k / 2)
    left, right = order[:half], order[half:][::-1]
    clique_top = 0.25
    rows_top = clique_top + 0.12 * max(len(spans), 1) + 0.25
    row_step = 0.32
    height_units = rows_top + row_step * max(len(left), len(right)) + 0.2
    fig, ax = plt.subplots(figsize=(7.0, 0.45 + 0.42 * height_units))
    ax.set_xlim(0, 1)
    ax.set_ylim(height_units, -0.95)
    ax.axis("off")

    lo, hi = 0.24, 0.76

    def x_of(rank: float) -> float:
        return lo + (hi - lo) * (rank - 1) / max(k - 1, 1)

    ax.plot([lo, hi], [0, 0], color=TEXT, lw=1)
    for tick in range(1, k + 1):
        ax.plot([x_of(tick)] * 2, [0, -0.08], color=TEXT, lw=1)
        ax.text(x_of(tick), -0.14, str(tick), ha="center", va="bottom", fontsize=7, color=TEXT_2)
    ax.plot([x_of(1), x_of(1 + cd)], [-0.62, -0.62], color=TEXT, lw=1.5)
    for edge in (1, 1 + cd):
        ax.plot([x_of(edge)] * 2, [-0.57, -0.67], color=TEXT, lw=1)
    ax.text(x_of(1 + cd / 2), -0.7, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)

    for i, (a, b) in enumerate(spans):
        y = clique_top + 0.12 * i
        ax.plot([x_of(ranks[order[a]]) - 0.004, x_of(ranks[order[b]]) + 0.004], [y, y],
                color=TEXT, lw=2.2, solid_capstyle="round")

    for side, members in (("left", left), ("right", right)):
        for i, index in enumerate(members):
            y = rows_top + row_step * i
            x = x_of(ranks[index])
            end = lo - 0.02 if side == "left" else hi + 0.02
            ax.plot([x, x, end], [0, y, y], color=TEXT_2, lw=0.8)
            label = f"{names[index]}  {ranks[index]:.2f}" if side == "left" else f"{ranks[index]:.2f}  {names[index]}"
            ax.text(end - 0.01 if side == "left" else end + 0.01, y, label,
                    ha="right" if side == "left" else "left", va="center", fontsize=7.5, color=TEXT)
    ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
    _save(fig, path)


# ----------------------------------------------------------------------
# Wilcoxon signed-rank with Holm correction
# ----------------------------------------------------------------------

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
    better = -diff if lower_is_better else diff          # > 0: A better
    nonzero = int(np.count_nonzero(better))
    record = {"n": len(diff), "median_diff_A_minus_B": float(np.median(diff)) if len(diff) else float("nan"),
              "A_wins": int((better > 0).sum()), "ties": int((better == 0).sum()), "B_wins": int((better < 0).sum())}
    if nonzero == 0:
        return {**record, "W": float("nan"), "p": 1.0, "r": 0.0}
    result = stats.wilcoxon(a, b, zero_method="wilcox", method="approx")
    z = float(result.zstatistic)
    return {**record, "W": float(result.statistic), "p": float(result.pvalue), "r": abs(z) / math.sqrt(nonzero)}


def run_wilcoxon(rows: list[dict], pairs: list[list[str]], alpha: float) -> list[dict]:
    present = {r["algorithm"] for r in rows}
    pairs = [p for p in pairs if p[0] in present and p[1] in present]
    levels = [("all", rows)] + [(f"benchmark={b}", [r for r in rows if r["benchmark"] == b])
                                 for b in sorted({r["benchmark"] for r in rows})]
    out = []
    for level, subset in levels:
        for metric in TEST_METRICS:
            lower = METRICS[metric]
            records = []
            for a, b in pairs:
                data = table(subset, [a, b], metric)
                if len(data) < 2:
                    continue
                records.append({"level": level, "metric": metric, "A": a, "B": b,
                                **wilcoxon_pair(data[:, 0], data[:, 1], lower)})
            for record, adjusted in zip(records, holm([r["p"] for r in records])):
                record["p_holm"] = adjusted
                if adjusted >= alpha:
                    record["better"] = "none"
                else:
                    record["better"] = "A" if record["A_wins"] > record["B_wins"] else "B"
            out += records
    return out


# ----------------------------------------------------------------------
# Spearman correlations (RQ2)
# ----------------------------------------------------------------------

def _spearman(x: list[float], y: list[float]) -> tuple[float, float, int]:
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    if len(pairs) < 3:
        return float("nan"), float("nan"), len(pairs)
    xs, ys = map(np.array, zip(*pairs))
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
            out.append({"x": other, "y": "average_fidelity", "level": "pooled", "scenario": scenario,
                        "benchmark": benchmark, "n": n, "rho": rho, "p": p})
            # within one workload instance (one seed): the algorithms' choices only
            by_instance: dict[tuple, list[dict]] = defaultdict(list)
            for r in subset:
                by_instance[tuple(r[k] for k in INSTANCE)].append(r)
            rhos, significant = [], 0
            for members in by_instance.values():
                value, pv, _ = _spearman([_float(r[other]) for r in members],
                                         [_float(r["average_fidelity"]) for r in members])
                if not math.isnan(value):
                    rhos.append(value)
                    significant += pv < alpha
            out.append({"x": other, "y": "average_fidelity", "level": "within_instance", "scenario": scenario,
                        "benchmark": benchmark, "n": len(rhos),
                        "rho": float(np.mean(rhos)) if rhos else float("nan"),
                        "rho_median": float(np.median(rhos)) if rhos else float("nan"),
                        "share_significant": significant / len(rhos) if rhos else float("nan")})
    return out


# ----------------------------------------------------------------------
# Pareto fronts (RQ2)
# ----------------------------------------------------------------------

def pareto_front(points: dict[str, tuple[float, float]]) -> list[str]:
    """Algorithms not dominated in (lower x, higher y)."""
    front = []
    for name, (x, y) in points.items():
        dominated = any(
            (ox <= x and oy >= y) and (ox < x or oy > y)
            for other, (ox, oy) in points.items() if other != name
        )
        if not dominated:
            front.append(name)
    return sorted(front, key=lambda n: points[n][0])


def _means(rows: list[dict], metric: str) -> dict[str, float]:
    values: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        v = _float(r[metric])
        if v is not None:
            values[r["algorithm"]].append(v)
    return {a: float(np.mean(v)) for a, v in values.items()}


def normalised_points(rows: list[dict]) -> dict[str, tuple[float, float]]:
    """Per instance: makespan / best makespan and fidelity / best fidelity; then mean (geometric for ratios)."""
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
    return {a: (float(np.exp(np.mean(np.log([x for x, _ in v])))), float(np.mean([y for _, y in v])))
            for a, v in ratios.items() if v}


_OFFSETS = [(4, 3), (4, -9), (-4, 3), (-4, -9), (0, 6), (0, -12), (8, 9), (8, -15), (-8, 9), (-8, -15)]


def _place_labels(ax, labels: list[tuple[str, float, float, str]]) -> None:
    """Direct labels next to their points, each at the first offset that overlaps no earlier label or point."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = [ax.transData.transform((x, y)) for _, x, y, _ in labels]
    taken = [(px - 4, py - 4, px + 4, py + 4) for px, py in points]

    def overlaps(box) -> bool:
        return any(box.x0 < b[2] and box.x1 > b[0] and box.y0 < b[3] and box.y1 > b[1] for b in taken)

    for (name, x, y, color), _ in sorted(zip(labels, points), key=lambda item: -item[1][1]):
        text = None
        for dx, dy in _OFFSETS:
            if text is not None:
                text.remove()
            text = ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.3,
                               color=color, zorder=4, ha="left" if dx >= 0 else "right")
            box = text.get_window_extent(renderer)
            if not overlaps(box):
                break
        taken.append((box.x0, box.y0, box.x1, box.y1))


def _scatter(ax, points, groups_of, label_all: bool) -> list[str]:
    front = pareto_front(points)
    fx, fy = zip(*(points[n] for n in front))
    ax.step(fx, fy, where="post", color=TEXT_2, lw=1, ls="--", zorder=1)
    for name, (x, y) in points.items():
        color, marker = GROUP_STYLE.get(groups_of.get(name), OTHER_STYLE)
        ax.scatter([x], [y], s=34 if name in front else 22, color=color, marker=marker,
                   edgecolor=SURFACE, linewidth=1.2, zorder=3, alpha=1 if name in front else 0.75)
    _style_axes(ax)
    ax.margins(x=0.08, y=0.08)
    # placed by _label_axes once the figure's layout is final
    ax._pending_labels = [(name, x, y, TEXT if name in front else TEXT_2)
                          for name, (x, y) in points.items() if label_all or name in front]
    return front


def _label_axes(fig) -> None:
    for ax in fig.axes:
        if getattr(ax, "_pending_labels", None):
            _place_labels(ax, ax._pending_labels)


def _group_legend(fig, groups_present: list[str]) -> None:
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color=GROUP_STYLE[g][0], marker=GROUP_STYLE[g][1], ls="", markersize=6,
                      markeredgecolor=SURFACE, label=g) for g in groups_present if g in GROUP_STYLE]
    handles.append(Line2D([], [], color=TEXT_2, ls="--", lw=1, label="Pareto front"))
    fig.legend(handles=handles, loc="upper right", ncol=len(handles), frameon=False, fontsize=7.5,
               labelcolor=TEXT)


def run_pareto(rows: list[dict], groups: dict[str, list[str]], out: Path) -> list[dict]:
    import matplotlib.pyplot as plt

    groups_of = group_of(groups)
    records = []
    overall = normalised_points(rows)
    if len(overall) >= 2:
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        front = _scatter(ax, overall, groups_of, label_all=True)
        ax.set_xlabel("Makespan / best makespan of the workload (geometric mean)", fontsize=8, color=TEXT)
        ax.set_ylabel("Fidelity / best fidelity of the workload (mean)", fontsize=8, color=TEXT)
        _group_legend(fig, list(groups))
        fig.subplots_adjust(top=0.9)
        _label_axes(fig)
        _save(fig, out / "pareto_overall")
        for name, (x, y) in overall.items():
            records.append({"scenario": "all", "benchmark": "all", "algorithm": name, "makespan": x,
                            "fidelity": y, "on_front": name in front, "values": "normalised"})

    scenarios = sorted({r["scenario"] for r in rows})
    benchmarks = sorted({r["benchmark"] for r in rows})
    fig, axes = plt.subplots(len(scenarios), len(benchmarks), squeeze=False,
                             figsize=(3.3 * len(benchmarks), 2.7 * len(scenarios)))
    for (i, scenario), (j, benchmark) in itertools.product(enumerate(scenarios), enumerate(benchmarks)):
        ax = axes[i][j]
        subset = [r for r in rows if r["scenario"] == scenario and r["benchmark"] == benchmark]
        mk, fid = _means(subset, "makespan"), _means(subset, "average_fidelity")
        points = {a: (mk[a], fid[a]) for a in mk if a in fid}
        if len(points) < 2:
            ax.axis("off")
            continue
        front = _scatter(ax, points, groups_of, label_all=False)
        ax.set_title(f"{scenario} · {benchmark}", fontsize=8, color=TEXT, loc="left")
        if i == len(scenarios) - 1:
            ax.set_xlabel(LABELS["makespan"], fontsize=7.5, color=TEXT)
        if j == 0:
            ax.set_ylabel(LABELS["average_fidelity"], fontsize=7.5, color=TEXT)
        for name, (x, y) in points.items():
            records.append({"scenario": scenario, "benchmark": benchmark, "algorithm": name, "makespan": x,
                            "fidelity": y, "on_front": name in front, "values": "mean"})
    _group_legend(fig, list(groups))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _label_axes(fig)
    _save(fig, out / "pareto_panels")
    return records


# ----------------------------------------------------------------------
# Factor effects (RQ2 kappa, RQ5 policies)
# ----------------------------------------------------------------------

def _default_of(matrix: dict, dotted: str):
    node = matrix.get("defaults", {})
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def run_factor_effects(all_rows: list[dict], experiments: list[str], main: list[str], matrix: dict,
                       alpha: float) -> tuple[list[dict], list[dict]]:
    """Each setting of a vary experiment against the default setting, paired by workload instance.

    The default setting is taken from the same experiment if it ran it (full: kappa = 2,
    strict/greedy), otherwise from the main experiment's runs of the same scenario,
    benchmark and seed (same config, factors {}).
    """
    effects, stability = [], []
    for experiment in experiments:
        rows = [r for r in all_rows if r["experiment"] == experiment]
        names = sorted({k for r in rows for k in json.loads(r["factors"] or "{}")})
        default = {n: _default_of(matrix, n) for n in names}
        settings = sorted({r["factors"] for r in rows})
        default_rows = [r for r in rows if json.loads(r["factors"]) == default]
        if not default_rows:
            keys = {(r["scenario"], r["benchmark"], r["seed"]) for r in rows}
            default_rows = [r for r in all_rows if r["experiment"] in main
                            and (r["scenario"], r["benchmark"], r["seed"]) in keys]
        reference = {(r["scenario"], r["benchmark"], r["seed"], r["algorithm"]): r for r in default_rows}
        for setting in settings:
            if json.loads(setting) == default:
                continue
            current = [r for r in rows if r["factors"] == setting]
            for (scenario, benchmark) in sorted({(r["scenario"], r["benchmark"]) for r in current}):
                panel = [r for r in current if (r["scenario"], r["benchmark"]) == (scenario, benchmark)]
                algorithms = sorted({r["algorithm"] for r in panel})
                for metric in TEST_METRICS:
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
                        a, b = map(np.array, zip(*pairs))
                        test = wilcoxon_pair(a, b, METRICS[metric]) if len(pairs) >= 2 else {"p": float("nan")}
                        effects.append({"experiment": experiment, "scenario": scenario, "benchmark": benchmark,
                                        "setting": setting, "default": json.dumps(default, sort_keys=True),
                                        "metric": metric, "algorithm": algorithm, "n": len(pairs),
                                        "mean_setting": float(a.mean()), "mean_default": float(b.mean()),
                                        "mean_change": float((a - b).mean()),
                                        "relative_change": float((a - b).mean() / b.mean()) if b.mean() else float("nan"),
                                        "p": test["p"]})
                    # ranking stability: algorithms' mean ranks under this setting vs the default
                    ref_rows = [reference[k] for k in reference if k[:2] == (scenario, benchmark)]
                    common = [a for a in algorithms if any(r["algorithm"] == a for r in ref_rows)]
                    now = friedman_nemenyi(table(panel, common, metric), METRICS[metric], alpha)
                    before = friedman_nemenyi(table(ref_rows, common, metric), METRICS[metric], alpha)
                    if now and before:
                        tau = stats.kendalltau(now["ranks"], before["ranks"])
                        stability.append({"experiment": experiment, "scenario": scenario, "benchmark": benchmark,
                                          "setting": setting, "metric": metric, "algorithms": len(common),
                                          "kendall_tau": float(tau.statistic), "p": float(tau.pvalue)})
    return effects, stability


# ----------------------------------------------------------------------
# Scaling (RQ3)
# ----------------------------------------------------------------------

def run_scaling(rows: list[dict], order: list[str], out: Path, figures: bool = True) -> tuple[list[dict], list[dict]]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        cells[(r["machine_set"], int(r["num_jobs"]), r["algorithm"])].append(r)
    records = []
    for (machine_set, n, algorithm), members in sorted(cells.items()):
        record = {"machine_set": machine_set, "num_jobs": n, "algorithm": algorithm, "seeds": len(members)}
        for metric in SCALING_METRICS:
            values = [v for v in (_float(m[metric]) for m in members) if v is not None]
            record[f"{metric}_mean"] = float(np.mean(values)) if values else float("nan")
            record[f"{metric}_median"] = float(np.median(values)) if values else float("nan")
        records.append(record)

    slopes = []
    machine_sets = sorted({r["machine_set"] for r in records}, key=lambda m: (len(m), m))
    for machine_set, algorithm in itertools.product(machine_sets, order):
        points = [(r["num_jobs"], r["schedule_latency_median"]) for r in records
                  if r["machine_set"] == machine_set and r["algorithm"] == algorithm
                  and r["schedule_latency_median"] > 0]
        if len(points) >= 2:
            x, y = np.log([p[0] for p in points]), np.log([p[1] for p in points])
            slope, intercept = np.polyfit(x, y, 1)
            slopes.append({"machine_set": machine_set, "algorithm": algorithm, "points": len(points),
                           "latency_loglog_slope": float(slope),
                           "latency_at_max_n": float(points[-1][1]), "max_n": int(points[-1][0])})

    if not figures:
        return records, slopes
    cmap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    sizes = sorted({r["num_jobs"] for r in records})
    algorithms = [a for a in order if any(r["algorithm"] == a for r in records)]
    lookup = {(r["machine_set"], r["num_jobs"], r["algorithm"]): r for r in records}
    for metric in SCALING_METRICS:
        values = np.array([r[f"{metric}_median"] for r in records], dtype=float)
        finite = values[np.isfinite(values)]
        if not len(finite):
            continue
        log = metric != "cluster_qubit_utilization" and finite.min() > 0
        norm = LogNorm(finite.min(), finite.max()) if log and finite.max() > finite.min() else Normalize(finite.min(), finite.max())
        fig, axes = plt.subplots(1, len(machine_sets), squeeze=False, sharey=True,
                                 figsize=(1.0 + 0.55 * len(sizes) * len(machine_sets), 0.6 + 0.24 * len(algorithms)))
        for ax, machine_set in zip(axes[0], machine_sets):
            grid = np.array([[lookup.get((machine_set, n, a), {}).get(f"{metric}_median", np.nan) for n in sizes]
                             for a in algorithms], dtype=float)
            ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect="auto")
            for (i, j), v in np.ndenumerate(grid):
                if np.isfinite(v):
                    dark = norm(v) > 0.55
                    ax.text(j, i, _fmt(v), ha="center", va="center", fontsize=5.8,
                            color=SURFACE if dark else TEXT)
            ax.set_xticks(range(len(sizes)), [str(n) for n in sizes], fontsize=7, color=TEXT)
            ax.set_yticks(range(len(algorithms)), algorithms, fontsize=7, color=TEXT)
            ax.set_xlabel("jobs n", fontsize=7.5, color=TEXT)
            ax.set_title(f"cluster {machine_set}", fontsize=8, color=TEXT, loc="left")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks(np.arange(-0.5, len(sizes)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(algorithms)), minor=True)
            ax.grid(which="minor", color=SURFACE, linewidth=1.5)
            ax.tick_params(which="minor", length=0)
        fig.suptitle(f"{LABELS[metric]}, median over seeds", fontsize=8.5, color=TEXT, x=0.01, ha="left")
        fig.tight_layout()
        _save(fig, out / f"scaling_{metric}")
    return records, slopes


# ----------------------------------------------------------------------
# Gantt (RQ1)
# ----------------------------------------------------------------------

def _short(job_id: str) -> str:
    label = job_id[3:] if job_id.startswith("job") else job_id
    return label.replace("_sub_", "").replace("_shot", "s")


def run_gantt(all_rows: list[dict], main: list[str], settings: dict, csv_dir: Path, out: Path) -> str | None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = [r for r in all_rows if r["experiment"] in main]
    if not rows:
        return None
    scenarios = sorted({r["scenario"] for r in rows})
    benchmarks = sorted({r["benchmark"] for r in rows})
    seeds = sorted({int(r["seed"]) for r in rows})
    scenario = settings["scenario"] if settings["scenario"] in scenarios else scenarios[-1]
    benchmark = settings["benchmark"] if settings["benchmark"] in benchmarks else benchmarks[0]
    seed = int(settings["seed"]) if int(settings["seed"]) in seeds else seeds[0]
    chosen = {r["algorithm"]: r for r in rows if r["scenario"] == scenario and r["benchmark"] == benchmark
              and int(r["seed"]) == seed}
    algorithms = [a for a in settings["algorithms"] if a in chosen]
    results = {}
    for a in algorithms:
        path = csv_dir / "json" / f"{chosen[a]['run_id']}.json"
        if path.is_file():
            results[a] = json.loads(path.read_text(encoding="utf-8"))["execution_summary"]
    if not results:
        return None

    machines = sorted({b["machine_name"] for s in results.values() for b in s["batches"]})
    horizon = max(b["end_time"] for s in results.values() for b in s["batches"])
    fig, axes = plt.subplots(len(results), 1, sharex=True, squeeze=False,
                             figsize=(7.0, 0.5 + (0.28 * len(machines) + 0.35) * len(results)))
    for ax, (algorithm, summary) in zip(axes[:, 0], results.items()):
        for batch in summary["batches"]:
            row = machines.index(batch["machine_name"])
            cut = any("_sub_" in j for j in batch["job_ids"])
            width = batch["end_time"] - batch["start_time"]
            ax.barh(row, width, left=batch["start_time"], height=0.7, color=CUT_JOB if cut else WHOLE_JOB,
                    edgecolor=SURFACE, linewidth=1.0)
            label = ",".join(_short(j) for j in batch["job_ids"])
            if width / horizon > 0.012 * max(len(label), 2):
                ax.text(batch["start_time"] + width / 2, row, label, ha="center", va="center",
                        fontsize=5.5, color=SURFACE)
        ax.set_yticks(range(len(machines)), [m.replace("fake_", "") for m in machines], fontsize=6.5, color=TEXT)
        ax.invert_yaxis()
        ax.set_title(f"{algorithm}  (makespan {summary['makespan']:.2f} s)", fontsize=7.5, color=TEXT, loc="left")
        _style_axes(ax, grid_axis="x")
    axes[-1, 0].set_xlabel("Virtual time (s)", fontsize=7.5, color=TEXT)
    fig.legend(handles=[Patch(color=WHOLE_JOB, label="whole jobs"), Patch(color=CUT_JOB, label="contains a cut subcircuit")],
               loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=2, frameon=False, fontsize=7, labelcolor=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out / "gantt")
    return f"{main[0]} {scenario} {benchmark} seed {seed}: {', '.join(results)}"


# ----------------------------------------------------------------------
# Output helpers
# ----------------------------------------------------------------------

def _fmt(value: float) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    if value >= 1:
        return f"{value:.2f}"
    return f"{value:.2g}"


def _style_axes(ax, grid_axis: str = "both") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_2)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT_2, labelsize=6.5, labelcolor=TEXT)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _save(fig, stem: Path) -> None:
    import matplotlib.pyplot as plt

    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _write(path: Path, records: list[dict]) -> None:
    if not records:
        return
    fields: list[str] = []
    for record in records:
        fields += [k for k in record if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


# ----------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <csv dir>/analysis")
    parser.add_argument("--matrix", type=Path, default=None,
                        help="matrix.yaml (default: the copy next to the CSV, else experiments/)")
    parser.add_argument("--experiment", action="append", help="main experiment(s) for ranks, tests and Pareto")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")

    rows = load(args.csv)
    if not rows:
        print("No successful runs in", args.csv)
        return 1
    matrix, settings = _matrices(args.csv, args.matrix)
    groups = load_groups(args.matrix) if args.matrix else (load_groups(args.csv.parent / "matrix.yaml") or load_groups(MATRIX))
    analysis = settings.get("analysis") or {}
    out = args.out or args.csv.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    order = algorithm_order(rows, groups)

    main_names = main_experiments(rows, matrix, args.experiment)
    main_rows = [r for r in rows if r["experiment"] in main_names]
    print(f"{len(rows)} successful runs; main experiment(s): {', '.join(main_names) or 'none'}")

    # Friedman + Nemenyi, overall and per benchmark (RQ1, RQ4)
    cd_records, nemenyi_records, figures = [], [], 0
    benchmarks = ["all"] + sorted({r["benchmark"] for r in main_rows})
    for group, members in {"all": order, **groups}.items():
        algorithms = [a for a in order if a in members]
        if len(algorithms) < 3:      # Friedman needs three algorithms
            continue
        for benchmark in benchmarks:
            subset = main_rows if benchmark == "all" else [r for r in main_rows if r["benchmark"] == benchmark]
            for metric, lower in METRICS.items():
                result = friedman_nemenyi(table(subset, algorithms, metric), lower, args.alpha)
                if result is None:
                    continue
                cd_records.append({"group": group, "benchmark": benchmark, "metric": metric,
                                   "blocks": result["blocks"], "algorithms": result["k"],
                                   "friedman_p": result["friedman_p"], "cd": result["cd"],
                                   **{f"rank_{a}": float(r) for a, r in zip(algorithms, result["ranks"])}})
                if benchmark != "all":
                    continue
                for (i, a), (j, b) in itertools.combinations(enumerate(algorithms), 2):
                    diff = abs(result["ranks"][i] - result["ranks"][j])
                    nemenyi_records.append({"group": group, "metric": metric, "A": a, "B": b,
                                            "rank_A": float(result["ranks"][i]), "rank_B": float(result["ranks"][j]),
                                            "rank_diff": float(diff), "cd": result["cd"],
                                            "p_nemenyi": nemenyi_p(diff, result["se"], result["k"]),
                                            "significant": bool(diff > result["cd"] and result["friedman_p"] < args.alpha)})
                if not args.no_figures and metric in TEST_METRICS + ["success_rate"]:
                    title = (f"{LABELS[metric]} — group {group}, {result['blocks']} workloads, "
                             f"Friedman p = {result['friedman_p']:.2g}")
                    draw_cd(algorithms, result["ranks"], result["cd"], title, out / "cd" / f"{group}__{metric}")
                    figures += 1
    _write(out / "cd.csv", cd_records)
    _write(out / "nemenyi.csv", nemenyi_records)
    print(f"cd.csv ({len(cd_records)} rows), nemenyi.csv ({len(nemenyi_records)} rows), {figures} CD diagrams")

    pairs = analysis.get("planned_pairs") or DEFAULT_PAIRS
    wilcoxon = run_wilcoxon(main_rows, pairs, args.alpha)
    _write(out / "wilcoxon.csv", wilcoxon)
    print(f"wilcoxon.csv ({len(wilcoxon)} rows, {len(pairs)} planned pairs)")

    spearman = run_spearman(main_rows, args.alpha)
    _write(out / "spearman.csv", spearman)
    print(f"spearman.csv ({len(spearman)} rows)")

    if not args.no_figures and main_rows:
        pareto = run_pareto(main_rows, groups, out)
        _write(out / "pareto.csv", pareto)
        print(f"pareto.csv, pareto_overall, pareto_panels")

    vary = vary_experiments(rows, matrix)
    if vary:
        effects, stability = run_factor_effects(rows, vary, main_names, matrix, args.alpha)
        _write(out / "factor_effects.csv", effects)
        _write(out / "rank_stability.csv", stability)
        print(f"factor_effects.csv ({len(effects)} rows), rank_stability.csv ({len(stability)} rows): {', '.join(vary)}")

    grid = grid_experiments(rows, matrix)
    if grid:
        scaling, slopes = run_scaling([r for r in rows if r["experiment"] in grid], order, out,
                                      figures=not args.no_figures)
        _write(out / "scaling.csv", scaling)
        _write(out / "scaling_slopes.csv", slopes)
        print(f"scaling.csv, scaling_slopes.csv, scaling heatmaps: {', '.join(grid)}")
    else:
        print("no grid experiment (RQ3 scaling) in this CSV")

    if not args.no_figures:
        gantt = run_gantt(rows, main_names, {**DEFAULT_GANTT, **(analysis.get("gantt") or {})}, args.csv.parent, out)
        print(f"gantt: {gantt}" if gantt else "gantt: no json results found")
    print(f"Output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Figure generation helpers for experiment analysis."""

from __future__ import annotations

import itertools
import json
import math
import textwrap
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from analysis_stats import (
    SCALING_METRICS,
    by_size,
    compute_scaling_stats,
    group_of,
    metric_means,
    normalised_points,
    pareto_front,
)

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

TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e5e5e5", "#ffffff"
LEADER_LINE = "#a6a6a6"  # joins a far label to its point
GROUP_STYLE = {
    "ours": ("#257de0", "o"),
    "reimplemented": ("#f47230", "s"),
    "baseline_policies": ("#8c8c8c", "D"),
}
OTHER_STYLE = ("#666666", "D")
# the groups as the paper names them, with its abbreviations
GROUP_LABELS = {
    "ours": "basic heuristics (CS)",
    "reimplemented": "reimplemented (CL)",
    "baseline_policies": "reference (TC)",
}
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
WHOLE_JOB, CUT_JOB = "#257de0", "#f47230"
# decision times by kind of method; colours apart from GROUP_STYLE's, which mean the paper's groups
METAHEURISTICS = {"SCIM_MILQ_Meta", "QCOEM", "Qonductor"}  # the other optimizers are exact
FAMILY_STYLE = {
    "exact optimizers": ("#6f4bd8", "o"),
    "metaheuristics": ("#d1495b", "s"),
    "learned": ("#0e8f8f", "^"),
    "heuristics and policies": ("#b3b3b3", None),
}
LABELLED_HEURISTICS = {"ResourceAware", "Greedy", "FFD", "RoundRobin"}
GANTT_ROW, GANTT_BAR = 0.35, 0.8  # inches per machine, and the share of them its bars take
_OFFSETS = [(4, 3), (4, -9), (-4, 3), (-4, -9), (0, 6), (0, -12), (8, 9), (8, -15), (-8, 9), (-8, -15)]
# farther places, joined to the point by a leader line, for a label that fits none of the near ones
_FAR_OFFSETS = [(dx, dy) for dy in (16, -22, 28, -34, 40, -46) for dx in (14, -14, 32, -32)]

CLEARLY = 1.2  # a label without a leader line is this many times farther from any other point
SAME_SPOT = 0.0005  # the overall Pareto figure names two algorithms together if both coordinates differ by less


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


def _save(fig, stem: Path, crop: str | None = "tight") -> None:
    import matplotlib.pyplot as plt

    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches=crop)
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches=crop)
    plt.close(fig)


def draw_rank_intervals(records: list[dict], title: str, path: Path, groups_of: dict[str, str]) -> None:
    """One row per algorithm, best on top: its mean rank over the cells with the 95% cluster-bootstrap
    interval (cells.rank_table's records of one group and metric, best first).

    A filled marker: the cells do not separate the algorithm from the leader. The test is paired, so
    overlapping bars do not mean "no difference". The band is the leader's interval. Drawn at its
    printed size (half a page wide).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    k = len(records)
    present = [g for g in GROUP_STYLE if g in {groups_of.get(r["algorithm"]) for r in records}]
    # margins in inches, the same in every figure, so that panels set side by side line up
    width, left, right, bottom, top = 3.5, 1.08, 0.27, 0.38, 0.38 if len(present) > 1 else 0.22
    height = bottom + top + 0.135 * k
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height, top=1 - top / height)
    ax.axvspan(records[0]["low"], records[0]["high"], color=GRID, lw=0, zorder=0)
    for y, record in enumerate(records):
        color, marker = GROUP_STYLE.get(groups_of.get(record["algorithm"], ""), OTHER_STYLE)
        ax.plot([record["low"], record["high"]], [y, y], color=color, lw=1.4, solid_capstyle="butt", zorder=2)
        ax.plot(record["rank"], y, marker=marker, markersize=4.5, markeredgewidth=1.0, markeredgecolor=color,
                color=color if record["top_group"] else SURFACE, zorder=3)
        ax.annotate(f"{record['rank']:.1f}", (1, y), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", ha="left", va="center", fontsize=6.5, color=TEXT_2)
    _style_axes(ax, grid_axis="x")
    ax.set_xlim(0.7, k + 0.3)
    ax.set_xticks(range(1, k + 1) if k <= 12 else [1, *range(5, k + 1, 5)])
    ax.set_ylim(k - 0.4, -0.6)
    ax.set_yticks(range(k), [r["algorithm"] for r in records])
    ax.tick_params(axis="y", length=0, labelsize=6.5)
    ax.set_xlabel(f"Mean rank over {records[0]['cells']} cells, with 95% bootstrap interval", fontsize=7, color=TEXT)
    ax.set_title(title, fontsize=8, color=TEXT, loc="left", pad=15 if len(present) > 1 else 4)
    handles = [
        Line2D([], [], color=GROUP_STYLE[g][0], marker=GROUP_STYLE[g][1], lw=1.4, markersize=4.5,
               markeredgecolor=SURFACE, label=GROUP_LABELS[g])
        for g in present
    ]
    if len(present) > 1:
        fig.legend(handles=handles, loc="lower right", bbox_to_anchor=(1, 1 - top / height), ncol=len(handles),
                   frameon=False, fontsize=6, labelcolor=TEXT, handlelength=1.4, columnspacing=0.9,
                   handletextpad=0.4, borderaxespad=0.1)
    _save(fig, path, crop=None)


def _gap(box, point) -> float:
    """Distance in display units from a point to a box, 0 inside it."""
    dx = max(box.x0 - point[0], 0.0, point[0] - box.x1)
    dy = max(box.y0 - point[1], 0.0, point[1] - box.y1)
    return math.hypot(dx, dy)


def _place_labels(ax, labels: list[tuple[str, float, float, str]], steps: Sequence[tuple[float, float]] = ()) -> None:
    """Direct labels next to their points. Each goes to the first offset that overlaps no point
    or label and stays inside the axes; a near label must also lie closer to its own point than
    to any other (CLEARLY so), and a far one gets a leader line. `steps`: the points of a step line (where =
    "post") that the labels must not cross either."""
    from matplotlib.text import Text

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame = ax.get_window_extent(renderer)
    points = [ax.transData.transform((x, y)) for _, x, y, _ in labels]
    taken = [(px - 4, py - 4, px + 4, py + 4) for px, py in points]
    corners = [ax.transData.transform(p) for p in steps]
    for (x0, y0), (x1, y1) in itertools.pairwise(corners):  # each step goes right, then up
        taken += [(x0, y0, x1, y0), (x1, y0, x1, y1)]
    leader = {"arrowstyle": "-", "color": LEADER_LINE, "lw": 0.5, "shrinkA": 0, "shrinkB": 3}

    def free(box, own: int, near: bool) -> bool:
        inside = frame.x0 <= box.x0 and box.x1 <= frame.x1 and frame.y0 <= box.y0 and box.y1 <= frame.y1
        clear = not any(box.x0 < b[2] and box.x1 > b[0] and box.y0 < b[3] and box.y1 > b[1] for b in taken)
        # without a leader line, the label must read as its own point's
        others = [p for i, p in enumerate(points) if i != own]
        own_nearest = not near or all(_gap(box, p) >= CLEARLY * _gap(box, points[own]) for p in others)
        return inside and clear and own_nearest

    for index in sorted(range(len(labels)), key=lambda i: -points[i][1]):
        name, x, y, color = labels[index]
        text = None
        for k, (dx, dy) in enumerate(_OFFSETS + _FAR_OFFSETS):
            near = k < len(_OFFSETS)
            if text is not None:
                text.remove()
            text = ax.annotate(
                name,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=6.3,
                color=color,
                zorder=4,
                ha="left" if dx >= 0 else "right",
                va="baseline" if near else "center",
                arrowprops=None if near else leader,
            )
            text.update_positions(renderer)
            box = Text.get_window_extent(text, renderer)  # the text alone, without the leader
            if free(box, index, near):
                break
        taken.append((box.x0, box.y0, box.x1, box.y1))


def _scatter(ax, points, groups_of, pending_labels: dict) -> list[str]:
    """Algorithms as points, those on the Pareto front (joined by a dashed line) in full colour.
    Only the front gets a name."""
    front = pareto_front(points)
    fx, fy = zip(*(points[n] for n in front), strict=False)
    ax.step(fx, fy, where="post", color=TEXT_2, lw=1, ls="--", zorder=1)
    for name, (x, y) in points.items():
        color, marker = GROUP_STYLE.get(groups_of.get(name), OTHER_STYLE)
        ax.scatter(
            [x],
            [y],
            s=34 if name in front else 22,
            color=color,
            marker=marker,
            edgecolor=SURFACE,
            linewidth=1.2,
            zorder=3,
            alpha=1 if name in front else 0.5,
        )
    _style_axes(ax)
    ax.margins(x=0.08, y=0.08)
    pending_labels[ax] = [
        (name, x, y, TEXT if name in front else TEXT_2)
        for name, (x, y) in points.items()
        if name in front
    ]
    return front


def _joined_labels(points: dict[str, tuple[float, float]], front: list[str]) -> list[tuple[str, float, float, str]]:
    """Labels for _place_labels, one for algorithms whose points print on top of each other."""
    spots: dict[tuple[float, float], list[str]] = {}
    for name, (x, y) in points.items():
        same = next((s for s in spots if abs(s[0] - x) < SAME_SPOT and abs(s[1] - y) < SAME_SPOT), (x, y))
        spots.setdefault(same, []).append(name)
    return [
        (", ".join(names), x, y, TEXT if set(names) & set(front) else TEXT_2)
        for (x, y), names in spots.items()
    ]


def _log_makespan_axis(ax, ticks: Sequence[float]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Makespan / best makespan of the workload", fontsize=7, color=TEXT)


def _draw_overall_pareto(points: dict[str, tuple[float, float]], groups_of: dict[str, str], stem: Path) -> None:
    """The overall front of the paper: normalised_points with every algorithm named. Left all of
    them; right, enlarged, those up to the slowest one on the front, so the whole front is in it.
    Both makespan axes are log. Drawn at its printed size (the page's width)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, (wide, close) = plt.subplots(1, 2, figsize=(7.0, 3.9), width_ratios=(1, 2.2))
    pending: dict = {}
    front = _scatter(wide, points, groups_of, pending)
    _scatter(close, points, groups_of, pending)

    limit = 1.07 * max(points[name][0] for name in front)
    crowded = {name: xy for name, xy in points.items() if xy[0] <= limit}
    for ax, shown in ((wide, points.keys() - crowded.keys()), (close, crowded.keys())):
        pending[ax] = _joined_labels({n: points[n] for n in points if n in shown}, front)
    slowest = max(x for x, _ in points.values())
    _log_makespan_axis(wide, [t for t in (1, 1.5, 2, 3, 5, 8, 12, 20) if t <= 1.2 * slowest])
    _log_makespan_axis(close, [t for t in (1, 1.1, 1.2, 1.3, 1.4, 1.6, 1.8, 2, 2.4, 3, 5, 8, 12, 20) if t <= limit])
    wide.set_ylabel("Fidelity / best fidelity of the workload", fontsize=7, color=TEXT)

    ys = [y for _, y in crowded.values()]
    pad = 0.09 * (max(ys) - min(ys)) or 0.01
    close.set_xlim(0.85, limit)  # 1 is the best possible; the room on its left is for labels
    close.set_ylim(min(ys) - pad, max(ys) + pad)
    (x0, x1), (y0, y1) = close.get_xlim(), close.get_ylim()
    wide.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=TEXT_2, lw=0.6, zorder=2))
    wide.set_xlim(left=0.96 * x0)  # the whole box in view
    wide.set_ylim(y0 - 0.03 * (y1 - y0), y1 + 0.03 * (y1 - y0))
    wide.set_title("(a) all algorithms", fontsize=7.5, color=TEXT, loc="left")
    close.set_title("(b) the box in (a), enlarged", fontsize=7.5, color=TEXT, loc="left")

    _group_legend(fig, [g for g in GROUP_STYLE if g in {groups_of.get(n) for n in points}])
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.5)
    for ax, labels in pending.items():
        _place_labels(ax, labels, steps=[points[n] for n in front])
    _save(fig, stem, crop=None)


def _group_legend(fig, groups_present: list[str]) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=GROUP_STYLE[g][0], marker=GROUP_STYLE[g][1], ls="", markersize=6,
               markeredgecolor=SURFACE, label=GROUP_LABELS[g])
        for g in groups_present
        if g in GROUP_STYLE
    ]
    handles.append(Line2D([], [], color=TEXT_2, ls="--", lw=1, label="Pareto front"))
    fig.legend(
        handles=handles,
        loc="upper right",
        ncol=len(handles),
        frameon=False,
        fontsize=7.5,
        labelcolor=TEXT,
    )


def run_pareto(rows: list[dict], groups: dict[str, list[str]], out: Path) -> list[dict]:
    import matplotlib.pyplot as plt

    groups_of = group_of(groups)
    records = []
    overall = normalised_points(rows)
    if len(overall) >= 2:
        front = pareto_front(overall)
        for name, (x, y) in overall.items():
            records.append({
                "scenario": "all",
                "benchmark": "all",
                "algorithm": name,
                "makespan": x,
                "fidelity": y,
                "on_front": name in front,
                "values": "normalised",
            })
        _draw_overall_pareto(overall, groups_of, out / "pareto")

    scenarios = sorted({r["scenario"] for r in rows})
    benchmarks = sorted({r["benchmark"] for r in rows})
    pending = {}
    fig, axes = plt.subplots(
        len(scenarios),
        len(benchmarks),
        squeeze=False,
        figsize=(3.3 * len(benchmarks), 2.7 * len(scenarios)),
    )
    for (i, scenario), (j, benchmark) in itertools.product(enumerate(scenarios), enumerate(benchmarks)):
        ax = axes[i][j]
        subset = [r for r in rows if r["scenario"] == scenario and r["benchmark"] == benchmark]
        mk, fid = metric_means(subset, "makespan"), metric_means(subset, "average_fidelity")
        points = {a: (mk[a], fid[a]) for a in mk if a in fid}
        if len(points) < 2:
            ax.axis("off")
            continue
        front = _scatter(ax, points, groups_of, pending_labels=pending)
        ax.set_title(f"{scenario} · {benchmark}", fontsize=8, color=TEXT, loc="left")
        if i == len(scenarios) - 1:
            ax.set_xlabel(LABELS["makespan"], fontsize=7.5, color=TEXT)
        if j == 0:
            ax.set_ylabel(LABELS["average_fidelity"], fontsize=7.5, color=TEXT)
        for name, (x, y) in points.items():
            records.append({
                "scenario": scenario,
                "benchmark": benchmark,
                "algorithm": name,
                "makespan": x,
                "fidelity": y,
                "on_front": name in front,
                "values": "mean",
            })
    _group_legend(fig, list(groups))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for labeled_ax, labels in pending.items():
        _place_labels(labeled_ax, labels)
    _save(fig, out / "pareto_panels")
    return records


# Panel titles. schedule_latency is left out: every vary experiment runs several runs at once,
# and runs that share the CPU are not comparable (the latency suite, run one at a time, is a grid)
SENSITIVITY_METRICS = {"makespan": "Makespan", "average_fidelity": "Fidelity", "crosstalk_exposure": "Crosstalk"}
SETTING_NAMES = {  # a varied parameter as the figures name it; others keep their own name
    "crosstalk_factor": "crosstalk factor κ",
    "queue_policy": "queue policy",
    "cut_type": "cut type",
    "cutting_policy": "cutting policy",
    "max_subexperiments": "cut budget",
    "optimization_level": "transpiler level",
}
NO_CHANGE = 0.0005  # smaller relative changes are printed as 0.0%
# Diverging: blue = better than the default setting, red = worse, gray = no change
DIVERGING = ["#1757ac", "#6aabf1", "#efefef", "#eb6263", "#b8282a"]
MIN_SCALE = 0.01  # a panel's colour scale reaches at least this relative change


def _setting_name(parameter: str) -> str:
    """'execution.optimization_level' -> 'transpiler level'."""
    name = parameter.split(".")[-1]
    return SETTING_NAMES.get(name, name)


def _setting_value(value: object) -> str:
    return f"{value:g}" if isinstance(value, float) else str(value)


def _setting_label(setting: str) -> str:
    """'{"execution.optimization_level": 0}' -> 'transpiler level = 0'."""
    return ", ".join(f"{_setting_name(k)} = {_setting_value(v)}" for k, v in json.loads(setting).items())


def _setting_axis(settings: list[str]) -> tuple[list[str], str]:
    """Column labels of a vary experiment's settings and their axis title, joined by '/' when the
    experiment varies several parameters: ['gate/half', 'wire/greedy'], 'cut type / cutting policy'."""
    parsed = [json.loads(s) for s in settings]
    keys = list(parsed[0])
    ticks = ["/".join(_setting_value(p[k]) for k in keys) for p in parsed]
    return ticks, " / ".join(_setting_name(k) for k in keys)


def _sensitivity_panel(ax, change: np.ndarray, better: np.ndarray, cmap, ticks: list[str], rotation: int) -> None:
    """One metric: cells coloured by improvement (blue better, red worse), labelled with the change in percent."""
    from matplotlib.colors import TwoSlopeNorm

    bound = float(np.nanmax(np.abs(better))) if np.isfinite(better).any() else 0.0
    # the scale reaches at least 1%, so a panel of changes like 0.01% stays pale
    bound = max(bound, MIN_SCALE)
    norm = TwoSlopeNorm(0.0, -bound, bound)
    # red for worse, blue for better: the colormap runs blue -> red, so negate
    ax.imshow(np.ma.masked_invalid(-better), cmap=cmap, norm=norm, aspect="auto")
    for (i, j), v in np.ndenumerate(change):
        if np.isfinite(v):
            strong = abs(norm(-better[i, j]) - 0.5) > 0.32
            text = "0.0" if abs(v) < NO_CHANGE else f"{100 * v:+.{0 if abs(v) >= 1 else 1}f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=6.3, color=SURFACE if strong else TEXT)
    ax.set_xticks(range(len(ticks)), ticks, fontsize=6.5, color=TEXT, rotation=rotation)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(ticks)), minor=True)
    ax.set_yticks(np.arange(-0.5, change.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.0)
    ax.tick_params(which="minor", length=0)


def draw_factor_sensitivity(records: list[dict], order: list[str], out: Path) -> list[str]:
    """One heatmap per vary experiment: algorithms x settings, one panel per metric, cell =
    pooled relative change against the default setting, coloured by better (blue) or worse
    (red) and labelled with the signed change in percent. A metric that no algorithm changes gets
    no panel. Laid out in inches, to be printed at its own size."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    written = []
    for experiment in sorted({r["experiment"] for r in records}):
        rows = [r for r in records if r["experiment"] == experiment]
        settings = sorted({r["setting"] for r in rows}, key=lambda s: sorted(json.loads(s).items()))
        algorithms = [a for a in order if any(r["algorithm"] == a for r in rows)]
        metrics = [
            m for m in SENSITIVITY_METRICS
            if any(r["metric"] == m and abs(r["relative_change"]) >= NO_CHANGE for r in rows)
        ]
        if not (settings and algorithms and metrics):
            continue
        lookup = {(r["setting"], r["metric"], r["algorithm"]): r for r in rows}
        ticks, axis_title = _setting_axis(settings)
        panel = max(0.42, 0.34 * len(settings))  # inches
        # values wider than their column ('wire/greedy') stand upright
        rotation = 90 if max(map(len, ticks)) * 3.6 > 72 * panel / len(settings) else 0
        left, right, gap, top = 1.12, 0.04, 0.08, 0.5
        bottom = 0.9 if rotation else 0.36
        width = left + panel * len(metrics) + gap * (len(metrics) - 1) + right
        height = top + 0.14 * len(algorithms) + bottom
        fig, axes = plt.subplots(1, len(metrics), squeeze=False, sharey=True, figsize=(width, height))
        fig.subplots_adjust(left=left / width, right=1 - right / width, bottom=bottom / height, top=1 - top / height,
                            wspace=gap / panel)
        for ax, metric in zip(axes[0], metrics, strict=False):
            change = np.full((len(algorithms), len(settings)), np.nan)
            better = np.full_like(change, np.nan)
            for i, a in enumerate(algorithms):
                for j, s in enumerate(settings):
                    r = lookup.get((s, metric, a))
                    if r and np.isfinite(r["relative_change"]):
                        change[i, j], better[i, j] = r["relative_change"], r["improvement"]
            _sensitivity_panel(ax, change, better, cmap, ticks, rotation)
            ax.set_title(SENSITIVITY_METRICS[metric], fontsize=7, color=TEXT)
        axes[0][0].set_yticks(range(len(algorithms)), algorithms, fontsize=6.8, color=TEXT)
        fig.text((left + (width - right - left) / 2) / width, 0.05 / height, axis_title, fontsize=6.8, color=TEXT,
                 ha="center", va="bottom")
        # Non-breaking spaces: the title may wrap before "=", never around it.
        title = f"Change (%) from {_setting_label(rows[0]['default'])}".replace(" = ", "\u00a0=\u00a0")
        fig.text(0.04 / width, 1 - 0.04 / height, textwrap.fill(title, int(width * 17)), fontsize=7.2, color=TEXT,
                 ha="left", va="top", linespacing=1.1)
        stem = out / f"factor_sensitivity_{experiment}"
        _save(fig, stem, crop=None)
        written.append(stem.name)
    return written


def run_scaling(rows: list[dict], order: list[str], out: Path, figures: bool = True) -> tuple[list[dict], list[dict]]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

    records, slopes = compute_scaling_stats(rows, order)
    if not figures:
        return records, slopes

    cmap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    machine_sets = by_size(records)
    machines = {r["machine_set"]: r["machines"] for r in records}
    # two sets of the same size need their names to be told apart
    distinct = len(set(machines.values())) == len(machines)
    titles = {s: f"{m} machines" if distinct else f"{m} machines ({s})" for s, m in machines.items()}
    sizes = sorted({r["num_jobs"] for r in records})
    algorithms = [a for a in order if any(r["algorithm"] == a for r in records)]
    lookup = {(r["machine_set"], r["num_jobs"], r["algorithm"]): r for r in records}

    for metric in SCALING_METRICS:
        values = np.array([r[f"{metric}_median"] for r in records], dtype=float)
        finite = values[np.isfinite(values)]
        if not len(finite):
            continue
        log = metric != "cluster_qubit_utilization" and finite.min() > 0
        norm = (
            LogNorm(finite.min(), finite.max())
            if log and finite.max() > finite.min()
            else Normalize(finite.min(), finite.max())
        )
        # printed at about its own size across a page
        fig, axes = plt.subplots(
            1,
            len(machine_sets),
            squeeze=False,
            sharey=True,
            figsize=(1.1 + 0.3 * len(sizes) * len(machine_sets), 0.7 + 0.14 * len(algorithms)),
        )
        for ax, machine_set in zip(axes[0], machine_sets, strict=False):
            grid = np.array(
                [[lookup.get((machine_set, n, a), {}).get(f"{metric}_median", np.nan) for n in sizes] for a in algorithms],
                dtype=float,
            )
            ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, norm=norm, aspect="auto")
            for (i, j), v in np.ndenumerate(grid):
                if np.isfinite(v):
                    ax.text(
                        j,
                        i,
                        _fmt(v),
                        ha="center",
                        va="center",
                        fontsize=6.0,
                        color=SURFACE if norm(v) > 0.55 else TEXT,
                    )
            ax.set_xticks(range(len(sizes)), [str(n) for n in sizes], fontsize=6.8, color=TEXT)
            ax.set_yticks(range(len(algorithms)), algorithms, fontsize=6.8, color=TEXT)
            ax.set_xlabel("number of jobs n", fontsize=6.8, color=TEXT)
            ax.set_title(titles[machine_set], fontsize=7.2, color=TEXT, loc="left")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks(np.arange(-0.5, len(sizes)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(algorithms)), minor=True)
            ax.grid(which="minor", color=SURFACE, linewidth=1.0)
            ax.tick_params(which="minor", length=0)
        fig.suptitle(f"{LABELS[metric]}, median over seeds", fontsize=7.5, color=TEXT, x=0.01, ha="left")
        fig.tight_layout()
        _save(fig, out / f"scaling_{metric}")
    return records, slopes


def _family(algorithm: str) -> str:
    """The key of FAMILY_STYLE for an algorithm, from the package that holds its module."""
    from qsched.algorithms import ALGORITHM_MODULES

    package = ALGORITHM_MODULES[algorithm].split(".")[-2]
    if package == "optimizers":
        return "metaheuristics" if algorithm in METAHEURISTICS else "exact optimizers"
    return "learned" if package == "learned" else "heuristics and policies"


def _spread(positions: list[float], gap: float) -> list[float]:
    """The ascending positions, moved as little as needed to be at least `gap` apart."""
    blocks: list[list[float]] = []  # each: the wanted places of the labels stacked at `gap`
    for wanted in positions:
        blocks.append([wanted])
        while len(blocks) > 1 and _block_start(blocks[-2], gap) + gap * len(blocks[-2]) > _block_start(blocks[-1], gap):
            blocks[-2:] = [blocks[-2] + blocks[-1]]
    return [_block_start(block, gap) + gap * i for block in blocks for i in range(len(block))]


def _block_start(block: list[float], gap: float) -> float:
    return float(np.mean([wanted - gap * i for i, wanted in enumerate(block)]))


def draw_decision_time(records: list[dict], order: list[str], out: Path) -> None:
    """Median scheduling latency against the number of jobs, log-log, one line per algorithm.

    `records` are run_scaling's, of one machine set and of runs made one at a time.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    lines = {a: sorted((r["num_jobs"], r["schedule_latency_median"]) for r in records if r["algorithm"] == a) for a in order}
    lines = {a: points for a, points in lines.items() if points}
    sizes = sorted({r["num_jobs"] for r in records})

    fig, ax = plt.subplots(figsize=(3.5, 3.9))
    for algorithm, points in lines.items():
        family = _family(algorithm)
        color, marker = FAMILY_STYLE[family]
        ax.plot(*zip(*points, strict=True), color=color, marker=marker, markersize=3, linewidth=0.8 if marker is None else 1.3,
                zorder=2 if marker is None else 3)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sizes, [str(n) for n in sizes])
    ax.set_xlabel("number of jobs n", fontsize=7, color=TEXT)
    ax.set_ylabel(f"{LABELS['schedule_latency']}, median over seeds", fontsize=7, color=TEXT)
    _style_axes(ax, "y")
    ax.tick_params(labelsize=6.5)
    ax.minorticks_off()

    named = [a for a in lines if FAMILY_STYLE[_family(a)][1] or a in LABELLED_HEURISTICS]
    named.sort(key=lambda a: lines[a][-1][1])
    ends = [math.log10(lines[a][-1][1]) for a in named]
    low, high = (math.log10(v) for v in ax.get_ylim())
    for algorithm, end, place in zip(named, ends, _spread(ends, (high - low) * 0.031), strict=True):
        ax.annotate(
            algorithm, (sizes[-1], 10**end), xytext=(1.09, (place - low) / (high - low)), textcoords="axes fraction",
            fontsize=6, color=TEXT, va="center", annotation_clip=False,
            arrowprops={"arrowstyle": "-", "color": LEADER_LINE, "linewidth": 0.5, "shrinkA": 0, "shrinkB": 3, "relpos": (0, 0.5)},
        )
    handles = [Line2D([], [], color=c, marker=m, markersize=3.5, linewidth=1.3, label=f) for f, (c, m) in FAMILY_STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=6.5, frameon=False, labelcolor=TEXT)
    fig.subplots_adjust(left=0.14, right=0.72, top=0.98, bottom=0.2)
    _save(fig, out / "decision_time", crop=None)


def _short(job_id: str) -> str:
    label = job_id.removeprefix("job")
    return label.replace("_sub_", "").replace("_shot", "s")


def _draw_schedule(ax, batches: list[dict], machines: list[str], inches_per_second: float) -> None:
    """One algorithm's schedule: a row per machine, a bar per batch, labelled with its jobs where they fit
    (on one line, else one job per line)."""
    character, line = 0.047, 0.09  # inches one character and one line of the labels take
    for batch in batches:
        row, start = machines.index(batch["machine_name"]), batch["start_time"]
        width, jobs = batch["end_time"] - start, [_short(j) for j in batch["job_ids"]]
        cut = any("_sub_" in j for j in batch["job_ids"])
        ax.barh(row, width, left=start, height=GANTT_BAR, color=CUT_JOB if cut else WHOLE_JOB, edgecolor=SURFACE, linewidth=1.0)
        room = width * inches_per_second - 0.03
        label = ",".join(jobs)
        if len(label) * character > room and len(jobs) * line <= GANTT_ROW * GANTT_BAR:
            label = "\n".join(jobs)
        if max(map(len, label.split("\n"))) * character <= room:
            ax.text(start + width / 2, row, label, ha="center", va="center", fontsize=6.3, linespacing=0.95, color=SURFACE)
    ax.set_yticks(range(len(machines)), [m.replace("fake_", "") for m in machines], fontsize=6.8, color=TEXT)
    ax.set_ylim(len(machines) - 0.5, -0.5)
    _style_axes(ax, grid_axis="x")


def run_gantt(
    all_rows: list[dict], main: list[str], settings: dict, json_dirs: list[Path], out: Path
) -> str | None:
    """Draw one workload for a few algorithms from their JSON results, each in the first of json_dirs that has it."""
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
    chosen = {
        r["algorithm"]: r
        for r in rows
        if r["scenario"] == scenario and r["benchmark"] == benchmark and int(r["seed"]) == seed
    }
    algorithms = [a for a in settings["algorithms"] if a in chosen]
    results = {}
    for a in algorithms:
        name = f"{chosen[a]['run_key']}.json"
        path = next((folder / name for folder in json_dirs if (folder / name).is_file()), None)
        if path:
            results[a] = json.loads(path.read_text(encoding="utf-8"))["execution_summary"]
    if not results:
        return None

    machines = sorted({b["machine_name"] for s in results.values() for b in s["batches"]})
    horizon = max(b["end_time"] for s in results.values() for b in s["batches"])
    # laid out in inches, two algorithms a row, to be printed at its own size across a page
    columns, panel, left, right, gap, top, title, bottom = 2, 3.05, 0.5, 0.05, 0.6, 0.27, 0.2, 0.36
    lines = math.ceil(len(results) / columns)
    room = GANTT_ROW * len(machines)
    width, height = left + columns * panel + gap + right, top + lines * (title + room) + (lines - 1) * 0.12 + bottom
    fig = plt.figure(figsize=(width, height))
    for i, (algorithm, summary) in enumerate(results.items()):
        line, column = divmod(i, columns)
        x, y = left + column * (panel + gap), top + title + line * (title + room + 0.12)
        ax = fig.add_axes((x / width, 1 - (y + room) / height, panel / width, room / height), xlim=(0, horizon * 1.01))
        _draw_schedule(ax, summary["batches"], machines, panel / (horizon * 1.01))
        ax.set_title(f"{algorithm} (makespan {summary['makespan']:.2f} s)", fontsize=7.5, color=TEXT, loc="left", pad=3)
        if i + columns < len(results):  # another panel below it shows the time axis
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Virtual time (s)", fontsize=7.2, color=TEXT, labelpad=2)
    fig.legend(
        handles=[Patch(color=WHOLE_JOB, label="batch of whole jobs"),
                 Patch(color=CUT_JOB, label="batch with a subcircuit of a cut job")],
        loc="upper left", bbox_to_anchor=(left / width, 1.0), ncol=2, frameon=False, fontsize=7, labelcolor=TEXT,
        borderaxespad=0.2,
    )
    _save(fig, out / "gantt", crop=None)
    return f"{main[0]} {scenario} {benchmark} seed {seed}: {', '.join(results)}"

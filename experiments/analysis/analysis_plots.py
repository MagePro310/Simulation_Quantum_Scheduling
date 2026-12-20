"""Figure generation helpers for experiment analysis."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
from analysis_stats import (
    SCALING_METRICS,
    cliques,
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
GROUP_STYLE = {
    "ours": ("#257de0", "o"),
    "offline_native": ("#f47230", "s"),
    "online_adapted": ("#00b894", "^"),
    "baseline_policies": ("#8c8c8c", "D"),
}
OTHER_STYLE = ("#666666", "D")
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
WHOLE_JOB, CUT_JOB = "#257de0", "#f47230"
_OFFSETS = [(4, 3), (4, -9), (-4, 3), (-4, -9), (0, 6), (0, -12), (8, 9), (8, -15), (-8, 9), (-8, -15)]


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


def draw_cd(names: list[str], ranks: np.ndarray, cd: float, title: str, path: Path) -> None:
    import matplotlib.pyplot as plt

    k = len(names)
    order = np.argsort(ranks)
    spans = cliques(ranks, cd)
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
            ax.text(
                end - 0.01 if side == "left" else end + 0.01,
                y,
                label,
                ha="right" if side == "left" else "left",
                va="center",
                fontsize=7.5,
                color=TEXT,
            )
    ax.set_title(title, fontsize=8.5, color=TEXT, loc="left")
    _save(fig, path)


def _place_labels(ax, labels: list[tuple[str, float, float, str]]) -> None:
    """Direct labels next to their points, each at the first non-overlapping offset."""
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = [ax.transData.transform((x, y)) for _, x, y, _ in labels]
    taken = [(px - 4, py - 4, px + 4, py + 4) for px, py in points]

    def overlaps(box) -> bool:
        return any(box.x0 < b[2] and box.x1 > b[0] and box.y0 < b[3] and box.y1 > b[1] for b in taken)

    for (name, x, y, color), _ in sorted(zip(labels, points, strict=False), key=lambda item: -item[1][1]):
        text = None
        for dx, dy in _OFFSETS:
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
            )
            box = text.get_window_extent(renderer)
            if not overlaps(box):
                break
        taken.append((box.x0, box.y0, box.x1, box.y1))


def _scatter(ax, points, groups_of, label_all: bool, pending_labels: dict) -> list[str]:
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
            alpha=1 if name in front else 0.75,
        )
    _style_axes(ax)
    ax.margins(x=0.08, y=0.08)
    pending_labels[ax] = [
        (name, x, y, TEXT if name in front else TEXT_2)
        for name, (x, y) in points.items()
        if label_all or name in front
    ]
    return front


def _group_legend(fig, groups_present: list[str]) -> None:
    from matplotlib.lines import Line2D

    handles = [
        Line2D([], [], color=GROUP_STYLE[g][0], marker=GROUP_STYLE[g][1], ls="", markersize=6,
               markeredgecolor=SURFACE, label=g)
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
        pending: dict = {}
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        front = _scatter(ax, overall, groups_of, label_all=True, pending_labels=pending)
        ax.set_xlabel("Makespan / best makespan of the workload (geometric mean)", fontsize=8, color=TEXT)
        ax.set_ylabel("Fidelity / best fidelity of the workload (mean)", fontsize=8, color=TEXT)
        _group_legend(fig, list(groups))
        fig.subplots_adjust(top=0.9)
        for labeled_ax, labels in pending.items():
            _place_labels(labeled_ax, labels)
        _save(fig, out / "pareto_overall")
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
        front = _scatter(ax, points, groups_of, label_all=False, pending_labels=pending)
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


SENSITIVITY_METRICS = ["makespan", "average_fidelity", "crosstalk_exposure", "schedule_latency"]
# Diverging: blue = better than the default setting, red = worse, gray = no change
DIVERGING = ["#1757ac", "#6aabf1", "#efefef", "#eb6263", "#b8282a"]


def _setting_label(setting: str) -> str:
    """'{"execution.optimization_level": 0}' -> 'optimization_level=0'."""
    return ", ".join(f"{k.split('.')[-1]}={v}" for k, v in json.loads(setting).items())


def draw_factor_sensitivity(records: list[dict], order: list[str], out: Path) -> list[str]:
    """One heatmap per vary experiment: algorithms x settings, one panel per metric, cell =
    pooled relative change against the default setting, coloured by better (blue) or worse
    (red) and labelled with the signed change in percent."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list("diverging", DIVERGING)
    written = []
    for experiment in sorted({r["experiment"] for r in records}):
        rows = [r for r in records if r["experiment"] == experiment]
        settings = sorted({r["setting"] for r in rows}, key=lambda s: sorted(json.loads(s).items()))
        algorithms = [a for a in order if any(r["algorithm"] == a for r in rows)]
        metrics = [m for m in SENSITIVITY_METRICS if any(r["metric"] == m for r in rows)]
        if not (settings and algorithms and metrics):
            continue
        lookup = {(r["setting"], r["metric"], r["algorithm"]): r for r in rows}
        fig, axes = plt.subplots(
            1,
            len(metrics),
            squeeze=False,
            sharey=True,
            figsize=(1.4 + 0.75 * len(settings) * len(metrics), 0.8 + 0.22 * len(algorithms)),
        )
        for ax, metric in zip(axes[0], metrics, strict=False):
            change = np.full((len(algorithms), len(settings)), np.nan)
            better = np.full_like(change, np.nan)
            for i, a in enumerate(algorithms):
                for j, s in enumerate(settings):
                    r = lookup.get((s, metric, a))
                    if r and np.isfinite(r["relative_change"]):
                        change[i, j], better[i, j] = r["relative_change"], r["improvement"]
            bound = float(np.nanmax(np.abs(better))) if np.isfinite(better).any() else 0.0
            norm = TwoSlopeNorm(0.0, -max(bound, 1e-9), max(bound, 1e-9))
            # red for worse, blue for better: the colormap runs blue -> red, so negate
            ax.imshow(np.ma.masked_invalid(-better), cmap=cmap, norm=norm, aspect="auto")
            for (i, j), v in np.ndenumerate(change):
                if np.isfinite(v):
                    strong = abs(norm(-better[i, j]) - 0.5) > 0.32
                    ax.text(j, i, f"{100 * v:+.1f}", ha="center", va="center", fontsize=5.6,
                            color=SURFACE if strong else TEXT)
            ax.set_xticks(range(len(settings)), [_setting_label(s).split("=")[-1] for s in settings],
                          fontsize=7, color=TEXT)
            ax.set_yticks(range(len(algorithms)), algorithms, fontsize=7, color=TEXT)
            ax.set_xlabel(_setting_label(settings[0]).split("=")[0], fontsize=7, color=TEXT_2)
            ax.set_title(LABELS[metric], fontsize=7.5, color=TEXT, loc="left")
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xticks(np.arange(-0.5, len(settings)), minor=True)
            ax.set_yticks(np.arange(-0.5, len(algorithms)), minor=True)
            ax.grid(which="minor", color=SURFACE, linewidth=1.5)
            ax.tick_params(which="minor", length=0)
        default = _setting_label(rows[0]["default"])
        fig.suptitle(
            f"{experiment}: change against {default}, % of the default mean (blue better, red worse)",
            fontsize=8.5, color=TEXT, x=0.01, ha="left",
        )
        fig.tight_layout()
        stem = out / f"factor_sensitivity_{experiment}"
        _save(fig, stem)
        written.append(stem.name)
    return written


def run_scaling(rows: list[dict], order: list[str], out: Path, figures: bool = True) -> tuple[list[dict], list[dict]]:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

    records, slopes = compute_scaling_stats(rows, order)
    if not figures:
        return records, slopes

    cmap = LinearSegmentedColormap.from_list("sequential", SEQUENTIAL)
    machine_sets = sorted({r["machine_set"] for r in records}, key=lambda m: (len(m), m))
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
        fig, axes = plt.subplots(
            1,
            len(machine_sets),
            squeeze=False,
            sharey=True,
            figsize=(1.0 + 0.55 * len(sizes) * len(machine_sets), 0.6 + 0.24 * len(algorithms)),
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
                        fontsize=5.8,
                        color=SURFACE if norm(v) > 0.55 else TEXT,
                    )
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


def _short(job_id: str) -> str:
    label = job_id.removeprefix("job")
    return label.replace("_sub_", "").replace("_shot", "s")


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
    fig, axes = plt.subplots(
        len(results),
        1,
        sharex=True,
        squeeze=False,
        figsize=(7.0, 0.5 + (0.28 * len(machines) + 0.35) * len(results)),
    )
    for ax, (algorithm, summary) in zip(axes[:, 0], results.items(), strict=False):
        for batch in summary["batches"]:
            row = machines.index(batch["machine_name"])
            cut = any("_sub_" in j for j in batch["job_ids"])
            width = batch["end_time"] - batch["start_time"]
            ax.barh(
                row,
                width,
                left=batch["start_time"],
                height=0.7,
                color=CUT_JOB if cut else WHOLE_JOB,
                edgecolor=SURFACE,
                linewidth=1.0,
            )
            label = ",".join(_short(j) for j in batch["job_ids"])
            if width / horizon > 0.012 * max(len(label), 2):
                ax.text(
                    batch["start_time"] + width / 2,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color=SURFACE,
                )
        ax.set_yticks(range(len(machines)), [m.replace("fake_", "") for m in machines], fontsize=6.5, color=TEXT)
        ax.invert_yaxis()
        ax.set_title(f"{algorithm}  (makespan {summary['makespan']:.2f} s)", fontsize=7.5, color=TEXT, loc="left")
        _style_axes(ax, grid_axis="x")
    axes[-1, 0].set_xlabel("Virtual time (s)", fontsize=7.5, color=TEXT)
    fig.legend(
        handles=[Patch(color=WHOLE_JOB, label="whole jobs"), Patch(color=CUT_JOB, label="contains a cut subcircuit")],
        loc="upper left",
        bbox_to_anchor=(0.01, 1.0),
        ncol=2,
        frameon=False,
        fontsize=7,
        labelcolor=TEXT,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out / "gantt")
    return f"{main[0]} {scenario} {benchmark} seed {seed}: {', '.join(results)}"

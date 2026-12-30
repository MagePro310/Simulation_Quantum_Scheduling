#!/usr/bin/env python3
"""Which algorithm is good at what, and why: the cases of analysis.yaml.

A case differs from its reference case in a single characteristic, so the change between the
two is the effect of that characteristic. Writes to <csv dir>/strengths/:

    strengths.csv      per metric, case and algorithm: average rank over the seeds (1 = best),
                       mean, gap to the best algorithm of each workload, rank shift against the
                       reference case (< 0: better here than there), whether it is in the
                       top group, and its timed-out and incomplete runs
    mechanisms.csv     per case and algorithm: what the schedule did (jobs per batch, cutting
                       overhead, ...; mechanisms.py) and its change against the reference case
    predictions.csv    analysis.yaml's predictions, tested, with a verdict each
    composite.csv      each algorithm's rank over the composite cells: mean, best and worst
    validation.csv     the rankings of the composite cells against those the cases predict
    variation.csv      how much the ranking moves between the composite scenarios and circuit families
    moderators.csv     gain against RoundRobin regressed on features of the workload (exploratory)
    strengths.md       all of it to read
    strengths.pdf|png  heatmap of average ranks, algorithms x cases
    decision_ranks.pdf|png  heatmap of the decisions' mean ranks, cases of part A x decisions, with
                       each case's leader (a figure of the paper)

Top group: the algorithm with the best average rank and every algorithm it does not beat
significantly (Wilcoxon signed-rank on the within-workload ranks, Holm over the algorithms of
the case). With few seeds the test cannot separate anyone and the group is large: read the
ranks as trends then. A run that timed out or lost jobs ranks last (summarize.py); the
report lists the timeouts, since they tell how slow the simulation is, not how good the schedule.

    python experiments/analysis/strengths.py experiments/results/full/runs.csv
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from analysis_plots import LABELS, SEQUENTIAL, SURFACE, TEXT, TEXT_2, _save
from analysis_stats import algorithm_order, build_metric_table, holm, wilcoxon_pair
from generalise import cross_predictions, moderators, rank_variation
from mechanisms import QUANTITIES, Index, case_mechanisms, cell_of, index_rows, predictions
from scipy import stats
from summarize import METRICS, groups_of, load, load_study, write_csv

# schedule_latency is left to summarize.py: with parallel workers it is not comparable
REPORTED = ("makespan", "average_fidelity", "average_turnaround_time", "crosstalk_exposure", "total_cutting_overhead")
HEADLINE = ("makespan", "average_fidelity")  # the report and the heatmap
LEADERS = 3  # algorithms named per case
EXTREMES = 3  # strong and weak cases named per algorithm
BEHAVIOUR_CASES = ("narrow", "large", "many_jobs", "oversized")  # where packing and cutting are possible
RATIOS = ("makespan", "busiest_batches", "load_imbalance", "batch_shots", "used_error", "gates_per_job", "cutting_overhead")
MIN_SHIFT = 2.0  # rank places against the reference case worth reporting for one algorithm
# decision_ranks.pdf: the cases of part A, grouped by what they change (nothing, widths, jobs, machines, circuits)
DECISION_CASES = (
    ("base",),
    ("narrow", "wide", "oversized"),
    ("few_jobs", "many_jobs"),
    ("uneven_quality", "uneven_sizes", "large", "large_good", "uneven_speed"),
    ("circuit_chain", "circuit_dense", "circuit_deep", "circuit_very_deep"),
)
DECISION_LABELS = {"pack": "Pack", "balance": "Balance", "select": "Select", "split": "Split"}
DECISION_PANELS = {"makespan": r"Makespan $C_{\max}$", "average_fidelity": r"Fidelity $\overline{F}$"}


def rows_of(case: dict, index: Index, study: dict) -> list[dict]:
    """The runs of one case, each once."""
    return [row for by_seed in cell_of(case, index, study).values() for row in by_seed.values()]


def top_group(block_ranks: np.ndarray, alpha: float) -> np.ndarray:
    """Mask of the best-ranked algorithm and those it does not beat significantly."""
    mask = np.ones(block_ranks.shape[1], dtype=bool)
    if len(block_ranks) < 2:
        return mask
    best = int(np.argmin(block_ranks.mean(axis=0)))
    others = [j for j in range(block_ranks.shape[1]) if j != best]
    p_values = holm([wilcoxon_pair(block_ranks[:, best], block_ranks[:, j], True)["p"] for j in others])
    mask[others] = np.array(p_values) >= alpha
    return mask


def gap_to_best(table: np.ndarray, lower_is_better: bool) -> list[float | str]:
    """Each algorithm's mean relative distance to the best value of each workload (0 = always best)."""
    finite = np.where(np.isfinite(table), table, np.nan)
    finite = finite[np.isfinite(finite).any(axis=1)]
    if not len(finite):
        return [""] * table.shape[1]
    best = (np.nanmin if lower_is_better else np.nanmax)(finite, axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        gaps = np.where(finite == best, 0.0, np.abs(finite - best) / np.abs(best))
    return [float(np.mean(c[np.isfinite(c)])) if np.isfinite(c).any() else "" for c in gaps.T]


def _case_records(rows: list[dict], order: list[str], metric: str, alpha: float) -> list[dict]:
    """One record per algorithm for one case and metric."""
    algorithms = [a for a in order if any(r["algorithm"] == a for r in rows)]
    table = build_metric_table(rows, algorithms, metric, for_ranking=True)
    if not len(table) or len(algorithms) < 2:
        return []
    lower = METRICS[metric]
    block_ranks = stats.rankdata(table if lower else -table, axis=1)
    top, gaps = top_group(block_ranks, alpha), gap_to_best(table, lower)
    records = []
    for j, algorithm in enumerate(algorithms):
        values = table[:, j][np.isfinite(table[:, j])]
        mine = [r for r in rows if r["algorithm"] == algorithm]
        records.append({
            "metric": metric,
            "algorithm": algorithm,
            "seeds": len(table),
            "rank": float(block_ranks[:, j].mean()),
            "mean": float(values.mean()) if len(values) else "",
            "gap_to_best": gaps[j],
            "top_group": bool(top[j]),
            "timed_out_runs": sum(bool(r["timed_out"]) for r in mine),
            "incomplete_runs": sum(bool(r["incomplete"]) for r in mine),
        })
    return records


def strengths(index: Index, order: list[str], cases: list[dict], study: dict, alpha: float) -> list[dict]:
    """Every case x metric x algorithm, with the rank shift against the reference case."""
    records = []
    for case in cases:
        members = rows_of(case, index, study)
        for metric in REPORTED:
            records += [
                {"case": case["name"], "reference": case.get("reference", ""), **r}
                for r in _case_records(members, order, metric, alpha)
            ]
    ranks = {(r["case"], r["metric"], r["algorithm"]): r["rank"] for r in records}
    for record in records:
        before = ranks.get((record["reference"], record["metric"], record["algorithm"]))
        record["rank_shift"] = record["rank"] - before if before is not None else ""
    return records


def composite_cells(study: dict, index: Index) -> list[dict]:
    """The composite scenarios with every circuit family run on them, written like cases."""
    return [
        {"name": f"{scenario}/{benchmark}", "scenario": scenario, "benchmark": benchmark}
        for scenario in study.get("composites") or {}
        for benchmark in sorted({b for s, b, factors in index if s == scenario and factors == "{}"})
    ]


def composite_ranks(records: list[dict]) -> list[dict]:
    """Per metric and algorithm: its rank over the composite cells, each weighted alike.

    Best and worst cell tell whether the mean stands for the cells or hides a reversal.
    """
    out = []
    for metric in REPORTED:
        for algorithm in dict.fromkeys(r["algorithm"] for r in records):
            mine = [r for r in records if (r["metric"], r["algorithm"]) == (metric, algorithm)]
            if mine:
                best, worst = min(mine, key=lambda r: r["rank"]), max(mine, key=lambda r: r["rank"])
                out.append({
                    "metric": metric, "algorithm": algorithm, "cells": len(mine),
                    "mean_rank": float(np.mean([r["rank"] for r in mine])),
                    "sd_over_cells": float(np.std([r["rank"] for r in mine])),
                    "best_rank": best["rank"], "best_cell": best["case"],
                    "worst_rank": worst["rank"], "worst_cell": worst["case"],
                    "cells_in_top_group": sum(r["top_group"] for r in mine),
                })
    return sorted(out, key=lambda r: (REPORTED.index(r["metric"]), r["mean_rank"]))


def _leaders(records: list[dict]) -> str:
    if not records:
        return "-"
    ranked = sorted(records, key=lambda r: r["rank"])
    names = ", ".join(f"{r['algorithm']} ({r['rank']:.1f})" for r in ranked[:LEADERS])
    return f"{names}; top group {sum(r['top_group'] for r in ranked)} of {len(ranked)}"


def _good_at_both(by_metric: dict[str, list[dict]]) -> str:
    """Algorithms ranked in the best third on every headline metric."""
    thirds = []
    for metric in HEADLINE:
        ranked = sorted(by_metric[metric], key=lambda r: r["rank"])
        thirds.append([r["algorithm"] for r in ranked[: max(1, len(ranked) // 3)]])
    return ", ".join(a for a in thirds[0] if a in thirds[1]) or "none"


def _shifts(records: list[dict], sign: int) -> str:
    """The cases that move an algorithm most, sign -1 for up the ranking and +1 for down."""
    moved = [r for r in records if r["rank_shift"] != "" and sign * r["rank_shift"] >= MIN_SHIFT]
    moved.sort(key=lambda r: -sign * r["rank_shift"])
    return ", ".join(f"{r['case']} ({r['rank_shift']:+.1f})" for r in moved[:EXTREMES]) or "-"


def _leader_lines(records: list[dict], cases: list[dict]) -> list[str]:
    lines = [
        "## Leaders of each case", "",
        "| Case | Against | Question | Makespan | Fidelity | Best third on both |",
        "|---|---|---|---|---|---|",
    ]
    for case in cases:
        by_metric = {m: [r for r in records if r["case"] == case["name"] and r["metric"] == m] for m in HEADLINE}
        lines.append(
            f"| {case['name']} | {case.get('reference', '-')} | {case.get('question', '')} | "
            f"{_leaders(by_metric[HEADLINE[0]])} | {_leaders(by_metric[HEADLINE[1]])} | {_good_at_both(by_metric)} |"
        )
    return lines


def _decision_means(records: list[dict], case: str, metric: str, decisions: dict[str, list[str]]) -> dict[str, float]:
    """Mean rank of the algorithms of each decision; a decision none of them ran for is left out."""
    ranks = {r["algorithm"]: r["rank"] for r in records if (r["case"], r["metric"]) == (case, metric)}
    values = {d: [ranks[a] for a in members if a in ranks] for d, members in decisions.items()}
    return {d: float(np.mean(v)) for d, v in values.items() if v}


def decision_ranks(records: list[dict], decisions: dict[str, list[str]]) -> list[dict]:
    """The rows of decision_ranks.pdf, one per case and headline metric: the decisions' mean ranks, the
    leaders (every algorithm whose rank prints like the best one) and the size of the top group."""
    rows = []
    for group, names in enumerate(DECISION_CASES):
        for case in names:
            for metric in HEADLINE:
                mine = [r for r in records if (r["case"], r["metric"]) == (case, metric)]
                means = _decision_means(records, case, metric, decisions)
                if means:
                    best = min(r["rank"] for r in mine)
                    rows.append({
                        "group": group, "case": case, "metric": metric,
                        "ranks": means,
                        "leaders": [r["algorithm"] for r in mine if f"{r['rank']:.1f}" == f"{best:.1f}"],
                        "leader_rank": best, "top_group": sum(r["top_group"] for r in mine),
                    })
    return rows


def _decision_lines(records: list[dict], cases: list[dict], decisions: dict[str, list[str]], metric: str) -> list[str]:
    lines = [
        f"## Decisions: {LABELS[metric]}", "",
        "Mean rank of the algorithms that mainly pack, balance the load, select a machine or split circuits.", "",
        "| Case | " + " | ".join(decisions) + " |",
        "|---" * (len(decisions) + 1) + "|",
    ]
    for case in cases:
        means = _decision_means(records, case["name"], metric, decisions)
        cells = [f"{means[d]:.1f}" if d in means else "-" for d in decisions]
        lines.append(f"| {case['name']} | " + " | ".join(cells) + " |")
    return lines


def _prediction_lines(tested: list[dict]) -> list[str]:
    counts = ", ".join(f"{v} {n}" for v, n in Counter(r["verdict"] for r in tested).most_common())
    lines = [
        "## Predictions made before the runs", "",
        f"{len(tested)} predictions: {counts}. *Confirmed* needs the outcome and its mechanism to change as "
        "predicted (Wilcoxon signed-rank over the seeds, Holm over all tests); `same` is a change too small to matter.", "",
        "| Case | Against | Who | Outcome | Expected | Change | Through | Expected | Change | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    return lines + [
        f"| {r['case']} | {r['reference']} | {r['who']} | {QUANTITIES[r['metric']].label} | {r['expected']} | "
        f"{_change(r['change'], r['metric'])} | {QUANTITIES[r['through']].label} | {r['through_expected']} | "
        f"{_change(r['through_change'], r['through'])} | **{r['verdict']}** |"
        for r in tested
    ]


def _change(value: float, quantity: str) -> str:
    """A ratio for what is compared as a ratio, else a difference."""
    return f"{value:+.1%}" if quantity in RATIOS else f"{value:+.3f}"


def _behaviour_lines(behaviour: list[dict], decisions: dict[str, list[str]]) -> list[str]:
    """What each algorithm really does where packing and cutting are possible: checks `decisions`."""
    shown = [c for c in BEHAVIOUR_CASES if any(r["case"] == c for r in behaviour)]
    found = {(r["case"], r["algorithm"]): r for r in behaviour}
    lines = [
        "## What the algorithms do", "",
        "Jobs per batch / cutting overhead. An algorithm listed under `balance` or `select` should run one job at a time.", "",
        "| Decision | Algorithm | " + " | ".join(shown) + " |",
        "|---" * (len(shown) + 2) + "|",
    ]
    for decision, algorithms in decisions.items():
        for a in algorithms:
            values = [found.get((c, a)) for c in shown]
            cells = [f"{v['jobs_per_batch']:.2f} / {v['cutting_overhead']:.0f}" if v and v["jobs_per_batch"] != "" else "-" for v in values]
            lines.append(f"| {decision} | {a} | " + " | ".join(cells) + " |")
    return lines


def _composite_lines(ranks: list[dict], validation: list[dict]) -> list[str]:
    lines = ["## The composite scenarios", ""]
    for metric in HEADLINE:
        lines += [
            f"**{LABELS[metric]}**, mean rank over the cells (each weighted alike):", "",
            "| Algorithm | Mean rank | Best cell | Worst cell | In the top group |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['algorithm']} | {r['mean_rank']:.1f} | {r['best_cell']} ({r['best_rank']:.1f}) | "
            f"{r['worst_cell']} ({r['worst_rank']:.1f}) | {r['cells_in_top_group']} of {r['cells']} |"
            for r in ranks if r["metric"] == metric
        ]
        lines.append("")
    lines += [
        "**Do the cases predict these rankings?** Kendall tau between the ranking of a cell and the mean "
        "ranking of its component cases; in brackets with the first component alone.", "",
        "| Scenario | Circuits | Components | Makespan | Fidelity |", "|---|---|---|---|---|",
    ]
    taus = {(v["scenario"], v["benchmark"], v["metric"]): v for v in validation}
    for scenario, benchmark in dict.fromkeys((v["scenario"], v["benchmark"]) for v in validation):
        pair = [taus.get((scenario, benchmark, m)) for m in HEADLINE]
        cells = [f"{v['kendall_tau']:.2f} ({v['tau_first_only']:.2f})" if v else "-" for v in pair]
        components = next(v["components"] for v in pair if v)
        lines.append(f"| {scenario} | {benchmark} | {components} | " + " | ".join(cells) + " |")
    return lines


def _algorithm_lines(records: list[dict], order: list[str], metric: str) -> list[str]:
    lines = [
        f"## Strong and weak cases: {LABELS[metric]}", "",
        f"Rank places gained (-) or lost (+) against the reference case, {MIN_SHIFT:g} or more.", "",
        "| Algorithm | Mean rank over the cases | Gains with | Loses with |",
        "|---|---|---|---|",
    ]
    by_algorithm = {a: [r for r in records if r["algorithm"] == a and r["metric"] == metric] for a in order}
    mean_rank = {a: float(np.mean([r["rank"] for r in mine])) for a, mine in by_algorithm.items() if mine}
    for a in sorted(mean_rank, key=mean_rank.__getitem__):
        lines.append(f"| {a} | {mean_rank[a]:.1f} | {_shifts(by_algorithm[a], -1)} | {_shifts(by_algorithm[a], 1)} |")
    return lines


def _timeout_lines(records: list[dict]) -> list[str]:
    timeouts = [r for r in records if r["metric"] == HEADLINE[0] and r["timed_out_runs"]]
    if not timeouts:
        return ["No run timed out."]
    listed = ", ".join(f"{r['algorithm']} in {r['case']} ({r['timed_out_runs']})" for r in timeouts)
    return [f"**Timed-out runs rank last because the simulation was slow, not the schedule:** {listed}."]


def report(
    records: list[dict], tested: list[dict], behaviour: list[dict], order: list[str], cases: list[dict],
    decisions: dict[str, list[str]], composite: tuple[list[dict], list[dict]] = ([], []),
) -> str:
    """The Markdown report; `composite` is (composite.csv, validation.csv)."""
    seeds = sorted({r["seeds"] for r in records})
    workloads = f"{seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else str(seeds[0])
    present = [c for c in cases if any(r["case"] == c["name"] for r in records)]
    sections = [
        [
            "# Which algorithm is good at what", "",
            f"{len(present)} cases, {workloads} workloads each. Average rank in brackets, 1 = best. "
            "Top group: the leader and the algorithms it does not beat significantly; "
            "when it holds nearly everyone, the ranks are trends, not results.", "",
            *_timeout_lines(records),
        ],
        _prediction_lines(tested) if tested else [],
        _behaviour_lines(behaviour, decisions),
        _leader_lines(records, present),
        *(_decision_lines(records, present, decisions, m) for m in HEADLINE if decisions),
        _composite_lines(*composite) if composite[0] else [],
        *(_algorithm_lines(records, order, m) for m in HEADLINE),
    ]
    return "\n\n".join("\n".join(lines) for lines in sections if lines) + "\n"


def draw_strengths(records: list[dict], order: list[str], cases: list[dict], stem: Path) -> None:
    """Heatmap of average ranks, algorithms x cases, one panel per headline metric (dark = good)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    names = [c["name"] for c in cases if any(r["case"] == c["name"] for r in records)]
    algorithms = [a for a in order if any(r["algorithm"] == a for r in records)]
    ranks = {(r["metric"], r["algorithm"], r["case"]): r["rank"] for r in records}
    cmap = LinearSegmentedColormap.from_list("ranks", SEQUENTIAL[::-1])
    fig, axes = plt.subplots(
        1, len(HEADLINE), sharey=True, squeeze=False,
        figsize=(1.4 + 0.34 * len(names) * len(HEADLINE), 1.6 + 0.2 * len(algorithms)),
    )
    for ax, metric in zip(axes[0], HEADLINE, strict=True):
        grid = np.array([[ranks.get((metric, a, c), np.nan) for c in names] for a in algorithms])
        ax.imshow(np.ma.masked_invalid(grid), cmap=cmap, vmin=1, vmax=len(algorithms), aspect="auto")
        for (i, j), value in np.ndenumerate(grid):
            if np.isfinite(value):
                ax.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=5.6,
                        color=SURFACE if value < 0.55 * len(algorithms) else TEXT)
        ax.set_xticks(range(len(names)), names, rotation=60, ha="right", rotation_mode="anchor", fontsize=6.5, color=TEXT)
        ax.set_yticks(range(len(algorithms)), algorithms, fontsize=6.5, color=TEXT)
        ax.set_title(f"{LABELS[metric]}: average rank (dark = good)", fontsize=7.5, color=TEXT, loc="left")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    _save(fig, stem)


def _ink(shade: tuple) -> str:
    """White or dark text, whichever stands out more on the shade (WCAG contrast)."""
    from matplotlib.colors import to_rgb

    def luminance(color) -> float:
        linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)]
        return float(np.dot(linear, (0.2126, 0.7152, 0.0722))) + 0.05

    on = luminance(shade)
    return SURFACE if luminance(SURFACE) / on > on / luminance(TEXT) else TEXT


def _draw_decision_row(ax, row: dict, decisions: list[str], box: tuple[float, float, float, float], shade_of) -> None:
    """One case in one panel: a cell per decision, the best one framed, then the leader."""
    from matplotlib.patches import Rectangle

    x, y, width, height = box
    best = min(row["ranks"], key=row["ranks"].__getitem__)
    for j, decision in enumerate(decisions):
        if decision not in row["ranks"]:
            continue
        left, rank = x + j * width, row["ranks"][decision]
        shade, is_best = shade_of(rank), decision == best
        ax.add_patch(Rectangle((left, y), width, height, facecolor=shade, edgecolor=SURFACE, lw=1.0))
        if is_best:
            inset = 0.012
            ax.add_patch(Rectangle((left + inset, y + inset), width - 2 * inset, height - 2 * inset,
                                   fill=False, edgecolor=TEXT, lw=0.9, zorder=3))
        ax.text(left + width / 2, y + height / 2, f"{rank:.1f}", ha="center", va="center_baseline", fontsize=6.5,
                color=_ink(shade), fontweight="bold" if is_best else "normal")
    leader = f"{', '.join(row['leaders'])} {row['leader_rank']:.1f} ({row['top_group']})"
    ax.text(x + len(decisions) * width + 0.07, y + height / 2, leader, ha="left", va="center_baseline",
            fontsize=5.6, color=TEXT_2)  # leader_width holds two of the longest names


def draw_decisions(rows: list[dict], decisions: list[str], stem: Path) -> None:
    """Heatmap of decision_ranks' rows, cases x decisions, one panel per headline metric on one colour
    scale (dark = good). Laid out in inches, at its printed size (the width of a page)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    cell_width, cell_height, group_gap, label_width, leader_width, top = 0.35, 0.165, 0.06, 1.0, 1.66, 0.5
    panel_width = len(decisions) * cell_width + leader_width
    group_of_case = {r["case"]: r["group"] for r in rows}
    tops, y, previous = {}, top, None
    for case, group in group_of_case.items():
        y += group_gap if previous not in (None, group) else 0
        tops[case], previous = y, group
        y += cell_height
    width, height = label_width + len(HEADLINE) * panel_width - 0.05, y + 0.04

    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    ranks = [rank for r in rows for rank in r["ranks"].values()]
    cmap, norm = LinearSegmentedColormap.from_list("ranks", [*SEQUENTIAL[::-1], "#f1f7fe"]), Normalize(min(ranks), max(ranks))
    for case, y in tops.items():
        ax.text(label_width - 0.05, y + cell_height / 2, case, ha="right", va="center_baseline", fontsize=6.5,
                color=TEXT, family="monospace")
    for panel, metric in enumerate(HEADLINE):
        x = label_width + panel * panel_width
        ax.text(x + len(decisions) * cell_width / 2, 0.09, DECISION_PANELS[metric], ha="center", va="center",
                fontsize=7.5, color=TEXT)
        for j, decision in enumerate(decisions):
            ax.text(x + (j + 0.5) * cell_width, top - 0.04, DECISION_LABELS.get(decision, decision), ha="center",
                    va="bottom", fontsize=6.5, color=TEXT, linespacing=0.95)
        ax.text(x + len(decisions) * cell_width + 0.07, top - 0.04, "Leader", ha="left", va="bottom",
                fontsize=6.5, color=TEXT)
        for row in rows:
            if row["metric"] == metric:
                _draw_decision_row(ax, row, decisions, (x, tops[row["case"]], cell_width, cell_height),
                                   lambda rank: cmap(norm(rank)))
    _save(fig, stem, crop=None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <csv dir>/strengths")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    rows = load(args.csv)
    study = load_study(args.csv)
    cases, decisions = study.get("cases") or [], study.get("decisions") or {}
    order = algorithm_order(rows, decisions or groups_of(study))
    index = index_rows(rows, study)
    records = strengths(index, order, cases, study, args.alpha)
    if not records:
        print(f"No results for the cases of analysis.yaml in {args.csv}")
        return 1
    out = args.out or args.csv.parent / "strengths"
    out.mkdir(parents=True, exist_ok=True)

    behaviour = case_mechanisms(cases, order, index, study)
    predicted = [a for a in order if a not in (study.get("unpredicted") or [])]
    tested = predictions(cases, decisions, predicted, index, study, args.alpha)
    cells = composite_cells(study, index)
    cell_records = strengths(index, order, cells, study, args.alpha)
    composite = composite_ranks(cell_records)
    validation = cross_predictions(records + cell_records, cells, study.get("composites") or {})
    plain = [c for c in cases if not c.get("factors") and cell_of(c, index, study)]
    tables = {
        "strengths.csv": records, "mechanisms.csv": behaviour, "predictions.csv": tested,
        "composite.csv": composite, "validation.csv": validation,
        "variation.csv": rank_variation(cell_records, cells),
        "moderators.csv": moderators(index, plain + cells, order, study),
    }
    for name, table in tables.items():
        write_csv(out / name, table)
    text = report(records, tested, behaviour, order, cases, decisions, (composite, validation))
    (out / "strengths.md").write_text(text, encoding="utf-8")
    if not args.no_figures:
        import matplotlib

        matplotlib.use("Agg")
        draw_strengths(records, order, cases, out / "strengths")
        by_decision = decision_ranks(records, decisions)
        if by_decision:
            draw_decisions(by_decision, list(decisions), out / "decision_ranks")
    print(", ".join(f"{name} ({len(table)} rows)" for name, table in tables.items()) + f", strengths.md in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

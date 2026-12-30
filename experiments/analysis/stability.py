#!/usr/bin/env python3
"""How far each assumption of RQ4 moves the ranking of the algorithms: a dot plot of the paper.

Reads the rank_stability.csv that analyze.py wrote next to each runs.csv (Kendall tau between the
ranking at a setting and at the default one) and draws one row per setting, makespan and fidelity.
A row that pools several scenarios or circuit families shows the smallest tau, as the paper's
table does; the rows are printed too, to fill that table. Parts B, C and F-H are in suite `full`,
I and J in suite `costs`:

    python experiments/analysis/stability.py RESULTS/full/runs.csv RESULTS/costs/runs.csv

Writes rank_stability.pdf|png to the analysis/ folder of the first CSV (--out overrides).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from analysis_plots import GRID, SURFACE, TEXT, TEXT_2, _save
from summarize import load_study

METRICS_SHOWN = {  # label, colour and marker
    "makespan": (r"$C_{\max}$", "#257de0", "o"),
    "average_fidelity": (r"$\overline{F}$", "#f47230", "s"),
}
# the experiments of each assumption with their part, in the order of RQ4's paragraphs
ASSUMPTIONS = (
    {"crosstalk": "B", "crosstalk_mixed": "H"},
    {"backfill": "C", "backfill_mixed": "H"},
    {"cutting": "C"},
    {"cut_budget": "F"},
    {"transpiler": "G"},
    {"job_shots": "I", "batch_overhead": "I", "composite_costs": "I"},
    {"cut_shots": "J", "cut_shots_by_choice": "J", "composite_cut_shots": "J"},
)
CIRCUITS = {"vqe_real_amp": "vqe", "qftentangled": "qft"}  # shorter names


def _setting_text(setting: dict) -> str:
    """A setting as the figure names it."""
    values = {name.rsplit(".", 1)[-1]: value for name, value in setting.items()}
    match values:
        case {"crosstalk_factor": kappa}:
            return f"κ = {kappa:g}"
        case {"cut_type": "wire"}:  # takes no sizes, so both policies give the same cuts
            return "wire cuts"
        case {"cut_type": "gate", "cutting_policy": policy}:
            return f"gate cuts, {policy}"
        case {"max_subexperiments": budget}:
            return rf"$\rho_{{\max}}={budget}$"
        case {"optimization_level": level}:
            return f"transpiler level {level}"
        case {"shots": _, "batch_overhead": _}:
            return "both"
        case {"shots": shots}:
            return f"{min(shots)}–{max(shots)} shots"
        case {"batch_overhead": seconds}:
            return f"{seconds:g} s per batch"
        case {"cut_shots": _}:
            return "more shots"
    return ", ".join(str(value) for value in values.values())


def _where(panels: set[tuple[str, str]], experiment: dict, composites: set[str]) -> str:
    """The scenarios and circuit families a row pools, in the order of analysis.yaml."""
    scenarios = [s for s in experiment["scenarios"] if any(s == p[0] for p in panels)]
    benchmarks = [b for b in experiment["benchmarks"] if any(b == p[1] for p in panels)]
    if len(scenarios) > 1 and set(scenarios) == composites:
        return f"E ({len(panels)} cells) · all four"
    return f"{', '.join(scenarios)} · {', '.join(CIRCUITS.get(b, b) for b in benchmarks)}"


def stability_rows(records: list[dict], study: dict) -> list[dict]:
    """One row per experiment and setting of rank_stability.csv, with the smallest tau of its panels."""
    experiments = {e["name"]: e for e in study["experiments"]}
    rows = []
    for group, parts in enumerate(ASSUMPTIONS):
        for name, part in parts.items():
            mine = [r for r in records if r["experiment"] == name and r["metric"] in METRICS_SHOWN]
            for text in dict.fromkeys(_setting_text(json.loads(r["setting"])) for r in mine):
                pooled = [r for r in mine if _setting_text(json.loads(r["setting"])) == text]
                panels = {(r["scenario"], r["benchmark"]) for r in pooled}
                rows.append({
                    "group": group, "part": part, "setting": text,
                    "where": _where(panels, experiments[name], set(study.get("composites") or {})),
                    **{m: min(float(r["kendall_tau"]) for r in pooled if r["metric"] == m) for m in METRICS_SHOWN},
                })
    return rows


def draw_stability(rows: list[dict], stem: Path) -> None:
    """The rows of stability_rows as dots on 0-1 (1 = same ranking), a gap between two assumptions.
    Laid out in inches, at its printed size (one column wide)."""
    import matplotlib.pyplot as plt

    width, row_height, group_gap, top = 3.5, 0.138, 0.05, 0.25
    zero, one = 1.93, 2.90  # where tau is 0 and 1
    value_x = dict(zip(METRICS_SHOWN, (3.10, 3.37), strict=True))
    middles, y = [], top
    for previous, row in zip([None, *rows], rows, strict=False):
        y += group_gap if previous and previous["group"] != row["group"] else 0
        middles.append(y + row_height / 2)
        y += row_height
    height = y + 0.32
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.axis("off")

    for tick in (0, 0.25, 0.5, 0.75, 1):
        x, last = zero + tick * (one - zero), tick == 1
        ax.plot([x, x], [top - 0.02, y + 0.02], color=TEXT_2 if last else GRID, lw=0.7 if last else 0.6, zorder=0)
        ax.text(x, y + 0.05, f"{tick:g}", ha="center", va="top", fontsize=6, color=TEXT_2)
    ax.text((zero + one) / 2, y + 0.17, r"Kendall $\tau$ with the default ranking", ha="center", va="top", fontsize=6.5,
            color=TEXT)
    for (name, color, marker), x, shift in zip(METRICS_SHOWN.values(), value_x.values(), (0.11, 0.07), strict=True):
        ax.plot(x - shift, 0.13, marker=marker, color=color, ms=4, mew=0)
        ax.text(x - shift + 0.05, 0.13, name, ha="left", va="center", fontsize=6.5, color=TEXT)
    for row, middle in zip(rows, middles, strict=True):
        base = middle + 0.03
        ax.text(0.02, base, row["part"], ha="left", va="baseline", fontsize=6.2, color=TEXT_2)
        ax.text(0.13, base + (0.01 if "$" in row["setting"] else 0), row["setting"], ha="left", va="baseline",
                fontsize=6.2, color=TEXT)  # mathtext sits a little higher
        ax.text(zero - 0.07, base, row["where"], ha="right", va="baseline", fontsize=5.2, color=TEXT_2)
        # the two dots stand slightly apart, so that equal values both show
        for (metric, (_, color, marker)), shift in zip(METRICS_SHOWN.items(), (-0.016, 0.016), strict=True):
            ax.plot(zero + row[metric] * (one - zero), middle + shift, marker=marker, color=color, ms=4.4, mec=SURFACE,
                    mew=0.6, zorder=4 if metric == "makespan" else 3)
            ax.text(value_x[metric], base, f"{row[metric]:.2f}", ha="center", va="baseline", fontsize=6.2, color=TEXT)
    _save(fig, stem, crop=None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, nargs="+", help="runs.csv of each suite, analysed by analyze.py")
    parser.add_argument("--out", type=Path, default=None, help="default: analysis/ next to the first CSV")
    args = parser.parse_args()

    rows = []
    studies = [load_study(path) for path in args.csv]
    # a suite with cases of its own (costs) lists no composites: E is E in every file
    composites = next((s["composites"] for s in studies if s.get("composites")), {})
    for path, study in zip(args.csv, studies, strict=True):
        with (path.parent / "analysis" / "rank_stability.csv").open(encoding="utf-8", newline="") as handle:
            rows += stability_rows(list(csv.DictReader(handle)), {**study, "composites": composites})
    if not rows:
        print("No experiment of RQ4 in these files")
        return 1
    rows.sort(key=lambda r: r["group"])
    for r in rows:
        print(f"{r['part']}  {r['setting']:22} {r['where']:28} makespan {r['makespan']:.2f}  fidelity {r['average_fidelity']:.2f}")

    import matplotlib

    matplotlib.use("Agg")
    stem = (args.out or args.csv[0].parent / "analysis") / "rank_stability"
    draw_stability(rows, stem)
    print(f"-> {stem}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

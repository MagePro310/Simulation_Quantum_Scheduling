#!/usr/bin/env python3
"""Statistical tests and figures for the paper, from a runs.csv of collect.py.

summarize.py writes the descriptive tables (means, CIs, per-block Friedman ranks);
this script adds what Section 6's statistical analysis promises and the figures of
Section 7. Everything goes to <csv dir>/analysis/ (--out overrides):

    cell_ranks.csv     rankings with the cell as the unit of evidence (cells.py): what the paper reports
    cd/<group>__<metric>.pdf|png          the same, drawn
    cell_pairs.csv     planned pairs (analysis.yaml's planned_pairs) on the cells: what the paper reports
    cd.csv             Friedman test, average ranks and Nemenyi critical difference over the workloads
    nemenyi.csv        pairwise Nemenyi p-values, pooled over benchmarks
    wilcoxon.csv       planned pairs over the workloads, also per circuit family
                       (these three take the seeds of a cell as independent: they hold for these cells only)
    spearman.csv       Spearman correlations of fidelity with key metrics
    proxies.csv        Kendall tau between proxies and measured outcomes per block (proxies.py)
    pareto.csv, pareto.pdf|png, pareto_panels.pdf|png
    overall.csv        one makespan-fidelity ranking (hypervolume score, post-hoc); drawn in cd/<group>__overall
    factor_effects.csv, rank_stability.csv
    factor_sensitivity.csv, factor_sensitivity_<experiment>.pdf|png
    scaling.csv, scaling_slopes.csv, scaling_<metric>.pdf|png
    decision_time.pdf|png                 scheduling latency against n (runs made one at a time: suite latency)
    gantt.pdf|png

    python experiments/analysis/analyze.py experiments/results/full/runs.csv
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from analysis_plots import (
    GROUP_LABELS,
    LABELS,
    draw_decision_time,
    draw_factor_sensitivity,
    draw_rank_intervals,
    run_gantt,
    run_pareto,
    run_scaling,
)
from analysis_stats import (
    algorithm_order,
    build_metric_table,
    factor_sensitivity,
    friedman_nemenyi,
    grid_experiments,
    group_of,
    hypervolume_scores,
    main_experiments,
    nemenyi_p,
    run_factor_effects,
    run_spearman,
    run_wilcoxon,
    runs_at_solver_limit,
    vary_experiments,
)
from cells import pair_table, rank_table
from mechanisms import index_rows
from proxies import proxy_agreement
from summarize import METRICS, groups_of, load, load_study, rank_value, write_csv

from qsched.paths import RUN_STORE_DIR


def _write(path: Path, records: list[dict]) -> None:
    """write_csv, skipping analyses that produced nothing."""
    if records:
        write_csv(path, records)


def _run_cd_and_nemenyi(
    main_rows: list[dict],
    order: list[str],
    groups: dict[str, list[str]],
    alpha: float,
) -> tuple[list[dict], list[dict]]:
    cd_records, nemenyi_records = [], []
    benchmarks = ["all"] + sorted({r["benchmark"] for r in main_rows})
    for group, members in {"all": order, **groups}.items():
        algorithms = [a for a in order if a in members]
        if len(algorithms) < 3:
            continue
        for benchmark in benchmarks:
            subset = main_rows if benchmark == "all" else [r for r in main_rows if r["benchmark"] == benchmark]
            for metric, lower in METRICS.items():
                table = build_metric_table(subset, algorithms, metric, for_ranking=True)
                result = friedman_nemenyi(table, lower, alpha)
                if result is None:
                    continue
                cd_records.append({
                    "group": group,
                    "benchmark": benchmark,
                    "metric": metric,
                    "blocks": result["blocks"],
                    "algorithms": result["k"],
                    "friedman_p": result["friedman_p"],
                    "cd": result["cd"],
                    **{f"rank_{a}": float(r) for a, r in zip(algorithms, result["ranks"], strict=False)},
                })
                if benchmark != "all":
                    continue
                for (i, a), (j, b) in itertools.combinations(enumerate(algorithms), 2):
                    diff = abs(result["ranks"][i] - result["ranks"][j])
                    nemenyi_records.append({
                        "group": group,
                        "metric": metric,
                        "A": a,
                        "B": b,
                        "rank_A": float(result["ranks"][i]),
                        "rank_B": float(result["ranks"][j]),
                        "rank_diff": float(diff),
                        "cd": result["cd"],
                        "p_nemenyi": nemenyi_p(diff, result["se"], result["k"]),
                        "significant": bool(diff > result["cd"] and result["friedman_p"] < alpha),
                    })
    return cd_records, nemenyi_records


def _run_cells(
    main_rows: list[dict], study: dict, order: list[str], alpha: float, out: Path, draw_figures: bool
) -> tuple[list[dict], list[dict]]:
    """The rankings and the planned pairs over the cells (cells.py), and the figures of the rankings."""
    rank_groups = {"all": order}
    for group, members in groups_of(study, extra=True).items():
        rank_groups[group] = [a for a in order if a in members]
    ranks = rank_table(main_rows, rank_groups, alpha)
    colours = group_of(groups_of(study))
    if draw_figures:
        for (group, metric), records in itertools.groupby(ranks, key=lambda r: (r["group"], r["metric"])):
            # the figure shows ranks, so its title names the metric without the unit
            label = LABELS.get(metric, "Overall: makespan and fidelity").split(" (")[0]
            title = label if group == "all" else f"{label}, {GROUP_LABELS.get(group, group)}"
            draw_rank_intervals(list(records), title, out / "cd" / f"{group}__{metric}", colours)
    return ranks, pair_table(main_rows, study.get("planned_pairs") or [], alpha)


def _run_overall(main_rows: list[dict], order: list[str], alpha: float) -> list[dict]:
    """Rank the algorithms on makespan and fidelity together (post-hoc): hypervolume_scores in
    each block, ranked and tested like a metric. One record per algorithm, best first, with its
    mean score overall and in each scenario x benchmark cell."""
    metrics = ("makespan", "average_fidelity")
    # a run without either value leaves both tables, so that their blocks are the same
    usable = [r for r in main_rows if all(rank_value(r, m) is not None for m in metrics)]

    def scores_of(rows: list[dict]) -> np.ndarray:
        return hypervolume_scores(*(build_metric_table(rows, order, m, for_ranking=True) for m in metrics))

    scores = scores_of(usable)
    result = friedman_nemenyi(scores, False, alpha)
    if result is None:
        return []
    cells = {}
    for cell in sorted({(r["scenario"], r["benchmark"]) for r in usable}):
        of_cell = scores_of([r for r in usable if (r["scenario"], r["benchmark"]) == cell])
        if len(of_cell):
            cells["score_" + "_".join(cell)] = of_cell.mean(axis=0)
    return [
        {
            "algorithm": order[i],
            "rank": float(result["ranks"][i]),
            "score": float(scores[:, i].mean()),
            "blocks": result["blocks"],
            "cd": result["cd"],
            "friedman_p": result["friedman_p"],
            **{name: float(values[i]) for name, values in cells.items()},
        }
        for i in np.argsort(result["ranks"])
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <csv dir>/analysis")
    parser.add_argument("--experiment", action="append", help="main experiment(s) for ranks, tests and Pareto")
    parser.add_argument("--store", type=Path, default=RUN_STORE_DIR,
                        help="run store with the Gantt figure's json/ (default: experiments/results/store)")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")

    rows = load(args.csv)
    if not rows:
        print("No successful runs in", args.csv)
        return 1
    study = load_study(args.csv)
    groups = groups_of(study)  # the partition: order, colours, Pareto
    rank_groups = groups_of(study, extra=True)  # plus extra_groups: CD
    out = args.out or args.csv.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    order = algorithm_order(rows, groups)

    main_names = main_experiments(rows, study, args.experiment)
    main_rows = [r for r in rows if r["experiment"] in main_names]
    print(f"{len(rows)} successful runs; main experiment(s): {', '.join(main_names) or 'none'}")
    if limited := runs_at_solver_limit(rows):
        print(f"NOTE: {limited} MILQ runs used the solver's whole time limit: their schedules depend on the CPU's speed")

    cell_ranks, cell_pairs = _run_cells(main_rows, study, order, args.alpha, out, not args.no_figures)
    _write(out / "cell_ranks.csv", cell_ranks)
    _write(out / "cell_pairs.csv", cell_pairs)
    print(f"cell_ranks.csv ({len(cell_ranks)} rows) and its figures, cell_pairs.csv ({len(cell_pairs)} rows)")

    cd_records, nemenyi_records = _run_cd_and_nemenyi(main_rows, order, rank_groups, args.alpha)
    _write(out / "cd.csv", cd_records)
    _write(out / "nemenyi.csv", nemenyi_records)
    print(f"cd.csv ({len(cd_records)} rows), nemenyi.csv ({len(nemenyi_records)} rows)")

    pairs = study.get("planned_pairs") or []
    wilcoxon = run_wilcoxon(main_rows, pairs, args.alpha)
    _write(out / "wilcoxon.csv", wilcoxon)
    print(f"wilcoxon.csv ({len(wilcoxon)} rows, {len(pairs)} planned pairs)")

    spearman = run_spearman(main_rows, args.alpha)
    _write(out / "spearman.csv", spearman)
    print(f"spearman.csv ({len(spearman)} rows)")

    proxies = proxy_agreement(index_rows(rows, study), study, args.alpha)
    _write(out / "proxies.csv", proxies)
    print(f"proxies.csv ({len(proxies)} rows, every experiment)")

    if not args.no_figures and main_rows:
        pareto = run_pareto(main_rows, groups, out)
        _write(out / "pareto.csv", pareto)
        print("pareto.csv, pareto, pareto_panels")

    overall = _run_overall(main_rows, order, args.alpha)
    _write(out / "overall.csv", overall)
    print(f"overall.csv ({len(overall)} rows, post-hoc)")

    vary = vary_experiments(rows, study)
    if vary:
        effects, stability = run_factor_effects(rows, vary, main_names, study, args.alpha)
        _write(out / "factor_effects.csv", effects)
        _write(out / "rank_stability.csv", stability)
        print(f"factor_effects.csv ({len(effects)} rows), rank_stability.csv ({len(stability)} rows): {', '.join(vary)}")
        sensitivity = factor_sensitivity(effects, args.alpha)
        _write(out / "factor_sensitivity.csv", sensitivity)
        figures = draw_factor_sensitivity(sensitivity, order, out) if not args.no_figures else []
        print(f"factor_sensitivity.csv ({len(sensitivity)} rows){', ' + ', '.join(figures) if figures else ''}")

    grid = grid_experiments(rows, study)
    if grid:
        grid_rows = [r for r in rows if r["experiment"] in grid]
        scaling, slopes = run_scaling(grid_rows, order, out, figures=not args.no_figures)
        _write(out / "scaling.csv", scaling)
        _write(out / "scaling_slopes.csv", slopes)
        print(f"scaling.csv, scaling_slopes.csv, scaling heatmaps: {', '.join(grid)}")
        # decision times are comparable only between runs that had the CPU to themselves (suite `latency`)
        one_at_a_time = all(int(r["workers"]) == 1 for r in grid_rows)
        if one_at_a_time and len({r["machine_set"] for r in scaling}) == 1 and not args.no_figures:
            draw_decision_time(scaling, order, out)
            print("decision_time: scheduling latency against n")
    else:
        print("no grid experiment (scaling) in this CSV")

    if not args.no_figures and study.get("gantt"):
        # json/ next to the CSV: an unpacked run_full.sh archive (PACK_JSON=1)
        json_dirs = [args.csv.parent / "json", args.store / "json"]
        gantt = run_gantt(rows, main_names, study["gantt"], json_dirs, out)
        print(f"gantt: {gantt}" if gantt else "gantt: no json results found")
    print(f"Output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

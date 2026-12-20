#!/usr/bin/env python3
"""Statistical tests and figures for the paper, from a runs.csv of collect.py.

summarize.py writes the descriptive tables (means, CIs, per-block Friedman ranks);
this script adds what Section 6's statistical analysis promises and the figures of
Section 7. Everything goes to <csv dir>/analysis/ (--out overrides):

    cd.csv             Friedman test, average ranks and Nemenyi critical difference
    nemenyi.csv        pairwise Nemenyi p-values, pooled over benchmarks
    cd/<group>__<metric>.pdf|png
    wilcoxon.csv       planned pairs (matrix.yaml analysis.planned_pairs)
    spearman.csv       Spearman correlations of fidelity with key metrics
    pareto.csv, pareto_overall.pdf|png, pareto_panels.pdf|png
    factor_effects.csv, rank_stability.csv
    factor_sensitivity.csv, factor_sensitivity_<experiment>.pdf|png
    scaling.csv, scaling_slopes.csv, scaling_<metric>.pdf|png
    gantt.pdf|png

    python experiments/analysis/analyze.py experiments/results/local/runs.csv
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from analysis_plots import LABELS, draw_cd, draw_factor_sensitivity, run_gantt, run_pareto, run_scaling
from analysis_stats import (
    DEFAULT_PAIRS,
    TEST_METRICS,
    algorithm_order,
    build_metric_table,
    factor_sensitivity,
    friedman_nemenyi,
    grid_experiments,
    load_matrices,
    main_experiments,
    nemenyi_p,
    run_factor_effects,
    run_spearman,
    run_wilcoxon,
    vary_experiments,
)
from summarize import METRICS, groups_for, load, write_csv

from qsched.paths import RUN_STORE_DIR

DEFAULT_GANTT = {
    "scenario": "S2",
    "benchmark": "ghz",
    "seed": 1,
    "algorithms": ["FFD", "LPT", "QGroup", "MILQ", "QOS", "CutAndShoot"],
}


def _write(path: Path, records: list[dict]) -> None:
    """write_csv, skipping analyses that produced nothing."""
    if records:
        write_csv(path, records)


def _run_cd_and_nemenyi(
    main_rows: list[dict],
    order: list[str],
    groups: dict[str, list[str]],
    alpha: float,
    out: Path,
    draw_figures: bool,
) -> tuple[list[dict], list[dict], int]:
    cd_records, nemenyi_records, figures = [], [], 0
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
                if draw_figures and metric in TEST_METRICS + ["success_rate"]:
                    title = (
                        f"{LABELS[metric]} — group {group}, {result['blocks']} workloads, "
                        f"Friedman p = {result['friedman_p']:.2g}"
                    )
                    draw_cd(algorithms, result["ranks"], result["cd"], title, out / "cd" / f"{group}__{metric}")
                    figures += 1
    return cd_records, nemenyi_records, figures


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <csv dir>/analysis")
    parser.add_argument(
        "--matrix",
        type=Path,
        default=None,
        help="matrix.yaml (default: the copy next to the CSV, else experiments/)",
    )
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
    matrix, settings = load_matrices(args.csv, args.matrix)
    groups = groups_for(args.csv, args.matrix)  # the partition: order, colours, Pareto
    rank_groups = groups_for(args.csv, args.matrix, extra=True)  # plus analysis.extra_groups: CD
    analysis = settings.get("analysis") or {}
    out = args.out or args.csv.parent / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    order = algorithm_order(rows, groups)

    main_names = main_experiments(rows, matrix, args.experiment)
    main_rows = [r for r in rows if r["experiment"] in main_names]
    print(f"{len(rows)} successful runs; main experiment(s): {', '.join(main_names) or 'none'}")

    cd_records, nemenyi_records, figures = _run_cd_and_nemenyi(
        main_rows, order, rank_groups, args.alpha, out, not args.no_figures
    )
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
        print("pareto.csv, pareto_overall, pareto_panels")

    vary = vary_experiments(rows, matrix)
    if vary:
        effects, stability = run_factor_effects(rows, vary, main_names, matrix, args.alpha)
        _write(out / "factor_effects.csv", effects)
        _write(out / "rank_stability.csv", stability)
        print(f"factor_effects.csv ({len(effects)} rows), rank_stability.csv ({len(stability)} rows): {', '.join(vary)}")
        sensitivity = factor_sensitivity(effects, args.alpha)
        _write(out / "factor_sensitivity.csv", sensitivity)
        figures = draw_factor_sensitivity(sensitivity, order, out) if not args.no_figures else []
        print(f"factor_sensitivity.csv ({len(sensitivity)} rows){', ' + ', '.join(figures) if figures else ''}")

    grid = grid_experiments(rows, matrix)
    if grid:
        scaling, slopes = run_scaling(
            [r for r in rows if r["experiment"] in grid], order, out, figures=not args.no_figures
        )
        _write(out / "scaling.csv", scaling)
        _write(out / "scaling_slopes.csv", slopes)
        print(f"scaling.csv, scaling_slopes.csv, scaling heatmaps: {', '.join(grid)}")
    else:
        print("no grid experiment (RQ3 scaling) in this CSV")

    if not args.no_figures:
        # json/ next to the CSV: an unpacked run_full.sh archive (PACK_JSON=1)
        json_dirs = [args.csv.parent / "json", args.store / "json"]
        gantt = run_gantt(rows, main_names, {**DEFAULT_GANTT, **(analysis.get("gantt") or {})}, json_dirs, out)
        print(f"gantt: {gantt}" if gantt else "gantt: no json results found")
    print(f"Output: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

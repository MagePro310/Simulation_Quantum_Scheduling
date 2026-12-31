"""Export the p-values of the predictions and the per-cell results of part E.

Reads the stored runs only (no simulation) and calls the project's own analysis functions:
mechanisms.predictions, cells._advantages and cells.cell_ranks. The raw p-values, which
predictions() does not return, are recorded while it runs.

    python export/export_tables.py        # from the repository root
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments/analysis"), str(ROOT / "experiments")]

import mechanisms  # noqa: E402
import numpy as np  # noqa: E402
from analysis_stats import algorithm_order, main_experiments  # noqa: E402
from cells import _advantages, cell_ranks, rows_by_cell  # noqa: E402
from summarize import groups_of, load, load_study  # noqa: E402

OUT, RESULTS = ROOT / "export", ROOT / "experiments/results"
ALPHA = 0.05
PAIR_METRICS = {"makespan": "makespan", "turnaround": "average_turnaround_time", "fidelity": "average_fidelity"}


def part_of(suite: str, case: str) -> str:
    """The part of analysis.yaml (its section comments) a case belongs to."""
    if suite == "costs":
        return "J" if case.endswith("_gamma") else "I"
    if case == "crosstalk" or case.rsplit("_", 1)[-1] in ("k1", "k3", "k5"):
        return "B"
    return "C" if case == "many_jobs_backfill" or case.startswith("oversized_") else "A"


def tested_predictions(suite: str, rows: list[dict], study: dict) -> tuple[list[dict], list[dict]]:
    """(rows to export, the recorded test of every outcome and mechanism), as strengths.py runs them."""
    calls: list[dict] = []
    original = mechanisms.wilcoxon_pair

    def recording(a, b, lower_is_better):
        result = original(a, b, lower_is_better)
        calls.append({**result, "n_nonzero": int(np.count_nonzero(a - b)),
                      "n_tiny": int(((a != b) & (np.abs(a - b) < 1e-9)).sum())})
        return result

    order = algorithm_order(rows, study["decisions"])
    predicted = [a for a in order if a not in (study.get("unpredicted") or [])]
    mechanisms.wilcoxon_pair = recording
    try:
        records = mechanisms.predictions(
            study["cases"], study["decisions"], predicted, mechanisms.index_rows(rows, study), study, ALPHA
        )
    finally:
        mechanisms.wilcoxon_pair = original
    assert len(calls) == 2 * len(records)
    out = []
    for record, metric, mechanism in zip(records, calls[::2], calls[1::2], strict=True):
        out.append({
            "part": part_of(suite, record["case"]), "case": record["case"], "reference": record["reference"],
            "target": record["who"], "metric": record["metric"], "predicted": record["expected"],
            "change": record["change"], "n_pairs": metric["n"], "n_nonzero": metric["n_nonzero"],
            "p_raw_metric": metric["p"], "p_holm_metric": record["p_holm"],
            "mechanism": record["through"], "mech_predicted": record["through_expected"],
            "mech_change": record["through_change"], "p_raw_mech": mechanism["p"],
            "p_holm_mech": record["through_p_holm"], "threshold": mechanisms.QUANTITIES[record["metric"]].flat,
            "verdict": record["verdict"],
        })
    return out, calls


def pair_cells(cells: dict, pairs: list[list[str]]) -> list[dict]:
    """Each planned pair in each cell: the ratio A/B of a time, the difference A - B of the fidelity."""
    out = []
    for a, b in pairs:
        for label, metric in PAIR_METRICS.items():
            for (scenario, family), members in cells.items():
                values = _advantages(members, a, b, metric)  # positive = A better
                mean = float(values.mean())
                out.append({
                    "A": a, "B": b, "metric": label, "scenario": scenario, "family": family,
                    "n_seeds": len(values), "effect": mean if label == "fidelity" else math.exp(-mean),
                    "winner": "tie" if abs(mean) <= 1e-12 else "A" if mean > 0 else "B",  # pair_table's rule
                    "_mean": mean, "_nonzero": int(np.count_nonzero(values)),
                })
    return out


def turnaround(cells: dict, order: list[str]) -> list[dict]:
    metric = PAIR_METRICS["turnaround"]
    ranks = cell_ranks(cells, order, metric)
    out = []
    for i, ((scenario, family), members) in enumerate(cells.items()):
        for j, algorithm in enumerate(order):
            values = [float(r[metric]) for r in members if r["algorithm"] == algorithm]
            out.append({"algorithm": algorithm, "scenario": scenario, "family": family,
                        "mean_T": float(np.mean(values)), "mean_rank": float(ranks[i, j])})
    return out


def write(name: str, rows: list[dict]) -> None:
    fields = [k for k in rows[0] if not k.startswith("_")]
    with open(OUT / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def compute() -> dict:
    data = {}
    data["predictions"], data["calls"] = [], {}
    for suite in ("full", "costs"):
        path = RESULTS / f"{suite}_batch28" / "runs.csv"
        rows, study = load(path), load_study(path)
        records, calls = tested_predictions(suite, rows, study)
        data["predictions"] += records
        data["calls"][suite] = calls
        if suite == "full":
            main = [r for r in rows if r["experiment"] in main_experiments(rows, study, None)]
            cells = rows_by_cell(main)
            data["cells"] = pair_cells(cells, study["planned_pairs"])
            data["turnaround"] = turnaround(cells, algorithm_order(rows, groups_of(study)))
    return data


if __name__ == "__main__":
    exported = compute()
    write("predictions_p.csv", exported["predictions"])
    write("cells_E.csv", exported["cells"])
    write("turnaround_E.csv", exported["turnaround"])

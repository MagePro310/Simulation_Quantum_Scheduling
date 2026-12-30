#!/usr/bin/env python3
"""Pick the runs of the experiments out of the run store: the runs.csv the analysis reads.

No simulation: run_experiments.py has computed the runs of generate.yaml. The experiments are
analysis.yaml's; a run that several of them use gets one row in each, with that experiment's
coordinates (run_id, scenario, factors, ...). Run it again after the store has grown or
analysis.yaml has changed.

    python experiments/run/collect.py --suite full
    python experiments/analysis/summarize.py experiments/results/full/runs.csv

Writes <out>/runs.csv and <out>/study.yaml, which tells the analysis scripts what the rows are
(experiments, default settings, clusters) and how to compare them (groups, planned pairs, ...).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import yaml
from run_experiments import add_selection_arguments, choose, expand, load_suite
from run_store import HEADERS, RunStore

from qsched.matrix import added_algorithms, as_in_suite, base_suite, suite_sweeps
from qsched.paths import ANALYSIS_PATH, EXPERIMENTS_DIR

COORDINATES = [
    "run_id",
    "suite",
    "experiment",
    "scenario",
    "benchmark",
    "num_jobs",
    "num_machines",
    "machine_set",
    "min_qubits",
    "max_qubits",
    "factors",
]
# benchmark and num_jobs are both experiment coordinates and result columns: listed once
COLUMNS = COORDINATES + [h for h in HEADERS if h not in COORDINATES]


def collect(runs: list[dict], stored: dict[str, dict]) -> list[dict]:
    """One row per run that the store has: its result with the run's own coordinates."""
    return [
        {**stored[run["run_key"]], **run["coordinates"], "run_id": run["run_id"]}
        for run in runs if run["run_key"] in stored
    ]


def with_additions(analysis: dict, matrix: dict, suite: str) -> tuple[dict, dict]:
    """(analysis, matrix) as a suite reads them: with its added algorithms, their groups and planned pairs.

    Unchanged for a suite that adds none, whose tables and tests stay those of the 28 algorithms.
    """
    added = added_algorithms(matrix, suite)
    if not added:
        return analysis, matrix
    extra = analysis["additions"]
    groups = {name: [*members, *(a for a in extra["algorithm_groups"].get(name, []) if a in added)]
              for name, members in analysis["algorithm_groups"].items()}
    pairs = [pair for pair in extra["planned_pairs"] if pair[0] in added]
    analysis = {**analysis, "algorithm_groups": groups, "planned_pairs": [*analysis["planned_pairs"], *pairs]}
    return analysis, {**matrix, "algorithms": [*matrix["algorithms"], *added]}


def check_analysis(analysis: dict, matrix: dict) -> None:
    """Raise ValueError unless every algorithm of the matrix is in exactly one algorithm_group.

    summarize.py ranks by group. extra_groups may overlap the groups, but need new names and
    known members.
    """
    groups = analysis["algorithm_groups"]
    grouped = [name for members in groups.values() for name in members]
    if sorted(grouped) != sorted(matrix["algorithms"]):
        wrong = sorted(a for a in {*grouped, *matrix["algorithms"]} if grouped.count(a) != 1 or a not in matrix["algorithms"])
        raise ValueError(f"each algorithm of generate.yaml must be in exactly one algorithm_group: check {wrong}")
    extra_groups = analysis.get("extra_groups") or {}
    clashes = sorted(set(extra_groups) & {*groups, "all"})
    unknown = sorted({m for members in extra_groups.values() for m in members if m not in groups and m not in grouped})
    if clashes or unknown:
        raise ValueError(
            f"extra_groups: names already used {clashes}, "
            f"members that are neither a group nor an algorithm {unknown}"
        )


def experiments_of(analysis: dict, matrix: dict, suite: str) -> list[dict]:
    """The experiments that read a suite: analysis.yaml's, or the suite's own sweeps if it lists none."""
    listed = (analysis.get("experiments") or {}).get(base_suite(matrix, suite))
    return as_in_suite(matrix, suite, listed) if listed else suite_sweeps(matrix, suite)


def cases_of(analysis: dict, matrix: dict, suite: str) -> dict:
    """The `cases` and `composites` that read a suite: its own (`suite_cases`), or the shared ones."""
    own = (analysis.get("suite_cases") or {}).get(base_suite(matrix, suite))
    if own:
        return {"cases": own, "composites": {}}
    return {key: analysis[key] for key in ("cases", "composites") if key in analysis}


def write_study(path: Path, suite: str, matrix: dict, analysis: dict, experiments: list[dict]) -> None:
    """What the analysis scripts need to know about runs.csv: its experiments and analysis.yaml's settings."""
    study = {
        "suite": suite,
        **{key: value for key, value in analysis.items() if key not in ("experiments", "suite_cases", "additions")},
        **cases_of(analysis, matrix, suite),
        "experiments": experiments,
        "defaults": matrix["defaults"],
        "machine_sets": matrix["machine_sets"],
    }
    plain = json.loads(json.dumps(study))  # no YAML aliases for lists that occur twice
    path.write_text(yaml.safe_dump(plain, sort_keys=False, width=120), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_selection_arguments(parser)
    parser.add_argument("--experiment", action="append", help="only this experiment of analysis.yaml (repeatable)")
    parser.add_argument("--out", type=Path, default=None,
                        help="default: experiments/results/<suite>")
    parser.add_argument("--mixed-commits", action="store_true", help="accept runs of different code versions")
    args = parser.parse_args()

    matrix = load_suite(parser, args)
    analysis = yaml.safe_load(ANALYSIS_PATH.read_text(encoding="utf-8"))
    analysis, as_read = with_additions(analysis, matrix, args.suite)
    try:
        check_analysis(analysis, as_read)
    except ValueError as error:
        parser.error(str(error))
    experiments = choose(parser, experiments_of(analysis, matrix, args.suite), args.experiment)
    runs = expand(matrix, args.suite, experiments)
    generated = {run["run_key"] for run in expand(matrix, args.suite)}
    never = [run["run_id"] for run in runs if run["run_key"] not in generated]
    if never:
        parser.error(f"no sweep of suite {args.suite} generates {len(never)} of these runs, e.g. {never[0]}")
    rows = collect(runs, RunStore(args.store).rows())
    if not rows:
        print(f"No run of suite {args.suite} in {args.store}: compute them with run_experiments.py")
        return 1
    commits = {row["git_commit"] for row in rows}
    if len(commits) > 1 and not args.mixed_commits:
        print(f"ERROR: these runs come from different commits: {', '.join(sorted(commits))}.\n"
              "Recompute the old ones (run_experiments.py --other-commits rerun), or accept "
              "the mix with --mixed-commits.")
        return 1

    out = args.out or EXPERIMENTS_DIR / "results" / args.suite
    out.mkdir(parents=True, exist_ok=True)
    write_study(out / "study.yaml", args.suite, matrix, analysis, experiments)
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    shared = len(rows) - len({row["run_key"] for row in rows})
    print(f"{len(rows)} of {len(runs)} runs ({shared} reuse another experiment's) -> {out / 'runs.csv'}")
    if len(rows) < len(runs):
        print(f"WARNING: {len(runs) - len(rows)} runs are not computed yet")
    for column in ("host", "workers"):
        values = sorted({row[column] for row in rows})
        if len(values) > 1:
            print(f"WARNING: {column} differs between runs ({', '.join(values)}): don't compare their wall-clock timings")
    return 0


if __name__ == "__main__":
    sys.exit(main())

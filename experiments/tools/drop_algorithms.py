"""Do the conclusions depend on some algorithms? The collected runs without them.

Copies a folder of collect.py (runs.csv and study.yaml) without the given algorithms, so the
analysis scripts can be run again on the rest. Nothing is simulated. In study.yaml the
algorithms leave every list, a planned pair goes with either of its members, and a prediction
goes when none of its algorithms is left; a prediction that keeps some is tested on those.

    python experiments/tools/drop_algorithms.py experiments/results/full_28 OUT_DIR CutAndShoot FitCut
    python experiments/analysis/summarize.py OUT_DIR/runs.csv    # then analyze.py, strengths.py

What it shows is post-hoc: say so wherever it is reported.

A run store has no study.yaml: its rows are copied without the given algorithms, whose code
changed, so that `run_experiments.py --other-commits reuse` computes only those again.

    python experiments/tools/drop_algorithms.py experiments/results/store NEW_STORE QOS NoTaDS
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import yaml


def without(node: Any, dropped: set[str]) -> Any:
    """A copy of (part of) a study without the dropped algorithms."""
    if isinstance(node, dict):
        return {
            key: [pair for pair in value if not dropped & set(pair)] if key == "planned_pairs" else without(value, dropped)
            for key, value in node.items()
        }
    if isinstance(node, list):
        kept = [without(item, dropped) for item in node if not (isinstance(item, str) and item in dropped)]
        return [item for item in kept if not (isinstance(item, dict) and item.get("who") == [])]
    return node


def algorithms_of(source: Path) -> set[str]:
    """The algorithms of the study, or those a run store has rows of."""
    study = source / "study.yaml"
    if study.is_file():
        return {name for members in yaml.safe_load(study.read_text())["algorithm_groups"].values() for name in members}
    with (source / "runs.csv").open(newline="") as f:
        return {row["algorithm"] for row in csv.DictReader(f)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="collected folder (runs.csv and study.yaml) or run store")
    parser.add_argument("out", type=Path)
    parser.add_argument("algorithms", nargs="+")
    args = parser.parse_args()
    if args.out.resolve() == args.source.resolve():
        parser.error("OUT must be another folder than SOURCE")

    csv.field_size_limit(sys.maxsize)  # batches_json and config_json are long
    dropped = set(args.algorithms)
    known = algorithms_of(args.source)
    if unknown := dropped - known:
        parser.error(f"not in {args.source}: {', '.join(sorted(unknown))}")

    study = args.source / "study.yaml"
    if not study.is_file() and (args.out / "runs.csv").exists():
        parser.error(f"{args.out} is a store already: its runs would be lost")

    args.out.mkdir(parents=True, exist_ok=True)
    if study.is_file():
        reduced = without(yaml.safe_load(study.read_text()), dropped)
        (args.out / "study.yaml").write_text(yaml.safe_dump(reduced, sort_keys=False))
    kept = 0
    with (args.source / "runs.csv").open(newline="") as source, (args.out / "runs.csv").open("w", newline="") as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, reader.fieldnames or [], lineterminator="\n")
        writer.writeheader()
        for row in reader:
            if row["algorithm"] not in dropped:
                writer.writerow(row)
                kept += 1
    print(f"{kept} rows of {len(known - dropped)} algorithms in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Check that a change left simulation results unchanged.

Compares the JSON results (`qsched-run --json-output`) in two directories, file by file,
ignoring what legitimately differs between two runs of the same code: wall-clock timings
(`schedule_latency`, `cutting_time`, `setup_time`) and `git_commit`.

    python experiments/tools/compare_runs.py BEFORE_DIR AFTER_DIR

Exits 1 if any file pair differs or is missing on one side. A few runs are known to vary
between processes (see "Known gotchas" in docs/architecture.md); compare those by the set
of outcomes over several runs, not by one run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

IGNORED_KEYS = {"schedule_latency", "cutting_time", "setup_time", "git_commit"}


def differences(before: Any, after: Any, path: str = "") -> list[str]:
    """Paths (with both values) where two JSON values differ, ignoring IGNORED_KEYS."""
    if isinstance(before, dict) and isinstance(after, dict):
        found = []
        for key in sorted(set(before) | set(after)):
            if key in IGNORED_KEYS:
                continue
            if key not in before or key not in after:
                found.append(f"{path}/{key}: present on one side only")
            else:
                found += differences(before[key], after[key], f"{path}/{key}")
        return found
    if isinstance(before, list) and isinstance(after, list):
        found = [f"{path}: length {len(before)} != {len(after)}"] if len(before) != len(after) else []
        # the common prefix; a length mismatch is already reported above
        for index, (x, y) in enumerate(zip(before, after, strict=False)):
            found += differences(x, y, f"{path}[{index}]")
        return found
    return [] if before == after else [f"{path}: {str(before)[:80]} != {str(after)[:80]}"]


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    before_dir, after_dir = Path(sys.argv[1]), Path(sys.argv[2])
    names = sorted({p.name for p in before_dir.glob("*.json")} | {p.name for p in after_dir.glob("*.json")})
    failed = 0
    for name in names:
        before, after = before_dir / name, after_dir / name
        if not (before.exists() and after.exists()):
            print(f"MISSING  {name} (only in {before_dir if before.exists() else after_dir})")
            failed += 1
            continue
        found = differences(json.loads(before.read_text()), json.loads(after.read_text()))
        if found:
            failed += 1
            print(f"DIFF     {name}")
            for line in found[:5]:
                print(f"         {line}")
    print(f"{len(names)} compared, {failed} differ")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

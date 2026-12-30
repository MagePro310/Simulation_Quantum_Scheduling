#!/usr/bin/env python3
"""The paper's appendix of results per scenario: every algorithm on each of them, as LaTeX tables.

Reads a collected runs.csv and writes scenario_tables.tex to <csv dir>/strengths/ (--out overrides);
the paper inputs it as paper/tables/scenarios.tex, so its text is Vietnamese:

    python experiments/analysis/scenario_tables.py experiments/results/full/runs.csv

First two summaries, the mean rank of every algorithm on every scenario (makespan, fidelity), then one
table per scenario with the values. The composite scenarios and `base` ran several circuit families, so
their tables have one block of columns per family; the other scenarios of part A ran GHZ only. Ranks and
top groups are those of strengths.py.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from mechanisms import Index, index_rows
from strengths import DECISION_CASES, HEADLINE, _case_records, composite_cells, rows_of
from summarize import _ci95, groups_of, load, load_study

SINGLE = [name for group in DECISION_CASES[:-1] for name in group]  # part A's scenarios, on GHZ
CIRCUIT_CASES = list(DECISION_CASES[-1])  # `base` on the other families
FAMILIES = {
    "ghz": "GHZ", "dj": "DJ", "qftentangled": r"\texttt{qftentangled}", "grover": "Grover",
    "vqe_real_amp": r"\texttt{vqe\_real\_amp}", "qpeexact": r"\texttt{qpeexact}", "randomcircuit": r"\texttt{randomcircuit}",
}
SYMBOLS = {"makespan": r"$\cmax$", "average_fidelity": r"$\overline{F}$"}
TITLES = {"makespan": "makespan", "average_fidelity": "fidelity"}
SHOWN = (*HEADLINE, "average_turnaround_time")

Cell = dict[tuple[str, str], dict]  # (metric, algorithm) -> a record of strengths.py, with its ci95


def number(value: float, digits: int) -> str:
    """The value in math mode with a decimal comma."""
    clean = round(value, 9)  # a mean of ranks such as 14.05 comes out as 14.049999999999999
    return f"${clean:.{digits}f}$".replace(".", "{,}")


def seconds(value: float) -> str:
    """A time with 4 or 5 characters, whatever its size."""
    return number(value, 3 if value < 10 else 2 if value < 100 else 1)


def bold(text: str, on: bool) -> str:
    """The number in bold math if `on`."""
    return rf"$\mathbf{{{text.strip('$')}}}$" if on else text


def tt(name: str) -> str:
    """A scenario's name in typewriter."""
    return rf"\texttt{{{name.replace('_', chr(92) + '_')}}}"


def read_cell(case: dict, index: Index, order: list[str], study: dict, alpha: float) -> Cell:
    """Rank, mean, 95% interval and top group of every algorithm on one scenario and circuit family."""
    rows = rows_of(case, index, study)
    if not rows or any(r["timed_out"] or r["incomplete"] for r in rows):
        raise ValueError(f"{case['name']}: no runs, or runs without a full result, which these tables cannot show")
    cell: Cell = {}
    for metric in SHOWN:
        for record in _case_records(rows, order, metric, alpha):
            values = np.array([float(r[metric]) for r in rows if r["algorithm"] == record["algorithm"]])
            cell[metric, record["algorithm"]] = {**record, "ci95": _ci95(values)}
    return cell


def body(groups: dict[str, list[str]], cells_of) -> list[str]:
    """One line per algorithm, a rule between the groups."""
    lines: list[str] = []
    for members in groups.values():
        lines += [r"    \midrule"] if lines else []
        name = r"\algo{{{}}}"
        lines += [
            "    " + " & ".join([name.format(a.replace("_", r"\_")), *cells_of(a)]) + r" \\" for a in members
        ]
    return lines


def table(caption: str, label: str, columns: str, head: Iterable[str], lines: list[str], *, wide: bool) -> str:
    """A float of the appendix; `wide` spans both columns of the page."""
    env = "table*" if wide else "table"
    return "\n".join([
        rf"\begin{{{env}}}[p]", r"  \centering", rf"  \caption{{{caption}}}", rf"  \label{{tab:scen-{label.replace('_', '-')}}}",
        r"  \scriptsize", r"  \renewcommand{\arraystretch}{0.92}", rf"  \setlength{{\tabcolsep}}{{{'3.6' if wide else '3'}pt}}",
        rf"  \begin{{tabular}}{{@{{}}{columns}@{{}}}}", r"    \toprule", *(f"    {line}" for line in head), r"    \midrule",
        *lines, r"    \bottomrule", r"  \end{tabular}", rf"\end{{{env}}}",
    ])


def summary_table(metric: str, by_scenario: dict[str, list[Cell]], composites: list[str], groups: dict[str, list[str]]) -> str:
    """Mean rank of each algorithm on each scenario: the cells of a scenario weigh alike."""
    names = list(by_scenario)
    algorithms = [a for members in groups.values() for a in members]
    ranks = {(s, a): float(np.mean([c[metric, a]["rank"] for c in by_scenario[s]])) for s in names for a in algorithms}
    pooled = [c for s in composites for c in by_scenario[s]]
    ranks |= {("E", a): float(np.mean([c[metric, a]["rank"] for c in pooled])) for a in algorithms}
    columns = ["E", *names]
    best = {s: min(round(ranks[s, a], 6) for a in algorithms) for s in columns}

    def cells_of(algorithm: str) -> list[str]:
        return [bold(number(ranks[s, algorithm], 1), round(ranks[s, algorithm], 6) == best[s]) for s in columns]

    single = len(names) - len(composites)
    head = [
        rf" & \multicolumn{{{1 + len(composites)}}}{{c}}{{Tổng hợp (E)}} & \multicolumn{{{single}}}{{c}}{{Đơn (A), mạch GHZ}} \\",
        rf"\cmidrule(lr){{2-{2 + len(composites)}}}\cmidrule(l){{{3 + len(composites)}-{1 + len(columns)}}}",
        " & ".join(["Giải thuật", "Cả E", *(rf"\rotatebox{{60}}{{{tt(s)}}}" for s in names)]) + r" \\",
    ]
    caption = (
        rf"Tóm tắt theo kịch bản, {TITLES[metric]}: hạng trung bình của ${len(algorithms)}$ giải thuật trên từng kịch bản "
        r"($1$ là tốt nhất). ``Cả E'': trung bình $12$ ô, là cột Hạng của \cref{tab:rq1}. Mỗi kịch bản tổng hợp là trung bình của bốn "
        r"họ mạch. In đậm: hạng tốt nhất của cột. Nguồn: \texttt{experiments/analysis/scenario\_tables.py}, từ \texttt{runs.csv}."
    )
    label = "rank-" + ("makespan" if metric == "makespan" else "fidelity")
    return table(caption, label, "l" + "c" * len(columns), head, body(groups, cells_of), wide=True)


def families_table(caption: str, label: str, cells: dict[str, Cell], groups: dict[str, list[str]]) -> str:
    """One scenario with several circuit families: value and rank of both objectives in each."""
    def cells_of(algorithm: str) -> list[str]:
        out = []
        for cell in cells.values():
            for metric in HEADLINE:
                record = cell[metric, algorithm]
                value = seconds(record["mean"]) if metric == "makespan" else number(record["mean"], 3)
                out += [value, bold(number(record["rank"], 1), record["top_group"])]
        return out

    count = len(cells)
    head = [
        "".join(rf" & \multicolumn{{4}}{{c}}{{{FAMILIES[f]}}}" for f in cells) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(count)),
        "Giải thuật" + "".join(f" & {SYMBOLS[m]} & Hạng" for _ in cells for m in HEADLINE) + r" \\",
    ]
    return table(caption, label, "l" + " rc rc" * count, head, body(groups, cells_of), wide=True)


def single_table(caption: str, label: str, cell: Cell, groups: dict[str, list[str]]) -> str:
    """One scenario on one circuit family: values with their 95% interval, and the ranks."""
    def cells_of(algorithm: str) -> list[str]:
        time, fidelity, turnaround = (cell[m, algorithm] for m in SHOWN)
        return [
            seconds(time["mean"]) + r"\,$\pm$\," + seconds(time["ci95"]), bold(number(time["rank"], 1), time["top_group"]),
            seconds(turnaround["mean"]),
            number(fidelity["mean"], 3) + r"\,$\pm$\," + number(fidelity["ci95"], 3),
            bold(number(fidelity["rank"], 1), fidelity["top_group"]),
        ]

    head = [r"Giải thuật & $\cmax$ (s) & Hạng & $\overline{T}$ (s) & $\overline{F}$ & Hạng \\"]
    return table(caption, label, "l r c r r c", head, body(groups, cells_of), wide=False)


def seeds_of(cell: Cell) -> int:
    """How many workloads the cell has."""
    return next(iter(cell.values()))["seeds"]


def describe(scenario: str, index: Index) -> str:
    """What the scenario is, as the first words of a caption (some families cap the widest job below its range)."""
    rows = [r for (s, _, _), runs in index.items() if s == scenario for by_seed in runs.values() for r in by_seed.values()]
    low, high = min(int(r["min_qubits"]) for r in rows), max(int(r["max_qubits"]) for r in rows)
    return rf"{tt(scenario)} (${rows[0]['num_jobs']}$ job ${low}$--${high}$ qubit, cụm {tt(rows[0]['machine_set'])})"


def appendix(index: Index, study: dict, alpha: float) -> str:
    """Every table, the summaries first."""
    groups = groups_of(study)
    order = [a for members in groups.values() for a in members]
    composites = list(study["composites"])
    cases = {c["name"]: c for c in study["cases"]}
    by_family: dict[str, dict[str, Cell]] = {s: {} for s in composites}
    for case in sorted(composite_cells(study, index), key=lambda c: list(FAMILIES).index(c["benchmark"])):
        by_family[case["scenario"]][case["benchmark"]] = read_cell(case, index, order, study, alpha)
    single = {name: read_cell(cases[name], index, order, study, alpha) for name in SINGLE}
    circuits = {cases[n]["benchmark"]: read_cell(cases[n], index, order, study, alpha) for n in CIRCUIT_CASES}

    by_scenario = {s: list(cells.values()) for s, cells in by_family.items()} | {s: [c] for s, c in single.items()}
    parts = [summary_table(metric, by_scenario, composites, groups) for metric in HEADLINE]
    first = f"scen-{composites[0]}"
    for scenario, cells in by_family.items():
        rule = (
            rf" $\cmax$ (giây) và $\overline{{F}}$: trung bình trên ${seeds_of(next(iter(cells.values())))}$ seed; hạng: trung bình "
            rf"trên các seed đó, trong ${len(order)}$ giải thuật. In đậm: nhóm đứng đầu của ô (\cref{{subsec:stats}})."
            if f"scen-{scenario}" == first else rf" Quy ước như \cref{{tab:{first}}}."
        )
        parts.append(families_table(f"Kịch bản {describe(scenario, index)}, theo họ mạch.{rule}", scenario, cells, groups))
    for scenario, cell in single.items():
        rule = (
            rf" $\cmax$, $\overline{{T}}$ (giây) và $\overline{{F}}$: trung bình trên ${seeds_of(cell)}$ seed; $\pm$: nửa độ rộng khoảng tin cậy "
            r"$95\%$, phản ánh chủ yếu khác biệt giữa các workload ($0{,}000$ là dưới $0{,}0005$). In đậm: nhóm đứng đầu."
            if scenario == SINGLE[0] else rf" Quy ước như \cref{{tab:scen-{SINGLE[0]}}}."
        )
        parts.append(single_table(f"Kịch bản {describe(scenario, index)}, GHZ.{rule}", scenario, cell, groups))
    parts.insert(2 + len(composites), families_table(
        rf"Kịch bản {describe('base', index)} với bốn họ mạch khác, là bốn case \texttt{{circuit\_*}} của A; ${seeds_of(circuits['grover'])}$ seed. "
        rf"Quy ước như \cref{{tab:{first}}}.", "circuits", circuits, groups))
    return "\n\n".join(["%% Generated by experiments/analysis/scenario_tables.py: do not edit by hand.", *parts]) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <csv dir>/strengths/scenario_tables.tex")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    study = load_study(args.csv)
    text = appendix(index_rows(load(args.csv), study), study, args.alpha)
    out = args.out or args.csv.parent / "strengths" / "scenario_tables.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{text.count(chr(92) + 'caption')} tables in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

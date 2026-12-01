"""Chart and visualization generation for quantum scheduling comparative analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from qsched.analysis.metrics import (
    COMPARISON_METRICS,
    format_value_for_display,
    safe_float,
    safe_int,
)


def parse_nested_json(value: str) -> Any:
    """Parse JSON string field, returning empty dict/list if invalid."""
    if not value:
        return {}
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return {}


def _extract_metric_series(
    field: str,
    results_by_algo: dict[str, dict[str, Any]],
    algorithm_names: list[str],
    colors: list[Any],
) -> tuple[list[float], list[str], list[Any]]:
    values, labels, bar_colors = [], [], []
    for idx, algo in enumerate(algorithm_names):
        val = safe_float(results_by_algo[algo].get(field))
        if val is not None:
            values.append(val)
            labels.append(algo)
            bar_colors.append(colors[idx])
    return values, labels, bar_colors


def _plot_metric_bars(
    ax: plt.Axes,
    metric_info: dict[str, Any],
    results_by_algo: dict[str, dict[str, Any]],
    algorithm_names: list[str],
    colors: list[Any],
    *,
    compact: bool = False,
) -> None:
    """Render a metric comparison bar chart onto the given Matplotlib axes."""
    field = metric_info["field"]
    label = metric_info["label"]
    unit = metric_info.get("unit", "Value" if compact else "")
    lower_is_better = metric_info.get("lower_is_better")
    values, labels, bar_colors = _extract_metric_series(field, results_by_algo, algorithm_names, colors)

    if not values:
        ax.text(0.5, 0.5, "Data\nN/A" if compact else "Data N/A", ha="center", va="center", transform=ax.transAxes,
                fontsize=10 if compact else 12)
        ax.set_title(label if compact else f"{label} Comparison", fontsize=11 if compact else 13, fontweight="bold")
        return

    bars = ax.bar(
        labels,
        values,
        color=bar_colors,
        width=min(0.55, 0.2 + 0.1 * len(labels)),
        edgecolor="black",
        linewidth=0.6 if compact else 0.8,
        alpha=0.85,
        zorder=3,
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)

    for bar, val in zip(bars, values, strict=True):
        ax.annotate(
            format_value_for_display(val),
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 2 if compact else 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8 if compact else 10,
            fontweight="bold",
        )

    if compact:
        pref_str = " (↓)" if lower_is_better is True else (" (↑)" if lower_is_better is False else "")
        ax.set_title(f"{label}{pref_str}", fontsize=11, fontweight="bold")
        ax.set_ylabel(unit, fontsize=9)
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        ax.tick_params(axis="y", labelsize=8)
    else:
        pref_text = " (lower is better)" if lower_is_better is True else (
            " (higher is better)" if lower_is_better is False else ""
        )
        ax.set_title(f"{label} Comparison{pref_text}", fontsize=13, fontweight="bold", pad=12)
        ax.set_xlabel("Algorithm", fontsize=11, fontweight="medium")
        ax.set_ylabel(unit, fontsize=11, fontweight="medium")
        ax.tick_params(axis="x", labelsize=10)
        ax.tick_params(axis="y", labelsize=10)

    if min(values) >= 0:
        ax.set_ylim(bottom=0)
    ax.margins(y=0.18)


def generate_individual_metric_chart(
    metric_info: dict[str, Any],
    results_by_algo: dict[str, dict[str, Any]],
    algorithm_names: list[str],
    colors: list[Any],
    output_dir: Path,
) -> Path:
    """Generate an individual comparison bar chart PNG for a specific metric."""
    fig, ax = plt.subplots(figsize=(max(6, len(algorithm_names) * 1.5), 5))
    _plot_metric_bars(ax, metric_info, results_by_algo, algorithm_names, colors, compact=False)
    plt.tight_layout()
    chart_path = output_dir / f"{metric_info['field']}.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return chart_path


def _generate_metrics_grid(
    results_by_algo: dict[str, dict[str, Any]],
    algorithm_names: list[str],
    colors: list[Any],
    output_dir: Path,
) -> Path:
    num_metrics = len(COMPARISON_METRICS)
    cols = 4
    rows = (num_metrics + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 4.5 * rows))
    fig.suptitle("Algorithm Comparison: All Metrics", fontsize=16, fontweight="bold", y=0.98)
    axes_flat = axes.flatten()

    for idx, metric_info in enumerate(COMPARISON_METRICS):
        _plot_metric_bars(axes_flat[idx], metric_info, results_by_algo, algorithm_names, colors, compact=True)
    for idx in range(num_metrics, len(axes_flat)):
        fig.delaxes(axes_flat[idx])

    plt.tight_layout()
    chart_path = output_dir / "metrics_comparison.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return chart_path


def _generate_job_outcomes_chart(
    results_by_algo: dict[str, dict[str, Any]],
    algorithm_names: list[str],
    output_dir: Path,
) -> Path:
    num_algos = len(algorithm_names)
    if num_algos <= 4:
        fig, axes = plt.subplots(1, num_algos, figsize=(5 * num_algos, 4))
        if num_algos == 1:
            axes = [axes]
        fig.suptitle("Job Outcomes Comparison", fontsize=14, fontweight="bold")
        for idx, algo in enumerate(algorithm_names):
            result = results_by_algo[algo]
            counts = [
                safe_int(result.get("succeeded_jobs")) or 0,
                safe_int(result.get("failed_jobs")) or 0,
                safe_int(result.get("blocked_jobs")) or 0,
            ]
            axes[idx].pie(
                counts,
                labels=["Succeeded", "Failed", "Blocked"],
                autopct="%1.1f%%",
                colors=["#2ecc71", "#e74c3c", "#95a5a6"],
                startangle=90,
            )
            axes[idx].set_title(algo)
    else:
        fig, ax = plt.subplots(figsize=(max(10, num_algos * 1.5), 6))
        fig.suptitle("Job Outcomes Comparison", fontsize=14, fontweight="bold")
        succeeded = [safe_int(results_by_algo[a].get("succeeded_jobs")) or 0 for a in algorithm_names]
        failed = [safe_int(results_by_algo[a].get("failed_jobs")) or 0 for a in algorithm_names]
        blocked = [safe_int(results_by_algo[a].get("blocked_jobs")) or 0 for a in algorithm_names]

        x = np.arange(num_algos)
        width = 0.6
        ax.bar(x, succeeded, width, label="Succeeded", color="#2ecc71")
        ax.bar(x, failed, width, bottom=succeeded, label="Failed", color="#e74c3c")
        ax.bar(x, blocked, width, bottom=np.array(succeeded) + np.array(failed), label="Blocked", color="#95a5a6")
        ax.set_xlabel("Algorithm")
        ax.set_ylabel("Number of Jobs")
        ax.set_xticks(x)
        ax.set_xticklabels(algorithm_names, rotation=45, ha="right")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart_path = output_dir / "job_outcomes.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    return chart_path


def _generate_machine_utilization_chart(
    results_by_algo: dict[str, dict[str, Any]],
    algorithm_names: list[str],
    colors: list[Any],
    output_dir: Path,
) -> Path | None:
    all_machines_data = {
        algo: parse_nested_json(results_by_algo[algo].get("machines_json", ""))
        for algo in algorithm_names
    }
    if not (all_machines_data and any(all_machines_data.values())):
        return None

    all_machine_names = sorted({name for machines in all_machines_data.values() for name in machines})
    num_algos = len(algorithm_names)
    fig, ax = plt.subplots(figsize=(max(12, len(all_machine_names) * 2), 6))
    x = np.arange(len(all_machine_names))
    width = 0.8 / num_algos

    for idx, algo in enumerate(algorithm_names):
        machines = all_machines_data.get(algo, {})
        utils = [safe_float(machines.get(m, {}).get("utilization")) or 0 for m in all_machine_names]
        offset = (idx - num_algos / 2) * width + width / 2
        ax.bar(x + offset, utils, width, label=algo, color=colors[idx])

    ax.set_xlabel("Machine")
    ax.set_ylabel("Utilization")
    ax.set_title("Machine Utilization Comparison", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(all_machine_names, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    chart_path = output_dir / "machine_utilization.png"
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    return chart_path


def generate_charts(results: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Generate comprehensive comparison charts as PNG files."""
    results_by_algo = {
        result.get("algorithm", ""): result
        for result in results
        if result.get("process_status") == "SUCCESS"
    }
    if len(results_by_algo) < 2:
        return []

    algorithm_names = list(results_by_algo.keys())
    colors = [plt.cm.tab10(i % 10) for i in range(len(algorithm_names))]

    chart_paths = [
        generate_individual_metric_chart(metric_info, results_by_algo, algorithm_names, colors, output_dir)
        for metric_info in COMPARISON_METRICS
    ]
    chart_paths.append(_generate_metrics_grid(results_by_algo, algorithm_names, colors, output_dir))
    chart_paths.append(_generate_job_outcomes_chart(results_by_algo, algorithm_names, output_dir))

    util_chart = _generate_machine_utilization_chart(results_by_algo, algorithm_names, colors, output_dir)
    if util_chart is not None:
        chart_paths.append(util_chart)
    return chart_paths

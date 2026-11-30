"""Publication-ready Gantt chart visualization for quantum circuit scheduling."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as path_effects  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from qsched.paths import CHARTS_DIR  # noqa: E402

DEFAULT_OUTPUT_PATH = CHARTS_DIR / "gantt_chart.png"


def _extract_job_metadata(info: Any) -> tuple[int | None, int | None, float | None, str | None]:
    """Extract (num_qubits, shots, fidelity, status) from ExecutionResult or SchedulerJobInfo."""
    inner = getattr(info, "job_info", None) or getattr(info, "job_information", None)

    num_qubits = getattr(info, "num_qubits", None)
    if num_qubits is None and inner is not None:
        num_qubits = getattr(inner, "num_qubits", None)
        if num_qubits is None and getattr(inner, "circuit", None) is not None:
            num_qubits = getattr(inner.circuit, "num_qubits", None)

    shots = getattr(info, "requested_shots", None) or getattr(info, "shots", None)
    if shots is None and inner is not None:
        shots = getattr(inner, "requested_shots", None) or getattr(inner, "shots", None)

    fidelity = getattr(info, "fidelity", None)
    status = getattr(info, "status", None)
    return num_qubits, shots, fidelity, status


def _extract_machine_qubits(machine_obj: Any) -> int | None:
    """Resolve physical qubit capacity from a MachineCharacteristic or backend object."""
    qubits = getattr(machine_obj, "capacity", None)
    if qubits is None and hasattr(machine_obj, "configuration"):
        try:
            config = machine_obj.configuration()
            qubits = getattr(config, "num_qubits", None)
        except Exception:
            return None
    return qubits


def _format_bar_label(job: dict[str, Any], bar_ratio: float) -> str:
    """Select bar label detail level based on relative horizontal width."""
    if bar_ratio >= 0.22:
        parts = []
        if job["qubits"]:
            parts.append(f"{job['qubits']}Q")
        if job["shots"]:
            parts.append(f"{job['shots']} shots")
        return f"{job['name']} ({', '.join(parts)})" if parts else job["name"]
    if bar_ratio >= 0.12:
        return f"{job['name']} ({job['qubits']}Q)" if job["qubits"] else job["name"]
    if bar_ratio >= 0.06:
        return job["name"]
    return ""


@dataclass
class GanttChart:
    """Modern Gantt chart visualization for quantum circuit scheduling."""

    title: str = "Schedule Gantt Chart"
    x_axis_label: str = "Time (seconds)"
    y_axis_label: str = "Machines"

    # High-contrast, colorblind-friendly palette
    colors: list[str] = field(default_factory=lambda: [
        "#2563EB",
        "#0D9488",
        "#D97706",
        "#7C3AED",
        "#E11D48",
        "#0284C7",
        "#059669",
        "#9333EA",
        "#EA580C",
        "#4F46E5",
    ])
    hatch_patterns: list[str] = field(default_factory=lambda: [
        "/", "\\", "|", "-", "+", "x", "o", "O", ".", "*",
    ])
    show_hatch: bool = False
    show_batch_splits: bool = True
    show_makespan: bool = True
    show_legend: bool = True

    @staticmethod
    def is_dark(hex_color: str) -> bool:
        """Determine if color is dark for optimal text contrast."""
        hex_color = hex_color.lstrip("#")
        r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
        luminance = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
        return luminance < 0.55

    def _collect_drawables(
        self,
        schedule_job: dict[str, Any],
        y_map: dict[str, int],
        color_map: dict[str, str],
        hatch_map: dict[str, str],
    ) -> tuple[list[dict[str, Any]], float]:
        """Convert scheduled/executed jobs into drawable bar descriptors and compute makespan."""
        drawables: list[dict[str, Any]] = []
        overall_end = 0.0

        for name, info in schedule_job.items():
            assigned = getattr(info, "assigned_machine", None)
            start = getattr(info, "scheduled_start_time", None)
            if start is None:
                start = getattr(info, "start_time", None)
            end = getattr(info, "scheduled_end_time", None)
            if end is None:
                end = getattr(info, "end_time", None)

            if assigned not in y_map or start is None or end is None:
                continue

            duration = float(end) - float(start)
            if duration <= 0:
                continue

            num_qubits, shots, fidelity, status = _extract_job_metadata(info)
            drawables.append({
                "y": y_map[assigned],
                "start": float(start),
                "end": float(end),
                "duration": duration,
                "name": name,
                "qubits": num_qubits,
                "shots": shots,
                "fidelity": fidelity,
                "status": status,
                "color": color_map.get(name, "#3B82F6"),
                "hatch": hatch_map.get(name, "") if self.show_hatch else "",
            })
            overall_end = max(overall_end, float(end))

        return drawables, overall_end

    def _collect_batch_segments(self, execution_summary: Any) -> dict[str, list[tuple[float, float, int]]]:
        """Collect per-job batch intervals for drawing dashed batch split markers."""
        segments: dict[str, list[tuple[float, float, int]]] = defaultdict(list)
        if self.show_batch_splits and execution_summary and hasattr(execution_summary, "batches"):
            for batch in execution_summary.batches:
                for jid in batch.job_ids:
                    segments[jid].append((float(batch.start_time), float(batch.end_time), batch.shots))
        return segments

    def _draw_machine_lanes(
        self,
        ax: plt.Axes,
        drawables: list[dict[str, Any]],
        job_batch_segments: dict[str, list[tuple[float, float, int]]],
        overall_end: float,
    ) -> None:
        """Pack concurrent jobs on each machine into non-overlapping lanes and draw bars."""
        jobs_by_machine: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for item in drawables:
            jobs_by_machine[item["y"]].append(item)

        makespan_ref = max(overall_end, 1e-6)
        for mach_y, m_jobs in jobs_by_machine.items():
            m_jobs.sort(key=lambda x: (x["start"], -x["duration"]))
            lanes: list[float] = []
            for job in m_jobs:
                assigned_lane = next(
                    (idx for idx, lane_end in enumerate(lanes) if job["start"] >= lane_end - 1e-9),
                    -1,
                )
                if assigned_lane == -1:
                    assigned_lane = len(lanes)
                    lanes.append(job["end"])
                else:
                    lanes[assigned_lane] = job["end"]
                job["lane"] = assigned_lane

            num_lanes = len(lanes)
            lane_slot = 0.68 / num_lanes
            bar_height = min(0.32, lane_slot * 0.85)
            font_size = max(6.5, min(9.0, 9.0 - (num_lanes - 1) * 0.8))

            for job in m_jobs:
                center_y = mach_y + (job["lane"] - (num_lanes - 1) / 2.0) * lane_slot
                ax.barh(
                    center_y,
                    job["duration"],
                    left=job["start"],
                    height=bar_height,
                    align="center",
                    color=job["color"],
                    edgecolor="#1E293B",
                    linewidth=0.8,
                    hatch=job["hatch"],
                    alpha=0.92,
                    zorder=3,
                )

                segments = job_batch_segments.get(job["name"], [])
                if len(segments) > 1:
                    for _, seg_end, _ in segments[:-1]:
                        ax.vlines(
                            x=seg_end,
                            ymin=center_y - bar_height / 2.0,
                            ymax=center_y + bar_height / 2.0,
                            color="#FFFFFF",
                            linestyle="--",
                            linewidth=1.2,
                            alpha=0.9,
                            zorder=4,
                        )

                self._draw_bar_text(ax, job, center_y, font_size, makespan_ref)

    def _draw_bar_text(
        self,
        ax: plt.Axes,
        job: dict[str, Any],
        center_y: float,
        font_size: float,
        makespan_ref: float,
    ) -> None:
        """Render job label inside wide bars or to the right of very narrow bars."""
        bar_ratio = job["duration"] / makespan_ref
        label = _format_bar_label(job, bar_ratio)
        if label:
            text_color = "#FFFFFF" if self.is_dark(job["color"]) else "#0F172A"
            stroke_color = "#000000" if text_color == "#FFFFFF" else "#FFFFFF"
            text_artist = ax.text(
                job["start"] + job["duration"] / 2.0,
                center_y,
                label,
                va="center",
                ha="center",
                fontsize=font_size,
                fontweight="bold",
                color=text_color,
                zorder=5,
            )
            text_artist.set_path_effects([
                path_effects.withStroke(linewidth=2, foreground=stroke_color, alpha=0.35),
            ])
        elif bar_ratio < 0.06:
            ax.text(
                job["end"] + makespan_ref * 0.01,
                center_y,
                job["name"],
                va="center",
                ha="left",
                fontsize=font_size,
                fontweight="bold",
                color="#1E293B",
                zorder=5,
            )

    def _draw_makespan_marker(self, ax: plt.Axes, overall_end: float, num_machines: int) -> None:
        """Draw vertical makespan line and summary badge."""
        if not (self.show_makespan and overall_end > 0):
            return
        ax.axvline(overall_end, color="#DC2626", linestyle="--", linewidth=1.5, alpha=0.85, zorder=4)
        if overall_end < 0.01:
            ms_text = f"Makespan: {overall_end:.5f}s"
        elif overall_end < 1.0:
            ms_text = f"Makespan: {overall_end:.4f}s"
        else:
            ms_text = f"Makespan: {overall_end:.2f}s"
        ax.text(
            overall_end,
            num_machines - 0.5 + 0.08,
            f" {ms_text} ",
            va="bottom",
            ha="right",
            fontsize=8.5,
            fontweight="bold",
            color="#991B1B",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#FEF2F2", "ec": "#F87171", "lw": 0.9},
            zorder=6,
        )

    def _build_legend_handles(
        self,
        schedule_job: dict[str, Any],
        job_names: list[str],
        color_map: dict[str, str],
    ) -> list[Patch]:
        """Create legend patches with qubit, shot, and fidelity metadata."""
        if not self.show_legend:
            return []

        handles: list[Patch] = []
        for name in job_names:
            info = schedule_job[name]
            inner = getattr(info, "job_info", None) or getattr(info, "job_information", None)
            # Shot shards are drawn directly and cut parents hold overall fidelity; skip merged subcircuits
            if (
                getattr(info, "assigned_machine", None) == "shot_merge"
                and getattr(inner, "parent_job", None) is not None
            ):
                continue

            q, s, fid, _ = _extract_job_metadata(info)
            meta = []
            if q is not None:
                meta.append(f"{q}Q")
            if s is not None:
                meta.append(f"{s} shots")
            if fid is not None:
                meta.append(f"fid: {fid:.3f}")
            label = f"{name} ({', '.join(meta)})" if meta else name
            handles.append(Patch(facecolor=color_map[name], edgecolor="#1E293B", linewidth=0.8, label=label))
        return handles

    def _configure_axes(
        self,
        ax: plt.Axes,
        overall_end: float,
        machines: dict[str, Any],
        machine_names: list[str],
        legend_handles: list[Patch],
    ) -> None:
        """Configure axis bounds, tick formatters, labels, gridlines, and legend."""
        x_max = overall_end * 1.07 if overall_end > 0 else 1.0
        ax.set_xlim(0.0, x_max)
        ax.set_ylim(-0.5, len(machine_names) - 0.5 + 0.22)

        def format_time(val: float, _pos: Any) -> str:
            if abs(val) < 1e-9:
                return "0"
            if x_max < 0.01:
                return f"{val:.4f}"
            if x_max < 0.1:
                return f"{val:.3f}"
            if x_max < 10.0:
                return f"{val:.2f}"
            return f"{val:.1f}"

        ax.xaxis.set_major_formatter(ticker.FuncFormatter(format_time))
        ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=8, min_n_ticks=5))

        num_legend_cols = min(len(legend_handles), 4)
        legend_rows = math.ceil(len(legend_handles) / num_legend_cols) if num_legend_cols > 0 else 1
        title_pad = 22 + (18 * legend_rows if self.show_legend and legend_handles else 0)

        ax.set_title(self.title, pad=title_pad, fontsize=13, fontweight="bold", color="#0F172A")
        ax.set_xlabel(self.x_axis_label, fontweight="bold", fontsize=11, color="#1E293B", labelpad=8)
        ax.set_ylabel(self.y_axis_label, fontweight="bold", fontsize=11, color="#1E293B", labelpad=10)

        ax.set_yticks(range(len(machine_names)))
        y_labels = []
        for key in machine_names:
            machine_obj = machines[key]
            m_name = getattr(machine_obj, "name", key)
            qubits = _extract_machine_qubits(machine_obj)
            y_labels.append(f"{m_name}\n({qubits} qubits)" if qubits is not None else m_name)
        ax.set_yticklabels(y_labels, fontsize=10, fontweight="bold", color="#1E293B")

        ax.grid(True, axis="x", linestyle="--", linewidth=0.7, alpha=0.6, color="#CBD5E1", zorder=2)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.spines["left"].set_color("#94A3B8")
        ax.spines["bottom"].set_color("#94A3B8")

        if self.show_legend and legend_handles:
            ax.legend(
                handles=legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, 1.13 + 0.03 * (legend_rows - 1)),
                ncol=num_legend_cols,
                frameon=True,
                facecolor="#F8FAFC",
                edgecolor="#CBD5E1",
                fontsize=8.5,
                handlelength=1.2,
                handleheight=0.8,
            )

    def display(
        self,
        schedule_job: dict[str, Any],
        machines: dict[str, Any],
        output_path: str | Path = DEFAULT_OUTPUT_PATH,
        execution_summary: Any = None,
    ) -> None:
        """Render and save the schedule Gantt chart PNG."""
        if not schedule_job or not machines:
            return

        plt.rcParams.update({
            "font.size": 10,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.8,
        })

        machine_names = sorted(machines.keys())
        y_map = {name: idx for idx, name in enumerate(machine_names)}
        job_names = sorted(schedule_job.keys())
        color_map = {n: self.colors[i % len(self.colors)] for i, n in enumerate(job_names)}
        hatch_map = {n: self.hatch_patterns[i % len(self.hatch_patterns)] for i, n in enumerate(job_names)}

        drawables, overall_end = self._collect_drawables(schedule_job, y_map, color_map, hatch_map)
        if not drawables:
            return

        if execution_summary and getattr(execution_summary, "makespan", None):
            overall_end = max(overall_end, float(execution_summary.makespan))

        job_batch_segments = self._collect_batch_segments(execution_summary)
        fig, ax = plt.subplots(figsize=(11.5, max(4.0, 1.25 * len(machine_names) + 1.8)))

        for idx in range(len(machine_names)):
            ax.axhspan(idx - 0.5, idx + 0.5, facecolor="#F8FAFC" if idx % 2 == 0 else "#FFFFFF", edgecolor="none", zorder=0)
            if idx > 0:
                ax.axhline(idx - 0.5, color="#E2E8F0", linewidth=0.8, linestyle="-", zorder=1)

        self._draw_machine_lanes(ax, drawables, job_batch_segments, overall_end)
        self._draw_makespan_marker(ax, overall_end, len(machine_names))
        legend_handles = self._build_legend_handles(schedule_job, job_names, color_map)
        self._configure_axes(ax, overall_end, machines, machine_names, legend_handles)

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Gantt chart saved to: {out}")

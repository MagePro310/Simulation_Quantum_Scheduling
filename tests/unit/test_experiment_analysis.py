"""experiments/analysis/summarize.py and analysis_stats.py: a run that timed out or lost jobs never ranks well for it."""

import csv
import sys

import pytest

from qsched.paths import EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "analysis"))  # the analysis scripts import each other by module name
import analysis_stats
import summarize

COLUMNS = [
    "run_id", "process_status", "experiment", "scenario", "benchmark", "factors", "seed", "algorithm",
    "succeeded_jobs", "failed_jobs", "blocked_jobs", "rejected_jobs",
    *(m for m in summarize.METRICS if m != "success_rate"),
]


def _run_id(algorithm, seed):
    return f"e__S1__ghz__base__s{seed}__{algorithm}"  # run_experiments.py's format


def _row(algorithm, seed, *, makespan, fidelity, latency, failed=0, rejected=0):
    return {
        "run_id": _run_id(algorithm, seed), "process_status": "SUCCESS", "experiment": "e", "scenario": "S1",
        "benchmark": "ghz", "factors": "{}", "seed": str(seed), "algorithm": algorithm,
        "succeeded_jobs": str(4 - failed), "failed_jobs": str(failed), "blocked_jobs": "0",
        "rejected_jobs": str(rejected), "makespan": str(makespan), "average_turnaround_time": str(makespan / 2),
        "average_fidelity": str(fidelity), "schedule_latency": str(latency),
    }


@pytest.fixture
def rows(tmp_path):
    """A and B finish every job; Lossy loses one in seeds 1-2 and looks best on what survived.

    In seed 3 every algorithm has one job rejected by PreSchedule, which is not a loss.
    """
    runs = []
    for seed in (1, 2, 3, 4):
        rejected = 1 if seed == 3 else 0
        runs += [
            _row("A", seed, makespan=10 + seed, fidelity=0.80, latency=0.2, failed=rejected, rejected=rejected),
            _row("B", seed, makespan=12 + seed, fidelity=0.70, latency=0.3, failed=rejected, rejected=rejected),
            _row(
                "Lossy", seed, makespan=1.0 if seed <= 2 else 11 + seed, fidelity=0.99 if seed <= 2 else 0.75,
                latency=0.1, failed=(1 if seed <= 2 else 0) + rejected, rejected=rejected,
            ),
        ]
    return _load(tmp_path, runs)


def _failed(algorithm, seed, error):
    """A run without a result, as run_experiments.py writes it: no metrics, seed 0 (before the seed coordinate)."""
    row = dict.fromkeys(COLUMNS, "")
    row.update({
        "run_id": _run_id(algorithm, seed), "process_status": "FAILED", "error_message": error,
        "experiment": "e", "scenario": "S1", "benchmark": "ghz", "factors": "{}", "seed": "0", "algorithm": algorithm,
    })
    return row


def _load(tmp_path, runs):
    path = tmp_path / "runs.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[*COLUMNS, "error_message"], restval="0")
        writer.writeheader()
        writer.writerows(runs)
    return summarize.load(path)


@pytest.fixture
def with_timeout(tmp_path):
    """A, B and Slow over seeds 1-4: Slow times out in seed 1, B crashes in seed 2."""
    runs = []
    for seed in (1, 2, 3, 4):
        runs.append(_row("A", seed, makespan=10, fidelity=0.8, latency=0.2))
        if seed == 2:
            runs.append(_failed("B", seed, "exit code 1; see logs/x.log"))
        else:
            runs.append(_row("B", seed, makespan=12, fidelity=0.7, latency=0.3))
        if seed == 1:
            runs.append(_failed("Slow", seed, "timeout (1800s)"))
        else:
            runs.append(_row("Slow", seed, makespan=11, fidelity=0.75, latency=0.1))
    return _load(tmp_path, runs)


def _find(rows, algorithm, seed):
    return next(r for r in rows if r["algorithm"] == algorithm and r["seed"] == str(seed))


def test_a_run_that_lost_jobs_has_no_outcome_metrics_but_keeps_its_costs(rows):
    lossy = _find(rows, "Lossy", 1)
    assert lossy["incomplete"]
    assert lossy["makespan"] == lossy["average_fidelity"] == lossy["average_turnaround_time"] == ""
    assert lossy["schedule_latency"] == "0.1"
    # A rejection is shared by every algorithm, so it doesn't make a run incomplete
    assert not _find(rows, "A", 3)["incomplete"] and _find(rows, "A", 3)["makespan"] == "13"
    assert not _find(rows, "Lossy", 3)["incomplete"]


def test_summary_means_cover_complete_runs_and_count_the_others(rows):
    cell = next(r for r in summarize.summarize(rows) if r["algorithm"] == "Lossy")
    assert cell["incomplete_runs"] == 2
    assert cell["makespan_mean"] == pytest.approx((14 + 15) / 2)  # seeds 3 and 4 only


def test_friedman_ranks_place_an_incomplete_run_last_on_outcome_metrics(rows):
    makespan = next(r for r in summarize.rank(rows) if r["group"] == "all" and r["metric"] == "makespan")
    # Seeds 1-2: Lossy last (3); seeds 3-4: A 1, Lossy 2, B 3
    assert makespan["seeds"] == 4
    assert makespan["rank_Lossy"] == pytest.approx((3 + 3 + 2 + 2) / 4)
    assert makespan["rank_A"] == pytest.approx((1 + 1 + 1 + 1) / 4)

    fidelity = analysis_stats.friedman_nemenyi(
        analysis_stats.build_metric_table(rows, ["A", "B", "Lossy"], "average_fidelity", for_ranking=True),
        lower_is_better=False, alpha=0.05,
    )
    assert fidelity["blocks"] == 4
    assert list(fidelity["ranks"]) == pytest.approx([1.0, (2 + 2 + 3 + 3) / 4, (3 + 3 + 2 + 2) / 4])


def test_cost_metrics_rank_an_incomplete_run_on_its_real_value(rows):
    latency = next(r for r in summarize.rank(rows) if r["group"] == "all" and r["metric"] == "schedule_latency")
    assert latency["rank_Lossy"] == 1.0


def test_wilcoxon_leaves_out_and_counts_the_instances_a_side_did_not_complete(rows):
    records = analysis_stats.run_wilcoxon(rows, [["Lossy", "A"]], alpha=0.05)
    makespan = next(r for r in records if r["level"] == "all" and r["metric"] == "makespan")
    assert makespan["n"] == 2
    assert (makespan["A_incomplete"], makespan["B_incomplete"]) == (2, 0)
    latency = next(r for r in records if r["level"] == "all" and r["metric"] == "schedule_latency")
    assert (latency["n"], latency["A_incomplete"]) == (4, 0)


def test_a_timed_out_run_is_kept_in_its_own_block_and_a_crashed_one_is_left_out(with_timeout):
    slow = _find(with_timeout, "Slow", 1)  # seed recovered from the run id, not runs.csv's 0
    assert slow["timed_out"] and slow["makespan"] == slow["schedule_latency"] == ""
    assert not any(r["algorithm"] == "B" and r["seed"] in ("0", "2") for r in with_timeout)
    cell = next(r for r in summarize.summarize(with_timeout) if r["algorithm"] == "Slow")
    assert (cell["timed_out_runs"], cell["incomplete_runs"]) == (1, 0)
    assert cell["schedule_latency_mean"] == pytest.approx(0.1)


@pytest.mark.parametrize("metric", ["makespan", "average_fidelity", "schedule_latency", "success_rate"])
def test_a_timed_out_run_ranks_last_on_every_metric(with_timeout, metric):
    ranked = next(r for r in summarize.rank(with_timeout) if r["group"] == "all" and r["metric"] == metric)
    assert ranked["seeds"] == 3  # seed 2 is left out: B crashed there
    table = analysis_stats.build_metric_table(with_timeout, ["A", "B", "Slow"], metric, for_ranking=True)
    assert len(table) == 3
    worst_in_seed_1 = 3.0
    other_seeds = {"makespan": 2.0, "average_fidelity": 2.0, "schedule_latency": 1.0, "success_rate": 2.0}[metric]
    assert ranked["rank_Slow"] == pytest.approx((worst_in_seed_1 + 2 * other_seeds) / 3)


def test_wilcoxon_counts_a_timed_out_instance_on_every_metric(with_timeout):
    records = analysis_stats.run_wilcoxon(with_timeout, [["Slow", "A"]], alpha=0.05)
    latency = next(r for r in records if r["level"] == "all" and r["metric"] == "schedule_latency")
    assert (latency["n"], latency["A_incomplete"], latency["B_incomplete"]) == (3, 1, 0)


def _effect(scenario, algorithm, metric, n, mean_setting, mean_default, p):
    return {
        "experiment": "opt", "scenario": scenario, "benchmark": "ghz",
        "setting": '{"execution.optimization_level": 0}', "default": '{"execution.optimization_level": 1}',
        "metric": metric, "algorithm": algorithm, "n": n,
        "mean_setting": mean_setting, "mean_default": mean_default, "p": p,
    }


def test_factor_sensitivity_pools_panels_and_signs_improvement_by_metric_direction():
    effects = [
        _effect("S1", "FFD", "makespan", 2, 12.0, 10.0, 0.01),  # pooled: (24 + 6) / (20 + 10)
        _effect("S2", "FFD", "makespan", 1, 6.0, 10.0, 0.5),
        _effect("S1", "FFD", "average_fidelity", 3, 0.9, 0.8, 0.01),
        _effect("S1", "LPT", "crosstalk_exposure", 3, 0.0, 0.0, 1.0),  # never multi-programmed
    ]
    records = {(r["algorithm"], r["metric"]): r for r in analysis_stats.factor_sensitivity(effects, alpha=0.05)}

    makespan = records[("FFD", "makespan")]
    assert (makespan["n"], makespan["panels"], makespan["panels_p_below_alpha"]) == (3, 2, 1)
    assert makespan["relative_change"] == pytest.approx(0.0)
    fidelity = records[("FFD", "average_fidelity")]
    assert fidelity["relative_change"] == pytest.approx(0.125)
    assert fidelity["improvement"] == pytest.approx(0.125)  # higher fidelity is better
    assert records[("LPT", "crosstalk_exposure")]["relative_change"] == 0.0
    slower = analysis_stats.factor_sensitivity([_effect("S1", "FFD", "makespan", 1, 11.0, 10.0, 1.0)], 0.05)[0]
    assert slower["improvement"] == pytest.approx(-0.1)  # longer makespan is worse


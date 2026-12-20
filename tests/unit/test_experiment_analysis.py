"""experiments/analysis/: a run that timed out or lost jobs never ranks well for it, and a
prediction is confirmed only if the outcome and its mechanism both change as it says."""

import csv
import json
import sys

import pytest

from qsched.paths import EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "analysis"))  # the analysis scripts import each other by module name
import analysis_stats
import generalise
import mechanisms
import strengths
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
    """A run without a result, as collect.py writes it: its coordinates, no metrics."""
    row = dict.fromkeys(COLUMNS, "")
    row.update({
        "run_id": _run_id(algorithm, seed), "process_status": "FAILED", "error_message": error,
        "experiment": "e", "scenario": "S1", "benchmark": "ghz", "factors": "{}", "seed": str(seed), "algorithm": algorithm,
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
    slow = _find(with_timeout, "Slow", 1)
    assert slow["timed_out"] and slow["makespan"] == slow["schedule_latency"] == ""
    assert not any(r["algorithm"] == "B" and r["seed"] == "2" for r in with_timeout)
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



# ---------------------------------------------------------------- cases and predictions

KAPPA = "execution.crosstalk_factor"
STUDY = {"defaults": {}, "machine_sets": {"pair": ["FakeVigoV2", "FakeQuitoV2"]}}  # Quito has the higher errors
DECISIONS = {"one": ["RoundRobin", "A"], "two": ["B", "C"]}
ORDER = ["RoundRobin", "A", "B", "C"]
CASES = [
    {"name": "base", "scenario": "base", "benchmark": "ghz"},
    {"name": "more", "scenario": "more", "benchmark": "ghz", "reference": "base"},
    {"name": "noisy", "scenario": "base", "benchmark": "ghz", "reference": "base", "factors": {KAPPA: 5.0}},
]


def _case_rows(scenario, makespans, seeds=12, jobs_per_batch=None, factors=None):
    """Runs of one case; an algorithm whose makespan is None timed out in every seed."""
    rows = []
    for seed in range(1, seeds + 1):
        for a, value in makespans.items():
            jobs = (jobs_per_batch or {}).get(a, 1)
            batches = [{
                "machine_name": "fake_vigo", "job_ids": [f"j{i}" for i in range(jobs)], "shots": 10, "start_time": 0.0,
                "end_time": 1.0, "logical_qubits": 2, "status": "SUCCEEDED", "qubit_time": None, "two_qubit_gates": 3,
            }]
            rows.append({
                "run_key": f"{scenario}{factors}{a}{seed}", "experiment": "e", "scenario": scenario, "benchmark": "ghz",
                "factors": json.dumps(factors or {}), "seed": str(seed), "algorithm": a, "machine_set": "pair",
                "min_qubits": "2", "max_qubits": "5", "num_jobs": "6",
                "timed_out": value is None, "incomplete": False,
                **dict.fromkeys(strengths.REPORTED, "" if value is None else "1"),
                "makespan": "" if value is None else str(value * (1 + seed / 100)),
                "batches_json": json.dumps(batches),
            })
    return rows


def _expect(who, direction, through_direction, case="more"):
    entry = {"who": [who], "metric": "makespan", "direction": direction, "through": {"jobs_per_batch": through_direction}}
    return [{**c, "expect": [entry]} if c["name"] == case else c for c in CASES]


def _verdict(rows, cases):
    tested = mechanisms.predictions(cases, DECISIONS, ORDER, mechanisms.index_rows(rows, STUDY), STUDY, alpha=0.05)
    return tested[0]["verdict"], tested[0]["change"]


def _ranked(rows):
    return strengths.strengths(mechanisms.index_rows(rows, STUDY), ORDER, CASES, STUDY, alpha=0.05)


def _makespan(records, case, algorithm):
    return next(r for r in records if (r["case"], r["algorithm"], r["metric"]) == (case, algorithm, "makespan"))


def test_strengths_rank_each_case_and_report_the_shift_against_the_reference():
    records = _ranked(
        _case_rows("base", {"A": 10, "B": 20, "C": None}) + _case_rows("base", {"A": 30, "B": 20, "C": None}, factors={KAPPA: 5.0})
    )
    assert _makespan(records, "base", "A")["rank"] == 1 and _makespan(records, "base", "A")["rank_shift"] == ""
    assert _makespan(records, "noisy", "A")["rank_shift"] == 1 and _makespan(records, "noisy", "B")["rank_shift"] == -1
    slow = _makespan(records, "base", "C")
    assert slow["rank"] == 3 and slow["timed_out_runs"] == 12 and slow["gap_to_best"] == ""
    assert [a for a in "ABC" if _makespan(records, "base", a)["top_group"]] == ["A"]


@pytest.mark.parametrize("seeds", [1, 3])
def test_with_few_seeds_nobody_leaves_the_top_group_and_nothing_is_confirmed(seeds):
    rows = _case_rows("base", {"RoundRobin": 10, "B": 10, "C": 10}, seeds) + _case_rows("more", {"RoundRobin": 10, "B": 5, "C": 5}, seeds)
    assert all(r["top_group"] for r in _ranked(rows) if r["metric"] == "makespan")
    assert _verdict(rows, _expect("two", "better", "up"))[0] == "too few seeds"


def test_a_run_that_two_experiments_use_counts_once():
    rows = _case_rows("base", {"A": 10, "B": 20, "C": 30})
    again = [{**r, "experiment": "f", "factors": json.dumps({KAPPA: 2.0})} for r in rows]  # 2.0 is the default
    assert {r["seeds"] for r in _ranked(rows + again)} == {12}


@pytest.mark.parametrize(("makespan", "jobs", "verdict"), [
    (5, 2, "confirmed"),
    (5, 1, "right outcome, other cause"),
    (10, 2, "no effect shown"),
    (20, 2, "contradicted"),
])
def test_a_prediction_needs_its_outcome_and_its_mechanism(makespan, jobs, verdict):
    """B and C should halve their makespan by sharing machines."""
    rows = _case_rows("base", {"RoundRobin": 10, "B": 10, "C": 10}) + _case_rows(
        "more", {"RoundRobin": 10, "B": makespan, "C": makespan}, jobs_per_batch={"B": jobs, "C": jobs}
    )
    found, change = _verdict(rows, _expect("two", "better", "up"))
    assert found == verdict
    assert change == pytest.approx(makespan / 10 - 1)


def test_another_workload_is_compared_through_round_robin_and_another_setting_directly():
    """Four times the work takes everyone four times as long: no effect on an algorithm."""
    base = _case_rows("base", {"RoundRobin": 10, "B": 10, "C": 10})
    longer = {"RoundRobin": 40, "B": 40, "C": 40}
    assert _verdict(base + _case_rows("more", longer), _expect("two", "same", "same")) == ("confirmed", pytest.approx(0.0))
    noisy = _case_rows("base", longer, factors={KAPPA: 5.0})
    assert _verdict(base + noisy, _expect("two", "same", "same", case="noisy")) == ("contradicted", pytest.approx(3.0))


def test_an_algorithm_that_never_finishes_a_case_is_left_out_of_its_group():
    rows = _case_rows("base", {"RoundRobin": 10, "B": 10, "C": 10}) + _case_rows(
        "more", {"RoundRobin": 10, "B": 5, "C": None}, jobs_per_batch={"B": 2}
    )
    index = mechanisms.index_rows(rows, STUDY)
    tested = mechanisms.predictions(_expect("two", "better", "up"), DECISIONS, ORDER, index, STUDY, alpha=0.05)[0]
    assert (tested["algorithms"], tested["verdict"]) == (1, "confirmed")


def test_mechanisms_of_a_run():
    batches = [
        {"machine_name": "fake_vigo", "job_ids": ["a", "b"], "shots": 10, "start_time": 0.0, "end_time": 1.0,
         "logical_qubits": 4, "status": "SUCCEEDED", "two_qubit_gates": 6},
        {"machine_name": "fake_quito", "job_ids": ["c"], "shots": 10, "start_time": 0.0, "end_time": 2.0,
         "logical_qubits": 3, "status": "SUCCEEDED", "qubit_time": 4.0, "two_qubit_gates": 3},
        {"machine_name": "fake_quito", "job_ids": ["d"], "shots": 10, "start_time": 2.0, "end_time": 3.0,
         "logical_qubits": 0, "status": "FAILED", "two_qubit_gates": 9},
    ]
    row = {"batches_json": json.dumps(batches), "machine_set": "pair", "crosstalk_exposure": "0.5", "total_cutting_overhead": "9"}
    found = mechanisms.mechanisms_of(row, STUDY)
    assert found["jobs_per_batch"] == 1.5 and found["busiest_batches"] == 1
    assert found["best_machine_share"] == 0.5  # 4 of 8 qubit-seconds on Vigo
    assert found["gates_per_job"] == 3.0 and found["cutting_overhead"] == 9.0
    vigo, quito = (mechanisms.machine_error(m)[1] for m in STUDY["machine_sets"]["pair"])
    assert vigo < found["used_error"] < quito
    assert mechanisms.mechanisms_of({**row, "timed_out": True}, STUDY) == {}


def test_the_cases_of_a_composite_scenario_predict_its_ranking():
    def ranked(case, order):
        return [{"case": case, "metric": m, "algorithm": a, "rank": i} for m in mechanisms.OUTCOMES for i, a in enumerate(order)]

    cells = [{"name": "both/ghz", "scenario": "both", "benchmark": "ghz"}]
    records = ranked("one", "ABCD") + ranked("two", "BADC") + ranked("both/ghz", "BADC")
    found = generalise.cross_predictions(records, cells, {"both": ["one", "two"]})
    assert {r["metric"] for r in found} == set(mechanisms.OUTCOMES)
    assert all(0 < r["tau_first_only"] < r["kendall_tau"] < 1 for r in found)


def test_moderators_recover_the_feature_a_gain_depends_on():
    """B gains in proportion to the load; every other feature varies without effect."""
    rows, cells = [], []
    for i, (jobs, high) in enumerate([(3, 3), (6, 3), (12, 3), (24, 3), (3, 5), (6, 5), (12, 5), (24, 5), (6, 7), (12, 7)]):
        load = jobs * (2 + high) / 2 / 10
        cells.append({"name": f"c{i}", "scenario": f"c{i}", "benchmark": "ghz"})
        rows += [
            {**r, "num_jobs": str(jobs), "max_qubits": str(high)}
            for r in _case_rows(f"c{i}", {"RoundRobin": 10, "B": 10 * 2.718281828 ** (-0.1 * load)}, seeds=2)
        ]
    found = generalise.moderators(mechanisms.index_rows(rows, STUDY), cells, ORDER, STUDY)
    b = next(r for r in found if (r["algorithm"], r["metric"]) == ("B", "makespan"))
    assert b["cells"] == 10 and b["r2"] == pytest.approx(1.0)
    assert b["b_qubit_load"] < -0.05 and abs(b["b_pair_fit_share"]) + abs(b["b_must_cut_share"]) < 1e-9


def test_moderators_leave_out_a_feature_that_does_not_vary():
    """No cell has a job that must be cut, as for an algorithm that lost jobs wherever one had."""
    rows, cells = [], []
    for i, jobs in enumerate((3, 6, 9, 12, 18, 24)):
        cells.append({"name": f"c{i}", "scenario": f"c{i}", "benchmark": "ghz"})
        rows += [{**r, "num_jobs": str(jobs), "max_qubits": "3"} for r in _case_rows(f"c{i}", {"RoundRobin": 10, "B": 10 - i}, seeds=1)]
    found = generalise.moderators(mechanisms.index_rows(rows, STUDY), cells, ORDER, STUDY)
    b = next(r for r in found if (r["algorithm"], r["metric"]) == ("B", "makespan"))
    assert b["b_must_cut_share"] == "" and b["b_qubit_load"] < 0


def test_the_report_names_the_leaders_the_verdicts_and_the_timeouts():
    cases = _expect("two", "better", "up", case="noisy")
    rows = _case_rows("base", {"A": 10, "B": 20, "C": 30}) + _case_rows("base", {"A": 30, "B": 20, "C": None}, factors={KAPPA: 5.0})
    index = mechanisms.index_rows(rows, STUDY)
    records = strengths.strengths(index, ORDER, cases, STUDY, 0.05)
    tested = mechanisms.predictions(cases, DECISIONS, ORDER, index, STUDY, 0.05)
    text = strengths.report(records, tested, mechanisms.case_mechanisms(cases, ORDER, index, STUDY), ORDER, cases, DECISIONS)
    assert next(line for line in text.splitlines() if line.startswith("| noisy | base |") and "B (1.0)" in line)
    assert "**no effect shown**" in text and "C in noisy (12)" in text

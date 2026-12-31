"""experiments/analysis/: a run that timed out or lost jobs never ranks well for it, and a
prediction is confirmed only if the outcome and its mechanism both change as it says."""

import csv
import json
import sys

import numpy as np
import pytest

from qsched.paths import EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "analysis"))  # the analysis scripts import each other by module name
import analysis_plots
import analysis_stats
import cells
import generalise
import mechanisms
import placement
import proxies
import scenario_tables
import stability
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


def test_a_setting_that_slows_everyone_down_is_compared_through_round_robin_if_the_case_says_so():
    rows = _case_rows("base", {"RoundRobin": 10, "B": 10, "C": 10})
    rows += _case_rows("base", {"RoundRobin": 40, "B": 80, "C": 80}, factors={KAPPA: 5.0})
    cases = [{**c, "relative": True} if c["name"] == "noisy" else c for c in _expect("two", "worse", "same", case="noisy")]
    assert _verdict(rows, cases) == ("confirmed", pytest.approx(1.0))  # twice RoundRobin's time, not eight times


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
    assert found["load_imbalance"] == pytest.approx(2.0 / 1.5) and found["batch_shots"] == 10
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


def _grid(ranking_of):
    """Records and cells of 2 scenarios x 2 families, each ranked in the order `ranking_of` gives."""
    cells = [{"name": f"{s}/{f}", "scenario": s, "benchmark": f} for s in ("s1", "s2") for f in ("ghz", "dj")]
    records = [
        {"case": c["name"], "metric": m, "algorithm": a, "rank": i}
        for c in cells for m in mechanisms.OUTCOMES for i, a in enumerate(ranking_of(c["scenario"], c["benchmark"]))
    ]
    return records, cells


@pytest.mark.parametrize(("ranking_of", "source", "moved"), [
    (lambda s, f: "ABCD", "algorithm", None),
    (lambda s, f: "ABCD" if s == "s1" else "DCBA", "algorithm x scenario", "s1 - s2"),
    (lambda s, f: "ABCD" if f == "ghz" else "DCBA", "algorithm x family", "ghz - dj"),
    (lambda s, f: "ABCD" if (s == "s1") == (f == "ghz") else "DCBA", "rest", None),
])
def test_the_variation_of_the_ranks_goes_to_what_changes_them(ranking_of, source, moved):
    found = [r for r in generalise.rank_variation(*_grid(ranking_of)) if r["metric"] == "makespan"]
    shares = {r["between"]: r["value"] for r in found if r["measure"] == "share"}
    assert shares.pop(source) == pytest.approx(1.0) and list(shares.values()) == pytest.approx([0.0] * 3)
    taus = {r["between"]: r["value"] for r in found if r["measure"] == "kendall_tau"}
    assert set(taus) == {"s1 - s2", "ghz - dj"}
    if moved:
        assert taus[moved] == pytest.approx(-1.0)


def test_the_variation_of_the_ranks_needs_every_scenario_with_every_family():
    records, cells = _grid(lambda s, f: "ABCD")
    assert generalise.rank_variation(records, cells[:-1]) == []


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


def test_the_decision_heatmap_names_every_leader_and_skips_what_did_not_run(tmp_path):
    rows = _case_rows("base", {"RoundRobin": 10, "A": 10, "B": 20}) + _case_rows("more", {"RoundRobin": 10, "A": 5, "B": 20})
    records, decisions = _ranked(rows), {**DECISIONS, "three": ["D"]}
    drawn = strengths.decision_ranks(records, decisions)
    assert {r["case"] for r in drawn} == {"base"}  # "more" is not a case of part A
    makespan = next(r for r in drawn if r["metric"] == "makespan")
    assert makespan["ranks"] == {"one": 1.5, "two": 3.0}
    assert (makespan["leaders"], makespan["leader_rank"], makespan["top_group"]) == (["RoundRobin", "A"], 1.5, 2)
    strengths.draw_decisions(drawn, list(decisions), tmp_path / "decision_ranks")
    assert {p.name for p in tmp_path.iterdir()} == {"decision_ranks.pdf", "decision_ranks.png"}
    assert strengths.decision_ranks(records, {}) == []


def _tau(experiment, scenario, benchmark, setting, makespan, fidelity):
    row = {"experiment": experiment, "scenario": scenario, "benchmark": benchmark, "setting": json.dumps(setting)}
    return [{**row, "metric": m, "kendall_tau": str(t)} for m, t in (("makespan", makespan), ("average_fidelity", fidelity))]


def test_a_stability_row_pools_its_panels_and_shows_the_smallest_tau(tmp_path):
    cut_type, sizes = "scheduling.cut_type", "scheduling.cutting_policy"
    shots, overhead = "workload.generator.shots", "execution.batch_overhead"
    study = {"composites": {"mixed": [], "mixed_cut": []}, "experiments": [
        {"name": "composite_costs", "scenarios": ["mixed", "mixed_cut"], "benchmarks": ["ghz"]},
        {"name": "job_shots", "scenarios": ["narrow", "many_jobs"], "benchmarks": ["ghz"]},
        {"name": "cutting", "scenarios": ["oversized"], "benchmarks": ["ghz", "dj"]},
    ]}
    records = [
        *_tau("composite_costs", "mixed", "ghz", {overhead: 1.8, shots: [256, 1024, 4096]}, 0.7, 0.8),
        *_tau("composite_costs", "mixed_cut", "ghz", {overhead: 1.8, shots: [256, 1024, 4096]}, 0.5, 0.9),
        *_tau("job_shots", "many_jobs", "ghz", {shots: [256, 1024, 4096]}, 0.9, 0.9),
        *_tau("job_shots", "narrow", "ghz", {shots: [256, 1024, 4096]}, 0.8, 1.0),
        *_tau("cutting", "oversized", "dj", {cut_type: "gate", sizes: "half"}, 0.5, 0.4),
        *_tau("cutting", "oversized", "dj", {cut_type: "wire", sizes: "greedy"}, 0.7, 0.3),
        *_tau("cutting", "oversized", "ghz", {cut_type: "wire", sizes: "half"}, 0.6, 0.5),
    ]
    rows = stability.stability_rows(records, study)
    assert [(r["part"], r["setting"], r["where"], r["makespan"], r["average_fidelity"]) for r in rows] == [
        ("C", "gate cuts, half", "oversized · dj", 0.5, 0.4),
        ("C", "wire cuts", "oversized · ghz, dj", 0.6, 0.3),  # wire cuts take no sizes: one row
        ("I", "256–4096 shots", "narrow, many_jobs · ghz", 0.8, 0.9),
        ("I", "both", "E (2 cells) · all four", 0.5, 0.8),
    ]
    stability.draw_stability(rows, tmp_path / "rank_stability")
    assert {p.name for p in tmp_path.iterdir()} == {"rank_stability.pdf", "rank_stability.png"}


PACKERS = {"P1": 1, "P2": 2, "P3": 3, "P4": 4, "P5": 5, "P6": 6}  # jobs per batch


def _agreement(rows):
    """The rows that pool the scenarios of an experiment."""
    records = proxies.proxy_agreement(mechanisms.index_rows(rows, STUDY), STUDY, 0.05)
    return {(r["proxy"], r["outcome"], r["experiment"]): r for r in records if r["scenario"] == "all"}


def test_a_proxy_that_orders_every_block_as_measured_agrees_in_all_of_them():
    """Denser packing gives a shorter makespan in every seed, as the proxy is read."""
    rows = _case_rows("base", {a: 10 / n for a, n in PACKERS.items()}, seeds=4, jobs_per_batch=PACKERS)
    found = _agreement(rows)[("jobs_per_batch", "makespan", "all")]
    assert found["blocks"] == 4 and found["tau_mean"] == pytest.approx(1.0)
    assert (found["agree"], found["against"]) == (1.0, 0.0)
    assert found == {**_agreement(rows)[("jobs_per_batch", "makespan", "e")], "experiment": "all"}


def test_a_proxy_read_the_wrong_way_round_is_counted_against():
    rows = _case_rows("base", {a: 10 * n for a, n in PACKERS.items()}, seeds=3, jobs_per_batch=PACKERS)
    found = _agreement(rows)[("jobs_per_batch", "makespan", "all")]
    assert found["tau_mean"] == pytest.approx(-1.0) and (found["agree"], found["against"]) == (0.0, 1.0)


def test_a_proxy_that_reverses_in_one_scenario_shows_there_and_cancels_in_the_pooled_row():
    rows = _case_rows("base", {a: 10 / n for a, n in PACKERS.items()}, seeds=3, jobs_per_batch=PACKERS)
    rows += _case_rows("noisy", {a: 10 * n for a, n in PACKERS.items()}, seeds=3, jobs_per_batch=PACKERS)
    records = proxies.proxy_agreement(mechanisms.index_rows(rows, STUDY), STUDY, 0.05)
    tau = {r["scenario"]: r["tau_mean"] for r in records if (r["proxy"], r["outcome"], r["experiment"]) == ("jobs_per_batch", "makespan", "e")}
    assert tau == pytest.approx({"all": 0.0, "base": 1.0, "noisy": -1.0})


def test_blocks_without_spread_or_with_too_few_complete_runs_are_left_out():
    """Every schedule has the same batches, so no proxy separates them; one seed loses two runs."""
    rows = _case_rows("base", {a: 10 + i for i, a in enumerate(PACKERS)}, seeds=2)
    for row in rows:
        row["cluster_qubit_utilization"] = str(1 / float(row["makespan"]))  # higher for a shorter schedule
    for row in rows[:2]:
        row["timed_out"] = True
    found = _agreement(rows)
    assert ("jobs_per_batch", "makespan", "all") not in found
    assert found[("cluster_qubit_utilization", "makespan", "all")]["blocks"] == 1  # seed 1 kept 4 of 6 runs


def test_success_probability_shares_a_batch_between_its_jobs():
    batches = [
        {"machine_name": "fake_vigo", "job_ids": ["a", "b"], "shots": 10, "start_time": 0.0, "end_time": 1.0,
         "logical_qubits": 4, "status": "SUCCEEDED", "two_qubit_gates": 6},
        {"machine_name": "fake_quito", "job_ids": ["c"], "shots": 10, "start_time": 0.0, "end_time": 1.0,
         "logical_qubits": 2, "status": "SUCCEEDED", "two_qubit_gates": 3},
        {"machine_name": "fake_quito", "job_ids": ["d"], "shots": 10, "start_time": 1.0, "end_time": 2.0,
         "logical_qubits": 2, "status": "FAILED", "two_qubit_gates": 3},
    ]
    row = {"batches_json": json.dumps(batches), "machine_set": "pair"}
    (_, vigo_gate, vigo_read), (_, quito_gate, quito_read) = map(mechanisms.machine_errors, STUDY["machine_sets"]["pair"])
    alone = (1 - quito_gate) ** 3 * (1 - quito_read) ** 2
    shared = (1 - vigo_gate) ** 3 * (1 - vigo_read) ** 2  # half of the batch's gates and qubits
    assert proxies.success_probability(row, STUDY) == pytest.approx((2 * shared + alone) / 3)


def test_the_overall_score_is_the_share_of_the_fronts_area():
    # fast and poor, slow and good, in between on the front, and one the middle one dominates
    makespan = np.array([[1.0, 4.0, 2.0, 2.0]])
    fidelity = np.array([[0.5, 0.9, 0.8, 0.6]])
    scores = analysis_stats.hypervolume_scores(makespan, fidelity)
    # speeds 1, 0, 1/2, 1/2 and qualities 0, 1, 3/4, 1/4: the front covers 1/2 x 3/4
    assert scores[0] == pytest.approx([0.0, 0.0, 1.0, 1 / 3])
    assert analysis_stats.hypervolume_scores(10 * makespan, fidelity) == pytest.approx(scores)


def test_the_best_run_on_both_objectives_scores_one_and_an_incomplete_run_zero():
    makespan = np.array([[1.0, 2.0, 4.0, np.inf], [3.0, 3.0, 3.0, 3.0]])
    fidelity = np.array([[0.9, 0.8, 0.7, -np.inf], [0.5, 0.7, 0.6, 0.5]])
    scores = analysis_stats.hypervolume_scores(makespan, fidelity)
    assert scores[0] == pytest.approx([1.0, 0.25, 0.0, 0.0])
    assert scores[1] == pytest.approx([0.0, 1.0, 0.5, 0.0])  # equal makespans: only fidelity counts


def test_a_dominated_algorithm_never_scores_above_one_that_dominates_it():
    rng = np.random.default_rng(0)
    makespan, fidelity = rng.uniform(1, 9, (50, 8)), rng.uniform(0.6, 0.9, (50, 8))
    scores = analysis_stats.hypervolume_scores(makespan, fidelity)
    assert scores.min() >= 0
    assert scores.max() <= 1 + 1e-12
    for m, f, s in zip(makespan, fidelity, scores, strict=True):
        dominates = (m[:, None] <= m) & (f[:, None] >= f)
        assert (s[:, None] >= np.where(dominates, s, 0)).all()


def test_every_algorithm_has_a_family_in_the_decision_time_figure():
    from qsched.algorithms import ALGORITHM_MODULES

    families = {a: analysis_plots._family(a) for a in ALGORITHM_MODULES}
    assert set(families.values()) == set(analysis_plots.FAMILY_STYLE)
    assert (families["MILQ"], families["QCOEM"], families["FFD"]) == (
        "exact optimizers", "metaheuristics", "heuristics and policies"
    )


def test_the_overall_pareto_figure_is_drawn_and_its_front_is_the_csvs(rows, tmp_path):
    records = analysis_plots.run_pareto(rows, {"ours": ["A", "B"], "reimplemented": ["Lossy"]}, tmp_path / "out")
    overall = {r["algorithm"]: r for r in records if r["values"] == "normalised"}
    assert overall.keys() == {"A", "B", "Lossy"}
    assert overall["A"]["on_front"] and not overall["B"]["on_front"]
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        f"{name}.{kind}" for name in ("pareto", "pareto_panels") for kind in ("pdf", "png")
    }


def test_the_overall_pareto_figure_enlarges_the_whole_front(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    figures = []
    monkeypatch.setattr(analysis_plots, "_save", lambda fig, *args, **kwargs: figures.append(fig))
    points = {"Fast": (1.1, 0.8), "Middle": (2.5, 0.9), "Faithful": (4.0, 0.95), "Slow": (9.0, 0.85)}
    analysis_plots._draw_overall_pareto(points, {"Fast": "ours"}, tmp_path / "pareto")
    wide, close = figures[0].axes
    names = [{text.get_text() for text in ax.texts} for ax in (wide, close)]
    limits = close.get_xlim(), close.get_ylim()
    plt.close(figures[0])
    assert names == [{"Slow"}, {"Fast", "Middle", "Faithful"}]
    for name in ("Fast", "Middle", "Faithful"):
        assert all(low < value < high for value, (low, high) in zip(points[name], limits, strict=True))


def test_algorithms_on_the_same_spot_share_one_label():
    points = {"SEF": (3.15623, 0.98929), "FDF": (3.15624, 0.98930), "LPT": (1.33, 0.954)}
    labels = analysis_plots._joined_labels(points, front=["LPT"])
    assert [(name, color) for name, _, _, color in labels] == [
        ("SEF, FDF", analysis_plots.TEXT_2), ("LPT", analysis_plots.TEXT)
    ]


def test_spread_separates_close_labels_and_leaves_the_others():
    placed = analysis_plots._spread([0.0, 5.0, 5.1, 5.2, 9.0], gap=1.0)
    assert placed[0] == 0.0 and placed[-1] == 9.0
    assert placed[1:4] == pytest.approx([4.1, 5.1, 6.1])


def _cell_rows(tmp_path, advantage, seeds=5):
    """A against B on 3 scenarios x 4 families: B takes `advantage(cell index)` times A's makespan."""
    runs = []
    for index, (scenario, family) in enumerate((s, f) for s in "XYZ" for f in ("dj", "ghz", "grover", "qft")):
        for seed in range(seeds):
            for name, makespan in (("A", 10.0 + seed), ("B", (10.0 + seed) * advantage(index)), ("C", 99.0)):
                row = _row(name, seed, makespan=makespan, fidelity=0.8, latency=0.1)
                runs.append({**row, "scenario": scenario, "benchmark": family})
    return _load(tmp_path, runs)


def test_the_exact_signed_rank_test_matches_scipy_and_leaves_zeros_out():
    from scipy import stats

    values = np.random.default_rng(1).normal(0.3, 1, 10)
    expected = stats.wilcoxon(values, method="exact").pvalue
    assert cells.signed_rank_p(values) == pytest.approx(expected)
    assert cells.signed_rank_p([*values, 0.0, 0.0]) == pytest.approx(expected)
    assert cells.signed_rank_p(np.ones(12)) == pytest.approx(2 / 2**12)
    assert cells.signed_rank_p(np.zeros(12)) == 1.0


def test_a_pair_is_decided_by_the_cells_that_agree_not_by_the_number_of_seeds(tmp_path):
    everywhere = cells.pair_table(_cell_rows(tmp_path, lambda cell: 1.1), [["A", "B"]], 0.05)
    # the same advantage in half of the cells, reversed in the others: more seeds decide nothing
    half = cells.pair_table(_cell_rows(tmp_path, lambda cell: 1.3 if cell % 2 else 0.8, 40), [["A", "B"]], 0.05)
    everywhere, half = (next(r for r in t if r["metric"] == "makespan") for t in (everywhere, half))
    assert (everywhere["better"], everywhere["cells_A_better"], everywhere["cells"]) == ("A", 12, 12)
    assert everywhere["advantage"] == pytest.approx(np.log(1.1))
    assert (half["better"], half["cells_A_better"], half["cells_B_better"]) == ("none", 6, 6)
    assert half["design_effect"] > 30


def test_the_design_effect_is_one_for_independent_workloads_and_the_cell_size_for_copies():
    rng = np.random.default_rng(0)
    independent = [cells.design_effect(list(rng.normal(size=(12, 30)))) for _ in range(300)]
    assert np.mean(independent) == pytest.approx(1, abs=0.1)
    copies = [np.full(30, value) for value in rng.normal(size=12)]
    assert cells.design_effect(copies) == pytest.approx(30, rel=0.1)


def test_cell_ranks_name_the_leader_and_whom_the_cells_separate_from_it(tmp_path):
    table = cells.rank_table(_cell_rows(tmp_path, lambda cell: 1.1 if cell % 2 else 0.95), {"all": ["A", "B", "C"]}, 0.05)
    makespan = {r["algorithm"]: r for r in table if r["metric"] == "makespan"}
    assert makespan["C"]["rank"] == 3 and not makespan["C"]["top_group"]
    assert makespan["A"]["top_group"] and makespan["B"]["top_group"]  # each wins half of the cells
    assert makespan["A"]["low"] < makespan["A"]["rank"] < makespan["A"]["high"]


def _placement_row(algorithm, seed, *, placed, level=1, **values):
    switch = {} if placed else {algorithm: {"qubit_placement": False}}
    return _row(algorithm, seed, **values) | {
        "factors": json.dumps({"execution.optimization_level": level, "scheduling.algorithm_params": switch}),
        "workload_fingerprint": f"w{seed}", "crosstalk_exposure": "0", "cluster_qubit_utilization": "0.5",
    }


def test_placement_is_compared_on_the_same_workload_and_level(tmp_path):
    runs = []
    for seed in range(1, 9):
        runs += [
            _placement_row("QOS", seed, placed=True, makespan=2.0, fidelity=0.9, latency=1),
            _placement_row("QOS", seed, placed=False, makespan=1.0, fidelity=0.8, latency=1),
            _placement_row("QOS", seed, placed=True, level=3, makespan=2.0, fidelity=0.9, latency=1),
        ]  # level 3 has no other side
    path = tmp_path / "runs.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*COLUMNS, "workload_fingerprint"])
        writer.writeheader()
        writer.writerows(runs)
    rows = summarize.load(path)
    pairs = placement.pairs_of([r for r in rows if placement._as_default(r)], [r for r in rows if not placement._as_default(r)])
    assert list(pairs) == [("e", "optimization_level=1", "QOS")]

    found = {r["metric"]: r for r in placement.table(pairs, 0.05)}
    assert found["makespan"]["advantage"] == pytest.approx(-np.log(2))  # twice as long
    assert found["makespan"]["better"] == "without"
    assert found["average_fidelity"]["advantage"] == pytest.approx(0.1)
    assert found["average_fidelity"]["better"] == "with"
    assert (found["average_fidelity"]["unit"], found["average_fidelity"]["units"]) == ("seed", 8)


def test_placement_refuses_to_pair_different_workloads():
    row = _placement_row("QOS", 1, placed=True, makespan=1, fidelity=1, latency=1)
    with pytest.raises(ValueError, match="different workloads"):
        placement.pairs_of([row], [row | {"workload_fingerprint": "other"}])


def test_scenario_tables_hold_every_scenario_with_its_ranks_and_values():
    circuits = dict(zip(scenario_tables.CIRCUIT_CASES, ("vqe_real_amp", "qpeexact", "randomcircuit", "grover"), strict=True))
    study = STUDY | {
        "algorithm_groups": {"ours": ["A"], "reimplemented": ["B_1"]}, "composites": {"mixed": [], "mixed_cut": []},
        "cases": [
            *({"name": s, "scenario": s, "benchmark": "ghz"} for s in scenario_tables.SINGLE),
            *({"name": c, "scenario": "base", "benchmark": b} for c, b in circuits.items()),
        ],
    }
    cells = [(c["scenario"], c["benchmark"]) for c in study["cases"]]
    cells += [(s, b) for s in study["composites"] for b in ("dj", "ghz")]
    rows = []
    for scenario, benchmark in cells:
        makespans = {"A": 1.0, "B_1": 2.0} if (scenario, benchmark) != ("mixed", "dj") else {"A": 100.0, "B_1": 20.0}
        rows += [r | {"benchmark": benchmark} for r in _case_rows(scenario, makespans, seeds=8)]
    index = mechanisms.index_rows(rows, study)
    tables = scenario_tables.appendix(index, study, 0.05).split(r"\caption")[1:]
    assert len(tables) == 2 + 2 + 1 + len(scenario_tables.SINGLE)

    line = {t.split(r"\label{")[1].split("}")[0]: [x for x in t.splitlines() if r"\algo{B\_1}" in x][0] for t in tables}
    # B_1 leads one of the four composite cells: rank 1.5 on mixed, 2 on mixed_cut, 1.75 on both
    assert line["tab:scen-rank-makespan"].startswith(r"    \algo{B\_1} & $1{,}8$ & $\mathbf{1{,}5}$ & $2{,}0$ & $2{,}0$")
    assert r"$2{,}090$ & $2{,}0$" in line["tab:scen-mixed-cut"]  # 2 s x the mean of 1.01..1.08
    assert r"$20{,}90$ & $\mathbf{1{,}0}$" in line["tab:scen-mixed"]
    assert r"$2{,}090$\,$\pm$\,$0{,}041$ & $2{,}0$" in line["tab:scen-wide"]

    rows[0]["timed_out"] = True
    with pytest.raises(ValueError, match="without a full result"):
        scenario_tables.appendix(mechanisms.index_rows(rows, study), study, 0.05)


def test_scenario_tables_round_ranks_like_the_other_tables():
    assert scenario_tables.number(14.049999999999999, 1) == "$14{,}1$"
    assert [scenario_tables.seconds(v) for v in (0.0861, 12.34, 377.05)] == ["$0{,}086$", "$12{,}34$", "$377{,}1$"]

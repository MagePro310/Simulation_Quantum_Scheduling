"""experiments/tools/drop_algorithms.py: what is left of a study without some algorithms."""

import csv
import sys

import pytest
import yaml

from qsched.paths import EXPERIMENTS_DIR

sys.path.insert(0, str(EXPERIMENTS_DIR / "tools"))
import drop_algorithms

STUDY = {
    "algorithm_groups": {"ours": ["A"], "papers": ["B", "C"]},
    "extra_groups": {"both": ["ours", "papers"]},
    "planned_pairs": [["A", "B"], ["B", "C"], ["A", "C"]],
    "cases": [
        {"name": "one", "expect": [
            {"who": ["B"], "metric": "makespan"}, {"who": ["B", "C"], "metric": "makespan"}, {"who": "pack", "metric": "makespan"},
        ]},
    ],
}


def _folder(path):
    path.mkdir()
    (path / "study.yaml").write_text(yaml.safe_dump(STUDY))
    with (path / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows([["algorithm", "makespan"], ["A", "1"], ["B", "2"], ["C", "3"]])
    return path


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["drop_algorithms.py", *map(str, args)])
    return drop_algorithms.main()


def test_dropped_algorithms_leave_rows_groups_pairs_and_predictions(tmp_path, monkeypatch):
    source, out = _folder(tmp_path / "all"), tmp_path / "less"
    assert _run(monkeypatch, source, out, "B") == 0

    with (out / "runs.csv").open(newline="") as f:
        assert [row["algorithm"] for row in csv.DictReader(f)] == ["A", "C"]
    study = yaml.safe_load((out / "study.yaml").read_text())
    assert study["algorithm_groups"] == {"ours": ["A"], "papers": ["C"]}
    assert study["extra_groups"] == STUDY["extra_groups"]
    assert study["planned_pairs"] == [["A", "C"]]
    assert [p["who"] for p in study["cases"][0]["expect"]] == [["C"], "pack"]
    assert yaml.safe_load((source / "study.yaml").read_text()) == STUDY


@pytest.mark.parametrize("names", [["Missing"], ["A", "Missing"]])
def test_an_unknown_algorithm_is_refused(tmp_path, monkeypatch, names):
    source = _folder(tmp_path / "all")
    with pytest.raises(SystemExit):
        _run(monkeypatch, source, tmp_path / "less", *names)
    assert not (tmp_path / "less").exists()


def test_the_source_folder_is_never_overwritten(tmp_path, monkeypatch):
    source = _folder(tmp_path / "all")
    before = (source / "runs.csv").read_text()
    with pytest.raises(SystemExit):
        _run(monkeypatch, source, source, "B")
    assert (source / "runs.csv").read_text() == before


def test_a_run_store_loses_the_rows_and_is_never_overwritten(tmp_path, monkeypatch):
    source, out = _folder(tmp_path / "store"), tmp_path / "new_store"
    (source / "study.yaml").unlink()
    assert _run(monkeypatch, source, out, "B") == 0
    kept = (out / "runs.csv").read_text()
    assert kept.splitlines() == ["algorithm,makespan", "A,1", "C,3"]
    assert not (out / "study.yaml").exists()

    with pytest.raises(SystemExit):
        _run(monkeypatch, source, out, "A")
    assert (out / "runs.csv").read_text() == kept

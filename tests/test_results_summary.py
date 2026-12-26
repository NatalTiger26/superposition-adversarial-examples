"""Tests for experiments/results_summary.py (reads result tables only)."""

import shutil
import subprocess
import sys

from experiments import results_summary

ROOT = results_summary.REPO_ROOT


def test_holdout_summary_from_copied_tables(tmp_path):
    # Lay the dev tables out where the holdout run would write its own, then summarise them as "holdout".
    dev, holdout = results_summary.input_paths("dev"), results_summary.input_paths("holdout", tmp_path)
    holdout["features"].mkdir(parents=True)
    shutil.copy(dev["features"] / "hypotheses.csv", holdout["features"])
    for attack in ["diffusion", "fgsm"]:
        (holdout["features"] / attack).mkdir()
        shutil.copy(dev["features"] / attack / "settings.json", holdout["features"] / attack)
    shutil.copytree(dev["h4"], holdout["h4"])
    shutil.copytree(dev["h5"], holdout["h5"])
    result = subprocess.run([sys.executable, str(ROOT / "experiments" / "results_summary.py"), "--split", "holdout",
                             "--root", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    text = (tmp_path / "results" / "summary" / "holdout.md").read_text()
    assert "CONFIRMATORY" in text and "| H1 " in text and "| H4 " in text and "| H5 " in text and "passes" in text


def test_missing_tables_are_named(tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / "experiments" / "results_summary.py"), "--split", "holdout",
                             "--root", str(tmp_path)], capture_output=True, text=True)
    assert result.returncode != 0 and "hypotheses.csv" in result.stderr


def test_interval_format():
    assert results_summary.interval(0.957, 0.571, 1.329) == "+0.957 [0.571, 1.329]"

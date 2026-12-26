"""Tests for experiments/human_study.py on synthetic labels."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import human_study

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_fleiss_kappa_known_values():
    # Every rater agrees on every item, with items spread over categories: perfect agreement.
    assert human_study.fleiss_kappa([[3, 0], [0, 3], [3, 0]]) == 1.0
    # Worked example (Fleiss 1971 style): 4 items, 3 raters, 2 categories.
    counts = [[3, 0], [2, 1], [1, 2], [0, 3]]
    agreement = np.mean([1, 1 / 3, 1 / 3, 1])
    expected = 0.5 ** 2 + 0.5 ** 2
    assert abs(human_study.fleiss_kappa(counts) - (agreement - expected) / (1 - expected)) < 1e-12
    # Items with a single rating are ignored; nothing left means nan.
    assert np.isnan(human_study.fleiss_kappa([[1, 0], [0, 1]]))


def test_script_end_to_end(tmp_path):
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    key = pd.DataFrame({"item_id": ["a", "b", "c"], "condition": ["clean", "fgsm", "diffusion"],
                        "label": ["3", "5", "8"], "target": [None, "6", "9"]})
    key.to_csv(tmp_path / "key.csv", index=False)
    answers = {"ann1": ["3", "5", "9"], "ann2": ["3", "6", "9"], "ann3": ["3", "5", "unclear"]}
    for name, labels in answers.items():
        pd.DataFrame({"time": "t", "annotator": name, "item_id": ["a", "b", "c"], "label": labels,
                      "seconds": 1.0}).to_csv(labels_dir / f"{name}.csv", index=False)
    result = subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "human_study.py"),
                             "--labels", str(labels_dir), "--key", str(tmp_path / "key.csv"),
                             "--out", str(tmp_path / "out")], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    summary = pd.read_csv(tmp_path / "out" / "summary.csv").set_index("condition")
    assert summary.loc["clean", "accuracy"] == 1.0
    assert abs(summary.loc["fgsm", "accuracy"] - 2 / 3) < 1e-9
    assert abs(summary.loc["diffusion", "target_rate"] - 2 / 3) < 1e-9
    assert summary.loc["all", "n_answers"] == 9


def test_wrong_key_is_refused(tmp_path):
    # A key whose fingerprint does not match study/key.sha256 belongs to a different item set.
    (tmp_path / "labels").mkdir()
    pd.DataFrame({"item_id": ["a"], "condition": ["clean"], "label": ["3"], "target": [None]}).to_csv(
        tmp_path / "key.csv", index=False)
    (tmp_path / "key.sha256").write_text("0" * 64 + "\n")
    result = subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "human_study.py"),
                             "--labels", str(tmp_path / "labels"), "--key", str(tmp_path / "key.csv"),
                             "--out", str(tmp_path / "out")], cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and "does not match" in result.stderr

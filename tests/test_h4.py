"""Tests for experiments/h4_robustness.py: the regression, the target choice and the guards."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from experiments import h4_robustness
from src import victims
from src.prereg import prereg_problems

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "experiments" / "h4_robustness.py"


def test_slope_recovers_a_known_line():
    x = np.linspace(0, 1, 30)
    y = -2.0 * x + 0.5 + np.random.default_rng(0).normal(0, 0.01, 30)
    slope, low, high = h4_robustness.slope_with_interval(x, y)
    assert abs(slope + 2.0) < 0.05 and low < slope < high < 0


def test_regression_decision_follows_the_d_interval():
    x = np.linspace(0.05, 0.1, 30)
    table = pd.DataFrame({"score": x, "robustness_fgsm": 1 - 5 * x, "robustness_diffusion": np.full(30, 0.2)})
    table["D"] = table["robustness_fgsm"] - table["robustness_diffusion"]
    table["l1"] = [0.0] * 25 + [0.03] * 5
    result = h4_robustness.regression(table, "score")
    assert result.loc[0, "decision"] == "supported"  # more superposition, relatively less FGSM robustness
    secondary = result[result["victims"] == "standard only (secondary)"].iloc[0]
    assert secondary["n_victims"] == 25 and secondary["slope"] < 0


def test_victim_batch_targets_are_wrong_classes_on_correct_images():
    class Fixed(torch.nn.Module):
        """Predicts class 3 for every image, with class 7 second."""
        def forward(self, x):
            logits = torch.zeros(len(x), 10)
            logits[:, 3], logits[:, 7] = 2.0, 1.0
            return logits

    class Setup:
        X = torch.zeros(4, 64)
        Y = torch.tensor([3, 3, 5, 3])

    x, target = h4_robustness.victim_batch(Fixed(), Setup(), np.arange(4))
    assert len(x) == 3  # image 2 (label 5) is misclassified, so it is dropped
    assert (target == 7).all()


@pytest.mark.skipif(not (victims.CHECKPOINT_DIR / "victim_w32_seed0.pt").exists(),
                    reason="victim checkpoints missing: run `make victims` first")
def test_placeholder_pipeline_runs(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), "--placeholder", "--limit", "3", "--out", str(tmp_path)],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert len(pd.read_csv(tmp_path / "per_victim.csv")) == 3
    assert "PLACEHOLDER RESULTS, NOT FINDINGS" in (tmp_path / "README.md").read_text()


def test_holdout_refused_while_prereg_is_draft(tmp_path):
    if not prereg_problems():
        pytest.skip("prereg.md is final, so the guard lets the holdout through")
    result = subprocess.run([sys.executable, str(SCRIPT), "--split", "holdout", "--out", str(tmp_path)],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 1 and "Refusing to use the holdout" in result.stderr


def test_secondary_measure_is_reported_not_decided():
    x = np.linspace(0.05, 0.1, 30)
    table = pd.DataFrame({"score": x, "pr": 1 - x, "robustness_fgsm": 1 - 5 * x, "robustness_diffusion": np.full(30, 0.2),
                          "l1": [0.0] * 30})
    table["D"] = table["robustness_fgsm"] - table["robustness_diffusion"]
    result = h4_robustness.regression(table, "score", "pr")
    row = result[result["measure"] == "pr (secondary)"].iloc[0]
    assert row["slope"] > 0 and row["decision"] == "reported (secondary measure)"
    assert result.loc[0, "measure"] == "score" and result.loc[0, "decision"] == "supported"

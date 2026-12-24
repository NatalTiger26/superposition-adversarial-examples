"""Smoke tests: the attack-features pipeline runs with the placeholder and fails cleanly for the graded attacks."""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

from src import attacks
from src.prereg import prereg_problems
from src.sae import checkpoint_path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "experiments" / "attack_features.py"

needs_saes = pytest.mark.skipif(
    not all(checkpoint_path(layer, 8, 4, 0).exists() for layer in ["h1", "h2"]),
    reason="default SAE checkpoints missing: run `make sae` first")


def run_script(*args):
    """Run attack_features.py in a subprocess and return the completed process."""
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=REPO_ROOT, capture_output=True, text=True)


@needs_saes
def test_placeholder_pipeline_runs(tmp_path):
    result = run_script("--attack", "placeholder", "--no-sweep", "--out", str(tmp_path))
    assert result.returncode == 0, result.stderr
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings["placeholder_not_an_attack"] is True
    assert settings["n_images"] == 200
    # The eta was chosen to match the configured RMSE of 0.3.
    assert abs(settings["rmse"] - 0.3) < 0.01
    per_image = pd.read_csv(tmp_path / "per_image.csv")
    assert len(per_image) == 200
    assert {"h2_l0", "h2_switched", "h2_selectivity_changed", "h2_interference_changed"} <= set(per_image.columns)
    # With TopK (k = 8) at most 2k = 16 features can change.
    assert per_image["h2_l0"].max() <= 16
    assert "PLACEHOLDER RESULTS, NOT FINDINGS" in (tmp_path / "README.md").read_text()
    # Per-image H3 values exist on hit images only (NaN elsewhere), for the paired comparison.
    assert per_image["h2_h3_diff"].notna().sum() == per_image["hit"].sum()
    assert settings["split"] == "dev"


def test_holdout_refused_while_prereg_is_draft(tmp_path):
    if not prereg_problems():
        pytest.skip("prereg.md is final, so the guard lets the holdout through")
    result = run_script("--attack", "fgsm", "--split", "holdout", "--out", str(tmp_path))
    assert result.returncode == 1
    assert "Refusing to use the holdout" in result.stderr
    assert not (tmp_path / "per_image.csv").exists()


def graded_function_is_stub(function):
    """True while src/attacks.py still has the stub for `function` ("targeted_fgsm" or "attack_predictor")."""
    try:
        if function == "targeted_fgsm":
            attacks.targeted_fgsm(torch.zeros(1, 64), torch.zeros(1, dtype=torch.long), 0.1, lambda x: x[:, :10])
        else:
            attacks.attack_predictor(torch.zeros(1, dtype=torch.long), 1.0, None, None)
    except NotImplementedError:
        return True
    except Exception:
        return False  # a real implementation that fails on these dummy inputs is still not a stub
    return False


@pytest.mark.parametrize("attack, function", [("fgsm", "targeted_fgsm"), ("diffusion", "attack_predictor")])
def test_graded_attacks_fail_cleanly(tmp_path, attack, function):
    if not graded_function_is_stub(function):
        pytest.skip(f"{function} is implemented, so there is no clean failure to test")
    result = run_script("--attack", attack, "--no-sweep", "--out", str(tmp_path))
    assert result.returncode == 1
    assert function in result.stderr and "src/attacks.py" in result.stderr
    assert "Traceback" not in result.stderr

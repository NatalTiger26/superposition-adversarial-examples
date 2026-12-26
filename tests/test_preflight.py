"""Tests for experiments/preflight.py (reads files only)."""

import json
import shutil

import pytest

from experiments import preflight
from src import victims


def test_real_inputs_are_complete():
    if not (victims.CHECKPOINT_DIR / "victim_w64_seed0.pt").exists():
        pytest.skip("needs the victim checkpoints from `make victims`")
    assert preflight.input_problems() == []


def test_wrong_frozen_eta_is_reported(tmp_path):
    # A copy of the configs and result files, with a dev FGSM run saved at a different eta than the config.
    for folder in ["configs", "results/victims"]:
        shutil.copytree(preflight.REPO_ROOT / folder, tmp_path / folder)
    (tmp_path / "results/attack_features/fgsm").mkdir(parents=True)
    (tmp_path / "results/attack_features/fgsm/settings.json").write_text(
        json.dumps({"split": "dev", "placeholder_not_an_attack": False, "strength": 0.5}))
    problems = preflight.input_problems(tmp_path)
    assert any("differs from configs/features.yaml" in problem for problem in problems)


def test_missing_dev_run_is_reported(tmp_path):
    for folder in ["configs", "results/victims"]:
        shutil.copytree(preflight.REPO_ROOT / folder, tmp_path / folder)
    assert any("settings.json" in problem for problem in preflight.input_problems(tmp_path))

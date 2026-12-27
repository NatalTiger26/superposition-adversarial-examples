"""Tests for experiments/h5_analysis.py: the group comparison and its decision rule."""

import numpy as np
import pandas as pd

from experiments import h5_analysis


def make_table(adversarial_score):
    """5 standard victims with score about 0.08 and 5 fgsm victims with score about `adversarial_score`."""
    rng = np.random.default_rng(0)
    rows = []
    for group, score in [("standard", 0.08), ("fgsm", adversarial_score)]:
        for seed in range(5):
            rows.append({"name": f"{group}{seed}", "group": group, "seed": seed,
                         "superposition_score": score + rng.normal(0, 0.001),
                         "participation_ratio_per_width": 0.07, "robustness_fgsm": 0.5,
                         "robustness_diffusion": 0.5})
    return pd.DataFrame(rows)


def test_lower_score_is_supported():
    summary = h5_analysis.compare(make_table(0.06), ["fgsm"]).set_index("measure")
    assert summary.loc["superposition_score", "decision"] == "supported"
    assert abs(summary.loc["superposition_score", "diff"] + 0.02) < 0.002


def test_equal_scores_are_inconclusive():
    summary = h5_analysis.compare(make_table(0.08), ["fgsm"]).set_index("measure")
    assert summary.loc["superposition_score", "decision"] == "inconclusive"


def test_fresh_seeds_are_new_and_guarded():
    from experiments import h5_fresh
    from src.prereg import prereg_problems
    # The seen H5 run used seeds 0 to 4; the reliability study measured standard victims with seeds 0 to 19.
    assert set(h5_fresh.FRESH_SEEDS).isdisjoint(range(20))
    if prereg_problems():
        import subprocess
        import sys
        result = subprocess.run([sys.executable, str(h5_fresh.REPO_ROOT / "experiments" / "h5_fresh.py")],
                                cwd=h5_fresh.REPO_ROOT, capture_output=True, text=True)
        assert result.returncode == 1 and "Refusing" in result.stderr


def test_train_group_writes_checkpoints_elsewhere(tmp_path, monkeypatch):
    import yaml
    from experiments import h5_fresh
    from src import victims
    from src.models import load_all
    monkeypatch.setattr(victims, "CHECKPOINT_DIR", tmp_path)  # never overwrite the real checkpoints
    config = yaml.safe_load(open(h5_fresh.REPO_ROOT / "configs" / "victims.yaml"))
    config["train"]["epochs"] = 2
    rows = h5_fresh.train_group("fgsm", load_all(), config, [5])
    assert rows[0]["name"] == "adv_fgsm_w64_seed5" and (tmp_path / "adv_fgsm_w64_seed5.pt").exists()
    assert 0 < rows[0]["superposition_score"] < 1

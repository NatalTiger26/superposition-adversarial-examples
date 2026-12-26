"""Tests for experiments/hypotheses.py on synthetic per-image tables (no attack needed)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import hypotheses

REPO_ROOT = Path(__file__).resolve().parent.parent


def fake_run(n, hit_rate, l0_mean, seed, h3_mean=0.5):
    """A per-image table shaped like attack_features.py output, with chosen effect sizes."""
    rng = np.random.default_rng(seed)
    hit = rng.random(n) < hit_rate
    table = pd.DataFrame({"image_index": np.arange(n), "hit": hit})
    table["h2_l0"] = l0_mean + rng.normal(0, 1, n)
    table["h2_switched"] = table["h2_l0"]
    table["h2_selectivity_up"] = -l0_mean / 10 + rng.normal(0, 0.05, n)
    table["h2_interference_up"] = l0_mean / 10 + rng.normal(0, 0.05, n)
    table["h2_h3_diff"] = np.where(hit, rng.choice([0.0, 1.0], n, p=[1 - h3_mean, h3_mean]), np.nan)
    return table


def joined_runs(n, hit_rate):
    """FGSM clearly changes more features than diffusion (L0 8 vs 4)."""
    fgsm = fake_run(n, hit_rate, 8.0, seed=0).set_index("image_index")
    diffusion = fake_run(n, hit_rate, 4.0, seed=1).set_index("image_index")
    return pd.merge(fgsm, diffusion, left_index=True, right_index=True, suffixes=("_fgsm", "_diffusion"))


def test_decide():
    assert hypotheses.decide(0.1, 0.5, "+") == "supported"
    assert hypotheses.decide(-0.5, -0.1, "+") == "contradicted"
    assert hypotheses.decide(-0.1, 0.5, "+") == "inconclusive"
    assert hypotheses.decide(-0.5, -0.1, "-") == "supported"
    assert hypotheses.decide(np.nan, np.nan, "+") == "no data"


def test_clear_effect_is_supported_with_paired_analysis():
    table, paired, n_both = hypotheses.run(joined_runs(200, 0.9))
    assert paired and n_both >= 30
    h1 = table[table["test"].str.contains("(primary)", regex=False)].iloc[0]
    assert h1["decision"] == "supported" and h1["analysis"] == "paired, both hit"
    assert table.loc[(table["hypothesis"] == "H2") & (table["test"] == "overall"), "decision"].item() == "supported"


def test_few_both_hit_falls_back_to_unpaired():
    table, paired, n_both = hypotheses.run(joined_runs(200, 0.3))
    assert not paired and n_both < 30
    assert table.iloc[0]["analysis"] == "unpaired, own hit sets"


def test_script_end_to_end(tmp_path):
    for attack, l0, seed in [("fgsm", 8.0, 0), ("diffusion", 4.0, 1)]:
        folder = tmp_path / attack
        folder.mkdir()
        fake_run(200, 0.9, l0, seed).to_csv(folder / "per_image.csv", index=False)
        settings = {"split": "dev", "rmse": 0.3, "placeholder_not_an_attack": False}
        (folder / "settings.json").write_text(json.dumps(settings))
    result = subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "hypotheses.py"), "--root", str(tmp_path)],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "EXPLORATORY (dev batch)" in (tmp_path / "hypotheses.md").read_text()
    assert len(pd.read_csv(tmp_path / "hypotheses.csv")) == 9  # H1: 2 rows, H2: 3, H3: 4

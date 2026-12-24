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

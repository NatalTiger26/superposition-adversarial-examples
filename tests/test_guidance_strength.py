"""The reading rule of experiments/guidance_strength.py, on made-up tables with known answers."""

import pandas as pd

from experiments.guidance_strength import STRENGTHS, conclusion, summarise


def table(slope, mnist_offset):
    """H1 difference = offset - slope * position of w, with 0.01 between the 3 victims."""
    rows = []
    for setup, strengths in STRENGTHS.items():
        for victim in range(3):
            for position, w in enumerate(strengths):
                value = (1 if setup == "digits" else mnist_offset) - slope * position + 0.01 * victim
                rows.append({"setup": setup, "victim": victim, "w": w,
                             **{f"H1 difference, {v}": value for v in ["both hit", "all images"]},
                             **{f"push ratio, {v}": 1.0 for v in ["both hit", "all images"]}})
    return pd.DataFrame(rows)


def test_conclusion_follows_the_written_rule():
    assert conclusion(summarise(table(slope=0.5, mnist_offset=1))).startswith("Guidance strength alone")
    assert "not explain the reversal alone" in conclusion(summarise(table(slope=0.1, mnist_offset=-0.5)))
    assert "not shown to be the reason" in conclusion(summarise(table(slope=-0.1, mnist_offset=-0.5)))


def test_summary_has_the_right_change():
    summary = summarise(table(slope=0.5, mnist_offset=1)).set_index(["setup", "version", "w"])
    assert abs(summary.loc[("digits", "both hit", "highest - lowest"), "mean"] + 2.0) < 1e-9

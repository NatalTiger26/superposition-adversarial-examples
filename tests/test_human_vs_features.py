"""Tests for experiments/human_vs_features.py."""

import pandas as pd
import pytest

from experiments import human_vs_features as hvf


def small_tables():
    """Four made-up study items: people kept the digit in items a and b, and lost it in c and d."""
    items = pd.DataFrame({"item_id": ["a", "b", "c", "d"], "accuracy": [1.0, 2 / 3, 1 / 3, 0.0]})
    key = pd.DataFrame({"item_id": ["d", "c", "b", "a"], "image_index": [40, 30, 20, 10]})
    features = pd.DataFrame({"image_index": [10, 20, 30, 40], "h2_switched": [1.0, 3.0, 5.0, 7.0],
                             "h2_selectivity_up": [0.5, None, 0.5, 0.5], "h2_interference_up": [0.1] * 4,
                             "rmse": [0.2] * 4})
    return items, key, features


def test_join_and_difference_hand_checked():
    table = hvf.join_tables(*small_tables())
    assert table["kept"].tolist() == [True, True, False, False]
    rows = {row["measure"]: row for row in hvf.compare(table, "fgsm")}
    # kept mean (1 + 3) / 2 = 2, lost mean (5 + 7) / 2 = 6
    assert rows["h2_switched"]["difference"] == -4
    assert rows["h2_switched"]["ci_high"] < 0
    # The missing value is dropped, not counted as zero.
    assert rows["h2_selectivity_up"]["n_kept"] == 1 and rows["h2_selectivity_up"]["difference"] == 0


def test_join_stops_if_an_item_has_no_features():
    items, key, features = small_tables()
    with pytest.raises(ValueError):
        hvf.join_tables(items, key, features.iloc[:3])

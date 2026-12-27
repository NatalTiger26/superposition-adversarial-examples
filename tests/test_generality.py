"""Tests for experiments/generality.py: the edits and the overlap counts, checked by hand on tiny inputs."""

import numpy as np
import pandas as pd
import torch

from experiments import generality as g
from src.sae import TopKSAE


def test_feature_edit_moves_only_the_chosen_features():
    sae = TopKSAE(3, 3, 2)
    sae.W_dec.data = torch.eye(3)  # feature j writes to neuron j
    z_clean, z_adv = torch.tensor([[1.0, 2.0, 0.0]]), torch.tensor([[0.0, 5.0, 4.0]])
    edit = g.feature_edit(sae, z_adv, z_clean, torch.tensor([[2, 1]]))
    assert torch.equal(edit, torch.tensor([[0.0, -3.0, -4.0]]))  # feature 0 is left alone


def test_shrink_moves_by_the_given_size_and_never_past_the_clean_value():
    a_adv, a_clean = torch.tensor([[4.0, 3.0], [4.0, 3.0]]), torch.zeros(2, 2)  # distance 5
    edit = g.shrink_edit(a_adv, a_clean, torch.tensor([[2.5], [100.0]]))
    assert torch.allclose(edit, torch.tensor([[-2.0, -1.5], [-4.0, -3.0]]))
    assert np.allclose(g.share_removed(a_adv, a_clean, edit), [0.75, 1.0])  # half the distance left = 1/4 squared


def test_neuron_edit_resets_the_most_changed_neurons():
    edit = g.neuron_edit(torch.tensor([[1.0, 5.0, 2.0]]), torch.tensor([[0.0, 0.0, 2.0]]), 1)
    assert torch.equal(edit, torch.tensor([[0.0, -5.0, 0.0]]))


def test_shared_count_ignores_order():
    first = torch.tensor([[1, 2], [1, 2], [1, 2]])
    second = torch.tensor([[2, 1], [2, 7], [8, 9]])
    assert g.shared_count(first, second).tolist() == [2.0, 1.0, 0.0]


def test_partner_is_another_image_of_the_same_group():
    partner = g.pick_partner([5, 5, 7])
    assert partner.tolist() == [1, 0, -1]


def test_reserved_h5_seeds_are_not_used():
    from experiments import h5_fresh
    assert set(g.VICTIM_SEEDS).isdisjoint(h5_fresh.FRESH_SEEDS)


def test_summary_counts_each_victim_once():
    cases = pd.DataFrame({"study": "victims", "victim_seed": [40, 40, 41], "sae_seed": [0, 1, 0], "measure": "a",
                          "mean": [1.0, 3.0, 4.0], "decision": ["supported", "supported", "inconclusive"]})
    row = g.summarise(cases).iloc[0]
    assert row["n_units"] == 2 and row["mean"] == 3.0  # (2 + 4) / 2, not (1 + 3 + 4) / 3
    assert row["supported"] == 2 and row["inconclusive"] == 1


def test_difference_at_equal_size_recovers_a_known_intercept():
    size = np.linspace(-1, 3, 50)
    value, low, high = g.difference_at_equal_size(0.5 + 2 * size, size)  # 0.5 left once size is accounted for
    assert np.allclose([value, low, high], 0.5)

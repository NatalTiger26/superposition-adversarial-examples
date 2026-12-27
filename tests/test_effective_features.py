"""Tests for experiments/effective_features.py."""

import pytest
import torch

from experiments.effective_features import effective_features, train_l1_sae_codes


def test_effective_features_hand_checked():
    assert effective_features(torch.eye(4)) == pytest.approx(4.0)  # four features, equally used
    assert effective_features(torch.tensor([[3.0, 0.0], [5.0, 0.0]])) == pytest.approx(1.0)  # only one is used
    # Shares 1/2, 1/4, 1/4: entropy 1.5 bits, so 2 ** 1.5 effective features. The unused fourth does not count.
    assert effective_features(torch.tensor([[2.0, 1.0, 1.0, 0.0]])) == pytest.approx(2 ** 1.5)


def test_l1_sae_codes_shape_and_sign():
    a = torch.randn(300, 3, generator=torch.Generator().manual_seed(0))
    z, explained = train_l1_sae_codes(a, 12, steps=1500)
    assert z.shape == (300, 12) and (z >= 0).all()
    assert explained > 0.8  # it learns to reconstruct

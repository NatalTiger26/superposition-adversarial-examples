"""Toy model: hand-checkable answers for the dimensionality formula and the attack."""

import math

import torch

from src import toy


def test_dimensionality_dedicated_and_dropped():
    # Features 0 and 1 each own a hidden dimension, feature 2 is dropped.
    W = torch.tensor([[1.0, 0.0, 0.0],
                      [0.0, 2.0, 0.0]])
    assert torch.allclose(toy.feature_dimensionality(W), torch.tensor([1.0, 1.0, 0.0]))


def test_dimensionality_antipodal_pair():
    # Two features on the same axis, opposite signs: each gets half a dimension.
    W = torch.tensor([[1.0, -1.0],
                      [0.0, 0.0]])
    assert torch.allclose(toy.feature_dimensionality(W), torch.tensor([0.5, 0.5]))


def test_dimensionality_triangle():
    # Three unit features at 120 degrees in 2-D. W_hat_i . W_j = cos(120°) = -0.5 for j != i,
    # so D_i = 1 / (1 + 0.25 + 0.25) = 2/3. The three D_i add up to m = 2 dimensions.
    angles = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3])
    W = torch.stack([angles.cos(), angles.sin()])
    dims = toy.feature_dimensionality(W)
    assert torch.allclose(dims, torch.full((3,), 2 / 3), atol=1e-6)
    assert math.isclose(dims.sum().item(), 2.0, rel_tol=1e-6)


def test_gram_norms_and_features_per_dimension():
    W = torch.tensor([[3.0, 0.0],
                      [4.0, 1.0]])
    assert torch.allclose(toy.gram(W), torch.tensor([[25.0, 4.0], [4.0, 1.0]]))
    assert torch.allclose(toy.feature_norms(W), torch.tensor([5.0, 1.0]))
    assert math.isclose(toy.features_per_dimension(W), (9 + 16 + 1) / 2)


def test_sample_features_sparsity_and_range():
    x = toy.sample_features(20000, 0.9, torch.Generator().manual_seed(0))
    assert x.shape == (20000, 20)
    assert x.min() >= 0 and x.max() < 1
    assert abs((x == 0).float().mean().item() - 0.9) < 0.01


def toy_with_weights(W, b):
    """A ToyModel with hand-set weights W (m, n) and bias b (n,)."""
    model = toy.ToyModel(n_features=W.shape[1], n_hidden=W.shape[0])
    with torch.no_grad():
        model.W.copy_(W)
        model.b.copy_(b)
    return model


def test_attack_zero_without_superposition():
    # Orthogonal features: x_hat_0 depends only on x_0, which the attack may not touch.
    model = toy_with_weights(torch.eye(3), torch.zeros(3))
    x = torch.tensor([[0.5, 0.2, 0.0], [0.9, 0.0, 0.7]])
    change = toy.attack_feature(model, x, i=0, eps=0.2)
    assert torch.allclose(change, torch.zeros(2))


def test_attack_through_shared_direction():
    # Features 0 and 1 share one hidden direction (cosine 1). Raising x_1 by eps raises x_hat_0
    # by exactly eps while the ReLU stays active, so the attack should find a change of eps.
    W = torch.tensor([[1.0, 1.0]])
    model = toy_with_weights(W, torch.zeros(2))
    x = torch.tensor([[0.5, 0.0], [0.3, 0.4]])
    change = toy.attack_feature(model, x, i=0, eps=0.1)
    assert torch.allclose(change, torch.full((2,), 0.1), atol=1e-5)


def test_attack_never_changes_target_feature():
    # Inputs where only feature 0 can move x_hat_0: a change would mean delta_0 != 0.
    W = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    model = toy_with_weights(W, torch.zeros(2))
    x = torch.tensor([[0.4, 0.6]])
    assert toy.attack_feature(model, x, i=0, eps=0.3).item() == 0.0

"""Every metric on synthetic data where the answer can be checked by hand."""

import math

import numpy as np
import torch
from torch import nn

from src import metrics
from src.sae import TopKSAE


def test_gini_hand_checked():
    values = torch.tensor([[1.0, 0.0, 0.0, 0.0],   # all in one entry: (n - 1) / n = 0.75
                           [1.0, 1.0, 1.0, 1.0],   # even: 0
                           [0.0, 0.0, 0.0, 0.0],   # nothing: defined as 0
                           [3.0, 0.0, 1.0, 0.0]])  # sorted 0,0,1,3: (1*1 + 3*3) / (4*4) = 0.625
    assert torch.allclose(metrics.gini(values), torch.tensor([0.75, 0.0, 0.0, 0.625]))


def test_breadth():
    dz = torch.tensor([[0.0, 0.5, -0.2, 0.01],
                       [0.0, 0.0, 0.0, 0.0]])
    result = metrics.breadth(dz, thresh=0.1)
    assert result["l0"].tolist() == [2, 0]
    # |dz| of row 0 sorted: 0, 0.01, 0.2, 0.5 -> (-3*0 - 1*0.01 + 1*0.2 + 3*0.5) / (4 * 0.71)
    assert math.isclose(result["gini"][0].item(), (-0.01 + 0.2 + 1.5) / (4 * 0.71), rel_tol=1e-5)
    assert result["gini"][1].item() == 0.0


def test_selectivity_hand_checked():
    acts = torch.tensor([[2.0, 0.0, 1.0, 0.0],
                         [2.0, 0.0, 1.0, 0.0],
                         [0.0, 0.0, 1.0, 0.0],
                         [0.0, 4.0, 1.0, 0.0]])
    labels = torch.tensor([3, 3, 1, 2])
    # Feature 0 fires only on class 3, feature 1 only on others, feature 2 equally, feature 3 never.
    assert torch.allclose(metrics.selectivity(acts, labels, target=3), torch.tensor([1.0, -1.0, 0.0, 0.0]))


def test_top_changed():
    dz = torch.tensor([[0.1, -0.9, 0.3, 0.0]])
    assert metrics.top_changed(dz, 2).tolist() == [[1, 2]]


def test_interference_hand_checked():
    s = 1 / math.sqrt(2)
    # Columns: f0 = (1, 0), f1 = (0, 1), f2 = (s, s), f3 = (-1, 0).
    W_dec = torch.tensor([[1.0, 0.0, s, -1.0],
                          [0.0, 1.0, s, 0.0]])
    target_feats = torch.tensor([0.0, 0.9, 0.1, 0.5])  # the two most selective: f1, f3
    # f0: cos with f1 = 0, with f3 = -1 -> 0. f2: cos with f1 = s, with f3 = -s -> s.
    result = metrics.interference(W_dec, torch.tensor([0, 2]), target_feats, top=2)
    assert torch.allclose(result, torch.tensor([0.0, s]), atol=1e-6)
    # A changed feature is not compared with itself: f1 vs {f3} only -> cos 0.
    assert torch.allclose(metrics.interference(W_dec, torch.tensor([1]), target_feats, top=2), torch.tensor([0.0]))


def identity_victim():
    """A 2-2-2-2 'victim' whose layers are identity maps, so the logits equal the h2 activation."""
    victim = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2))
    with torch.no_grad():
        for layer in victim:
            if isinstance(layer, nn.Linear):
                layer.weight.copy_(torch.eye(2))
                layer.bias.zero_()
    return victim


def identity_sae():
    """An SAE with 2 features equal to the 2 axes and k = 2, so z = a and the error term is 0 for a >= 0."""
    sae = TopKSAE(d=2, n_features=2, k=2)
    with torch.no_grad():
        sae.W_dec.copy_(torch.eye(2))
        sae.W_enc.copy_(torch.eye(2))
        sae.b_enc.zero_()
        sae.b_dec.zero_()
    return sae


def test_causal_recovery_hand_checked():
    victim, sae = identity_victim(), identity_sae()
    # Clean (1, 0) is predicted as class 0. The attack adds 2 on the second axis, so (1, 2) is class 1.
    x_clean = torch.tensor([[1.0, 0.0]]).repeat(200, 1)
    x_adv = torch.tensor([[1.0, 2.0]]).repeat(200, 1)
    result = metrics.causal_recovery(victim, sae, "h2", x_adv, x_clean, k=1, control="random_active", seed=0)
    # The most-changed feature is feature 1; resetting it to 0 restores class 0 for every image.
    assert result["top"] == 1.0
    assert result["top_per_image"].shape == (200,)
    # The control picks feature 0 or 1 at random (both are active), so it recovers about half.
    assert 0.35 < result["control"] < 0.65
    # Resetting both features recovers everything; with control="random" over 2 features the same holds.
    assert metrics.causal_recovery(victim, sae, "h2", x_adv, x_clean, k=2, control="random")["control"] == 1.0


def test_sae_fidelity_identity():
    acts = torch.rand(30, 2)
    assert math.isclose(metrics.sae_fidelity(identity_sae(), acts), 1.0, abs_tol=1e-6)


def test_superposition_score_hand_checked():
    # Orthogonal directions: no sharing.
    assert metrics.superposition_score(torch.eye(3), torch.ones(3), min_freq=0.1) == 0.0
    # Two identical directions: squared cosine 1.
    same = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    assert math.isclose(metrics.superposition_score(same, torch.ones(2), 0.1), 1.0)
    # The rare feature (freq 0) is left out, leaving two orthogonal features.
    W_dec = torch.tensor([[1.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert metrics.superposition_score(W_dec, torch.tensor([0.5, 0.0, 0.5]), 0.1) == 0.0
    # Two features at 60 degrees: cos^2 = 0.25.
    W_60 = torch.tensor([[1.0, 0.5], [0.0, math.sqrt(3) / 2]])
    assert math.isclose(metrics.superposition_score(W_60, torch.ones(2), 0.1), 0.25, rel_tol=1e-6)
    assert math.isnan(metrics.superposition_score(torch.eye(3), torch.tensor([1.0, 0.0, 0.0]), 0.1))


def test_participation_ratio_hand_checked():
    # Equal variance along 4 axes -> 4.
    acts = torch.cat([torch.eye(4), -torch.eye(4)])
    assert math.isclose(metrics.participation_ratio(acts), 4.0, rel_tol=1e-9)
    # Everything on one line -> 1.
    line = torch.linspace(-1, 1, 50)[:, None] * torch.tensor([[1.0, 2.0, -1.0]])
    assert math.isclose(metrics.participation_ratio(line), 1.0, rel_tol=1e-9)


def test_bootstrap_ci():
    assert metrics.bootstrap_ci([2.0] * 20) == (2.0, 2.0)
    values = np.random.default_rng(0).normal(5.0, 1.0, size=400)
    low, high = metrics.bootstrap_ci(values, n=2000, seed=1)
    assert low < values.mean() < high
    # Close to mean +/- 1.96 standard errors for a normal sample.
    se = values.std(ddof=1) / np.sqrt(len(values))
    assert abs((high - low) - 2 * 1.96 * se) < 0.03
    assert metrics.bootstrap_ci(values, seed=1) == metrics.bootstrap_ci(values, seed=1)
    # NaNs are dropped; all-NaN gives NaNs.
    assert metrics.bootstrap_ci([1.0, float("nan"), 1.0]) == (1.0, 1.0)
    assert all(math.isnan(v) for v in metrics.bootstrap_ci([float("nan")]))


def test_bootstrap_diff_ci():
    # Constant groups: the difference is known exactly.
    assert metrics.bootstrap_diff_ci([3.0] * 5, [1.0] * 5) == (2.0, 2.0)
    rng = np.random.default_rng(0)
    a, b = rng.normal(1.0, 1.0, 300), rng.normal(0.0, 1.0, 300)
    low, high = metrics.bootstrap_diff_ci(a, b, n=2000, seed=0)
    assert low < a.mean() - b.mean() < high
    assert low > 0  # a true difference of 1 with 300 per group is clearly detected
    assert all(math.isnan(v) for v in metrics.bootstrap_diff_ci([], [1.0]))

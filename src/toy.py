"""Toy model of superposition (Elhage et al., 2022) and an attack that only works through interference.

The model squeezes n = 20 sparse input features through m = 5 hidden neurons
and reconstructs them:

    h = W x            W has shape (m, n); column W_i is feature i's direction
    x_hat = ReLU(W^T h + b) = ReLU(W^T W x + b)

Loss: importance-weighted squared error, sum_i I_i (x_i - x_hat_i)^2 with I_i = 0.9^i.
When features are dense the model keeps only the 5 most important ones, each
on its own direction. As features get sparser it starts packing more than 5
features into shared, overlapping directions. That is superposition.

The attack (our design, see docs/project-guide.html): change every input
feature except the target feature i, by at most epsilon each, to move the
output x_hat_i as much as possible. Because x_i itself never changes, any
change in x_hat_i can only come through other features whose directions
overlap with W_i. This is interference.

This attack is on the toy model only. It is not the notebook's FGSM and is never
applied to the digit victim.
"""

import numpy as np
import torch
from torch import nn

N_FEATURES = 20
N_HIDDEN = 5
SPARSITIES = [0.0, 0.7, 0.9, 0.97, 0.99]


def importances(n_features=N_FEATURES, decay=0.9):
    """Feature importances I_i = decay^i.

    Args:
        n_features: number of features n.
        decay: ratio between consecutive importances.

    Returns:
        float32 tensor (n,), from 1.0 down to decay^(n-1).
    """
    return decay ** torch.arange(n_features, dtype=torch.float32)


def sample_features(batch, sparsity, generator, n_features=N_FEATURES):
    """Draw sparse inputs: each feature is 0 with probability `sparsity`, else uniform on [0, 1).

    Args:
        batch: number of inputs B.
        sparsity: probability S that a feature is zero.
        generator: a `torch.Generator`, for reproducibility.
        n_features: number of features n.

    Returns:
        float32 tensor (B, n).
    """
    values = torch.rand(batch, n_features, generator=generator)
    active = torch.rand(batch, n_features, generator=generator) >= sparsity
    return values * active


class ToyModel(nn.Module):
    """x_hat = ReLU(W^T W x + b), with W of shape (m, n) and b of shape (n,)."""

    def __init__(self, n_features=N_FEATURES, n_hidden=N_HIDDEN):
        super().__init__()
        self.W = nn.Parameter(torch.empty(n_hidden, n_features))
        nn.init.xavier_normal_(self.W)
        self.b = nn.Parameter(torch.zeros(n_features))

    def forward(self, x):
        """Reconstruct inputs.

        Args:
            x: inputs (B, n). Rows are inputs, so h = x W^T instead of W x.

        Returns:
            reconstructions (B, n).
        """
        h = x @ self.W.T  # (B, m)
        return torch.relu(h @ self.W + self.b)  # (B, n)


def train_toy(sparsity, seed, steps=5000, batch=1024, lr=1e-3):
    """Train one toy model with Adam on fresh samples at every step.

    Args:
        sparsity: feature sparsity S.
        seed: seed for the initial weights and the data stream.
        steps: number of Adam steps.
        batch: inputs per step.
        lr: learning rate.

    Returns:
        (trained ToyModel, final loss as a float).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ToyModel()
    weights = importances()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x = sample_features(batch, sparsity, generator)
        x_hat = model(x)
        # Importance-weighted squared error, summed over features, averaged over the batch.
        loss = (weights * (x - x_hat) ** 2).sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, loss.item()


def gram(W):
    """W^T W, shape (n, n). Off-diagonal entries are interference between features.

    Args:
        W: weight matrix (m, n).
    """
    return W.T @ W


def feature_norms(W):
    """Length of each feature direction ||W_i||, shape (n,). Near 0 means the feature is dropped.

    Args:
        W: weight matrix (m, n).
    """
    return W.norm(dim=0)


def feature_dimensionality(W):
    """Feature dimensionality D_i = ||W_i||^2 / sum_j (W_hat_i . W_j)^2 (Elhage et al., 2022).

    D_i = 1 means feature i has a hidden dimension to itself. D_i = 1/2 means it
    shares a dimension with one other feature (for example an antipodal pair).
    The j = i term is included in the sum, so D_i is at most 1. A dropped feature
    (W_i = 0) gets D_i = 0.

    Args:
        W: weight matrix (m, n).

    Returns:
        tensor (n,).
    """
    norms = feature_norms(W)  # (n,)
    unit = W / norms.clamp_min(1e-12)  # W_hat_i as columns, (m, n)
    overlaps = unit.T @ W  # entry (i, j) is W_hat_i . W_j, shape (n, n)
    denominator = (overlaps ** 2).sum(dim=1)  # (n,)
    dims = norms ** 2 / denominator.clamp_min(1e-12)
    return torch.where(norms > 1e-6, dims, torch.zeros_like(dims))


def features_per_dimension(W):
    """||W||_F^2 / m: roughly how many features each hidden dimension stores.

    About 1 or less means no superposition. Above 1 means features share dimensions.

    Args:
        W: weight matrix (m, n).

    Returns:
        Python float.
    """
    return (W ** 2).sum().item() / W.shape[0]


def attack_feature(model, x, i, eps, steps=50, clip=True):
    """Largest change in x_hat_i from an L-infinity perturbation that leaves feature i alone.

    Projected gradient ascent (PGD) on delta with ||delta||_inf <= eps and
    delta_i = 0. The objective |x_hat_i(x + delta) - x_hat_i(x)| has zero
    gradient at delta = 0 (the absolute value is flat there), so we run two
    ascents, one pushing x_hat_i up and one pushing it down, and keep the larger
    change for each input.

    Args:
        model: a trained ToyModel.
        x: clean inputs (B, n) in which feature i is active.
        i: index of the target feature.
        eps: L-infinity radius.
        steps: PGD steps per direction. Step size is 2.5 * eps / steps, so the
            ascent can cross the whole ball.
        clip: if True, keep x + delta inside [0, 1], the range of real features.

    Returns:
        tensor (B,): |x_hat_i(x + delta) - x_hat_i(x)| for the best delta found.
    """
    was_trainable = model.W.requires_grad
    model.requires_grad_(False)  # we only need gradients with respect to delta
    mask = torch.ones(x.shape[1])
    mask[i] = 0.0  # the target feature is never touched
    step_size = 2.5 * eps / steps
    with torch.no_grad():
        clean_out = model(x)[:, i]

    best_change = torch.zeros(len(x))
    for direction in [1.0, -1.0]:
        delta = torch.zeros_like(x)
        for _ in range(steps):
            delta.requires_grad_(True)
            change = model(x + delta)[:, i] - clean_out
            objective = (direction * change).sum()  # inputs are independent, so sum over the batch
            grad, = torch.autograd.grad(objective, delta)
            with torch.no_grad():
                delta = delta + step_size * grad.sign() * mask
                delta = delta.clamp(-eps, eps)
                if clip:
                    delta = (x + delta).clamp(0, 1) - x
        with torch.no_grad():
            change = (model(x + delta)[:, i] - clean_out).abs()
            best_change = torch.maximum(best_change, change)
    model.requires_grad_(was_trainable)
    return best_change


def vulnerability(model, sparsity, eps, n_inputs=200, seed=0, steps=50):
    """Mean |change in x_hat_i| under the attack, for every target feature i.

    For each feature i we draw `n_inputs` inputs from the model's own training
    distribution (same sparsity) and set x_i to a fresh uniform value in
    (0, 1], so feature i is always active.

    Args:
        model: a trained ToyModel.
        sparsity: the sparsity the model was trained with.
        eps: L-infinity radius of the attack.
        n_inputs: inputs per target feature.
        seed: seed for the inputs.
        steps: PGD steps per direction.

    Returns:
        tensor (n,): vulnerability of each target feature.
    """
    generator = torch.Generator().manual_seed(seed)
    n_features = model.W.shape[1]
    result = torch.zeros(n_features)
    for i in range(n_features):
        x = sample_features(n_inputs, sparsity, generator, n_features)
        x[:, i] = 1.0 - torch.rand(n_inputs, generator=generator)  # uniform on (0, 1]
        result[i] = attack_feature(model, x, i, eps, steps).mean()
    return result


def seeds_mean_and_interval(values):
    """Mean over seeds and a normal-approximation 95% interval (mean +/- 1.96 standard errors).

    Args:
        values: 1-D array of per-seed values.

    Returns:
        (mean, low, high) as floats.
    """
    values = np.asarray(values, dtype=float)
    mean = values.mean()
    half_width = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return mean, mean - half_width, mean + half_width

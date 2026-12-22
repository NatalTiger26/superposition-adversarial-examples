"""Metrics for comparing how attacks change the victim's SAE features (project guide, "Our metrics").

Notation: for a clean image x and its attacked version x', z(x) is the SAE
feature vector at one victim layer (F numbers, at most k non-zero) and
dz = z(x') - z(x).

    breadth              how many features an attack changes (L0) and how unevenly (Gini)
    selectivity          how specific each feature is to a class
    interference         do the changed features overlap with the target class's features?
    causal_recovery      does resetting the most-changed features undo the attack?
    sae_fidelity         does the SAE still reconstruct (attacked) activations well?
    superposition_score  how much a victim's frequent features share directions
    participation_ratio  SAE-free count of how many directions the activations use
    bootstrap_ci         percentile interval for a mean (one sample or paired differences)
    bootstrap_diff_ci    percentile interval for a difference of means of two independent groups
"""

import numpy as np
import torch

from src.activations import get_activations, run_from_layer
from src.sae import variance_explained


def gini(values):
    """Gini coefficient of each row of non-negative values.

    0 means the total is spread evenly over all entries. (n - 1) / n means it all
    sits in one entry. A row of zeros gets 0.

    Args:
        values: non-negative tensor (B, n).

    Returns:
        tensor (B,).
    """
    sorted_values, _ = values.sort(dim=1)  # ascending
    n = values.shape[1]
    ranks = torch.arange(1, n + 1, dtype=values.dtype)  # 1..n
    weighted = ((2 * ranks - n - 1) * sorted_values).sum(dim=1)
    total = sorted_values.sum(dim=1)
    return torch.where(total > 0, weighted / (n * total.clamp_min(1e-12)), torch.zeros_like(total))


def breadth(dz, thresh):
    """How many features an attack changes, and how concentrated the change is.

    Args:
        dz: change in feature activations, z(x_adv) - z(x_clean), shape (B, F).
        thresh: a feature counts as changed if |dz_j| > thresh.

    Returns:
        dict with 'l0' (B,) number of changed features per image, and
        'gini' (B,) Gini coefficient of |dz| per image.
    """
    magnitude = dz.abs()
    return {"l0": (magnitude > thresh).sum(dim=1), "gini": gini(magnitude)}


def selectivity(acts, labels, target):
    """Per-feature selectivity for one class: (mu_tar - mu_rest) / (mu_tar + mu_rest).

    mu_tar is the feature's mean activation on images of class `target`, mu_rest
    its mean on all other images. The result lies in [-1, 1]: 1 means the feature
    fires only on the target class, -1 only on other classes. A feature that is
    zero everywhere gets 0 instead of 0/0. Assumes non-negative activations
    (true for our TopK SAE, which has a ReLU).

    Args:
        acts: feature activations (N, F), for example SAE codes of the training images.
        labels: class labels (N,).
        target: the class (int).

    Returns:
        tensor (F,).
    """
    is_target = labels == target
    mu_tar = acts[is_target].mean(dim=0)
    mu_rest = acts[~is_target].mean(dim=0)
    denominator = mu_tar + mu_rest
    return torch.where(denominator > 0, (mu_tar - mu_rest) / denominator.clamp_min(1e-12),
                       torch.zeros_like(denominator))


def top_changed(dz, k):
    """Indices of the k features with the largest |dz| in each row.

    Args:
        dz: (B, F). k: int.

    Returns:
        long tensor (B, k).
    """
    return dz.abs().topk(k, dim=1).indices


def interference(W_dec, changed_idx, target_feats, top=10):
    """For each changed feature, its largest cosine with one of the `top` most target-selective features.

    A high value means the changed feature's decoder direction overlaps with a
    direction the network uses for the target class. That overlap is the
    superposition signature: moving the changed feature also moves the target
    features. A feature is not compared with itself, so a changed feature that
    is itself target-selective does not automatically score 1.

    Args:
        W_dec: SAE decoder (d, F); column j is feature j's direction.
        changed_idx: long tensor (n_changed,), changed features of one image.
        target_feats: selectivity scores for the target class, (F,) (from `selectivity`).
        top: how many of the most target-selective features to compare against.

    Returns:
        tensor (n_changed,): max signed cosine per changed feature.
    """
    directions = W_dec / W_dec.norm(dim=0, keepdim=True).clamp_min(1e-12)
    target_idx = target_feats.topk(top).indices  # (top,)
    cosines = directions[:, changed_idx].T @ directions[:, target_idx]  # (n_changed, top)
    same_feature = changed_idx[:, None] == target_idx[None, :]
    cosines = cosines.masked_fill(same_feature, float("-inf"))
    return cosines.max(dim=1).values


@torch.no_grad()
def causal_recovery(victim, sae, layer, x_adv, x_clean, k, control="random", seed=0):
    """Does resetting the k most-changed SAE features to their clean values undo the attack?

    For each attacked image: encode the attacked activation, set the top-k
    changed features (largest |dz|) back to their clean values, decode, and add
    the attacked activation's SAE error term (a - a_hat). Keeping the error
    term means only the chosen features change. Then run the rest of the victim
    and check whether its prediction returns to the original (clean) prediction.
    The same is done for k features chosen at random, as a control.

    Args:
        victim: nn.Sequential MLP. sae: TopKSAE for `layer`. layer: "h1" or "h2".
        x_adv: attacked images (B, 64). x_clean: the matching clean images (B, 64).
        k: number of features to reset.
        control: "random" picks k features uniformly from the whole dictionary
            (most of them are zero in both images, so resetting them does little).
            "random_active" picks k features uniformly from those active in the
            clean or the attacked code, a stricter control.
        seed: seed for the random control.

    Returns:
        dict with 'top' and 'control' (fractions recovered, floats) and
        'top_per_image', 'control_per_image' (bool tensors (B,), for bootstrapping).
    """
    a_adv = get_activations(victim, x_adv, layer)
    a_clean = get_activations(victim, x_clean, layer)
    z_adv, z_clean = sae.encode(a_adv), sae.encode(a_clean)
    error = a_adv - sae.decode(z_adv)  # the part of a_adv the SAE does not explain
    original = run_from_layer(victim, a_clean, layer).argmax(dim=1)

    def recovered(indices):
        """Bool (B,): does the prediction return to `original` when features `indices` (B, k) are reset?"""
        z_fixed = z_adv.clone()
        z_fixed.scatter_(1, indices, z_clean.gather(1, indices))
        a_fixed = sae.decode(z_fixed) + error
        return run_from_layer(victim, a_fixed, layer).argmax(dim=1) == original

    top_idx = top_changed(z_adv - z_clean, k)
    generator = torch.Generator().manual_seed(seed)
    scores = torch.rand(z_adv.shape, generator=generator)  # a random order of features per image
    if control == "random_active":
        active = (z_adv > 0) | (z_clean > 0)
        # Random scores lie in [0, 1). Adding 2 to inactive features puts them after every
        # active one when sorted, so the first k picks are random active features.
        scores = scores + 2.0 * (~active)
    elif control != "random":
        raise ValueError(f"unknown control {control!r}")
    control_idx = scores.argsort(dim=1)[:, :k]

    top_ok, control_ok = recovered(top_idx), recovered(control_idx)
    return {"top": top_ok.float().mean().item(), "control": control_ok.float().mean().item(),
            "top_per_image": top_ok, "control_per_image": control_ok}


@torch.no_grad()
def sae_fidelity(sae, acts):
    """Variance explained by the SAE on a given batch of activations.

    Used separately on clean and attacked activations. If attacked activations
    are reconstructed much worse, they lie outside what the SAE learned, and
    dz for them is less trustworthy.

    Args:
        sae: TopKSAE. acts: activations (N, d).

    Returns:
        Python float (1 - FVU).
    """
    a_hat, _ = sae(acts)
    return variance_explained(acts, a_hat)


def superposition_score(W_dec, freq, min_freq):
    """Mean squared cosine between the decoder directions of frequently active features.

    0 means the frequent features point in orthogonal directions (no sharing).
    Higher means they share directions more. Only distinct pairs are averaged.

    Args:
        W_dec: SAE decoder (d, F).
        freq: firing rate of each feature (F,) (from `sae.feature_frequency`).
        min_freq: only features with freq >= min_freq are used.

    Returns:
        Python float, or nan if fewer than two features qualify.
    """
    kept = W_dec[:, freq >= min_freq]
    n = kept.shape[1]
    if n < 2:
        return float("nan")
    directions = kept / kept.norm(dim=0, keepdim=True).clamp_min(1e-12)
    cos2 = (directions.T @ directions) ** 2  # (n, n), diagonal is 1
    off_diagonal_sum = cos2.sum() - cos2.diagonal().sum()
    return (off_diagonal_sum / (n * (n - 1))).item()


def participation_ratio(acts):
    """(sum of eigenvalues)^2 / sum of squared eigenvalues of the activation covariance.

    An SAE-free estimate of how many directions the activations really use:
    d for equal variance in d directions, 1 if all variance lies on one direction.

    Args:
        acts: activations (N, d).

    Returns:
        Python float between 1 and d.
    """
    centered = (acts - acts.mean(dim=0)).double()
    covariance = centered.T @ centered / (len(acts) - 1)
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
    return (eigenvalues.sum() ** 2 / (eigenvalues ** 2).sum()).item()


def bootstrap_ci(values, n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap interval for the mean of `values`.

    Resample the values with replacement `n` times, take the mean of each
    resample, and return the alpha/2 and 1 - alpha/2 percentiles of those means.
    For a paired comparison (two attacks on the same images), pass the
    per-image differences. NaNs are dropped first.

    Args:
        values: 1-D array-like of per-image (or per-seed) values.
        n: number of resamples.
        seed: seed for the resampling.
        alpha: 0.05 gives a 95% interval.

    Returns:
        (low, high) as floats, or (nan, nan) if there are no values.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    resampled = rng.choice(values, size=(n, len(values)), replace=True)
    means = resampled.mean(axis=1)
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))


def bootstrap_diff_ci(values_a, values_b, n=1000, seed=0, alpha=0.05):
    """Percentile bootstrap interval for mean(values_a) - mean(values_b), two independent groups.

    Each group is resampled with replacement on its own (unpaired). Use this
    when the two groups are different images or different trained models, for
    example adversarially trained vs standard victims (H5). For the same images
    under two attacks, use `bootstrap_ci` on per-image differences instead.

    Args:
        values_a, values_b: 1-D array-likes. NaNs are dropped.
        n: number of resamples. seed: seed. alpha: 0.05 gives a 95% interval.

    Returns:
        (low, high) as floats, or (nan, nan) if either group is empty.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means_a = rng.choice(a, size=(n, len(a)), replace=True).mean(axis=1)
    means_b = rng.choice(b, size=(n, len(b)), replace=True).mean(axis=1)
    differences = means_a - means_b
    return float(np.percentile(differences, 100 * alpha / 2)), float(np.percentile(differences, 100 * (1 - alpha / 2)))

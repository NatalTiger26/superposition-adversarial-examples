"""TopK sparse autoencoder (Gao et al., 2024), its training loop and quality checks.

For an activation a (d numbers) and a dictionary of F features:

    z     = ReLU(TopK(W_enc (a - b_dec) + b_enc))     (F numbers, at most k non-zero)
    a_hat = W_dec z + b_dec                           (d numbers)

TopK keeps the k largest pre-activations and sets the rest to zero. The ReLU
after it (as in Gao et al.'s code) keeps feature activations non-negative,
which the selectivity metric relies on. Column j of W_dec is feature j's
direction in activation space. Columns are kept at unit length, so the size of
a feature's contribution is carried by z_j alone.

Quality checks (rough bars from the project guide): variance explained about
85% or more, dead features below about 20%, spliced-accuracy drop of a few
points at most.
"""

from pathlib import Path

import torch
from torch import nn

from src.activations import get_activations, run_from_layer

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"


class TopKSAE(nn.Module):
    """TopK sparse autoencoder with d inputs, F dictionary features and k active features."""

    def __init__(self, d, n_features, k):
        super().__init__()
        self.d, self.n_features, self.k = d, n_features, k
        W_dec = torch.randn(d, n_features)
        W_dec = W_dec / W_dec.norm(dim=0, keepdim=True)  # unit-length columns
        self.W_dec = nn.Parameter(W_dec)  # (d, F)
        # Start the encoder as the decoder's transpose (Gao et al.): each feature
        # initially detects the same direction it writes.
        self.W_enc = nn.Parameter(W_dec.T.clone())  # (F, d)
        self.b_enc = nn.Parameter(torch.zeros(n_features))  # (F,)
        self.b_dec = nn.Parameter(torch.zeros(d))  # (d,)

    def pre_activation(self, a):
        """Encoder output before TopK, (B, F), for activations a (B, d)."""
        return (a - self.b_dec) @ self.W_enc.T + self.b_enc

    def encode(self, a):
        """Sparse feature activations z (B, F), with at most k non-zero per row, for a (B, d)."""
        pre = self.pre_activation(a)
        values, indices = pre.topk(self.k, dim=1)
        z = torch.zeros_like(pre)
        z.scatter_(1, indices, torch.relu(values))
        return z

    def decode(self, z):
        """Reconstruction a_hat (B, d) from feature activations z (B, F)."""
        return z @ self.W_dec.T + self.b_dec

    def forward(self, a):
        """Returns (a_hat (B, d), z (B, F)) for activations a (B, d)."""
        z = self.encode(a)
        return self.decode(z), z

    @torch.no_grad()
    def normalize_decoder(self):
        """Rescale every decoder column to unit length (called after each optimiser step)."""
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)


def train_sae(acts, n_features, k, steps=10000, batch=256, lr=1e-3, seed=0, resample_every=250,
              decay_frac=0.3):
    """Train a TopK SAE on a fixed set of activations with mean squared error.

    Schedule: constant learning rate, with dead-feature resampling every
    `resample_every` steps, then a linear decay of the learning rate to 0 over
    the last `decay_frac` of the steps, with no more resampling. The decay lets
    features settle. Without it, rarely used features flicker on and off and
    many end up dead (we measured about 22% dead on layer h2 without it, 9% with it).

    Args:
        acts: training activations (N, d).
        n_features: dictionary size F.
        k: number of active features per input.
        steps: number of Adam steps.
        batch: activations per step, drawn at random from `acts`.
        lr: peak learning rate.
        seed: seed for initialisation and batch order.
        resample_every: if > 0, every this many steps (before the decay phase),
            re-initialise features that did not fire at all during the last window
            (see `resample_dead`). 0 turns resampling off.
        decay_frac: fraction of the steps, at the end, over which the learning rate
            falls linearly to 0.

    Returns:
        (trained TopKSAE in eval mode, list of (step, loss) pairs every 500 steps).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    sae = TopKSAE(acts.shape[1], n_features, k)
    with torch.no_grad():
        sae.b_dec.copy_(acts.mean(dim=0))  # start the decoder bias at the mean activation
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    decay_start = int((1 - decay_frac) * steps)
    fired = torch.zeros(n_features, dtype=torch.bool)  # did each feature fire in this window?
    history = []
    for step in range(1, steps + 1):
        if step > decay_start:
            for group in optimizer.param_groups:
                group["lr"] = lr * (steps - step) / (steps - decay_start)
        idx = torch.randint(len(acts), (batch,), generator=generator)
        a = acts[idx]
        a_hat, z = sae(a)
        # Squared error summed over the d dimensions, averaged over the batch.
        loss = ((a - a_hat) ** 2).sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        sae.normalize_decoder()
        fired |= (z > 0).any(dim=0)
        if resample_every and step % resample_every == 0 and step <= decay_start:
            resample_dead(sae, acts, ~fired, generator)
            fired[:] = False
        if step % 500 == 0:
            history.append((step, loss.item()))
    return sae.eval(), history


@torch.no_grad()
def resample_dead(sae, acts, dead, generator):
    """Point each dead feature at an input the SAE currently reconstructs badly.

    For each dead feature, pick a training activation with probability
    proportional to its squared reconstruction error, and set the feature's
    decoder column to the (unit-length) residual a - a_hat of that input. The
    encoder row is set to the same direction, scaled down, so the feature can
    start firing again.

    Args:
        sae: TopKSAE being trained (changed in place).
        acts: training activations (N, d).
        dead: bool tensor (F,), True for features to resample.
        generator: torch.Generator for reproducibility.
    """
    n_dead = int(dead.sum())
    if n_dead == 0:
        return
    a_hat, _ = sae(acts)
    residual = acts - a_hat  # (N, d)
    errors = (residual ** 2).sum(dim=1)
    chosen = torch.multinomial(errors / errors.sum(), n_dead, replacement=True, generator=generator)
    directions = residual[chosen]
    directions = directions / directions.norm(dim=1, keepdim=True).clamp_min(1e-8)  # (n_dead, d)
    dead_idx = torch.where(dead)[0]
    sae.W_dec.data[:, dead_idx] = directions.T
    sae.W_enc.data[dead_idx] = 0.2 * directions
    sae.b_enc.data[dead_idx] = 0.0


@torch.no_grad()
def variance_explained(a, a_hat):
    """1 - FVU: the fraction of the activations' variance that the reconstruction keeps.

    Args:
        a: activations (N, d). a_hat: reconstructions (N, d).

    Returns:
        Python float. 1 is perfect; 0 is no better than predicting the mean activation.
    """
    residual = ((a - a_hat) ** 2).sum()
    total = ((a - a.mean(dim=0)) ** 2).sum()
    return 1.0 - (residual / total).item()


@torch.no_grad()
def feature_frequency(z):
    """Fraction of inputs on which each feature is active (z_j > 0).

    Args:
        z: feature activations (N, F).

    Returns:
        tensor (F,) with values in [0, 1].
    """
    return (z > 0).float().mean(dim=0)


@torch.no_grad()
def dead_fraction(z):
    """Fraction of dictionary features that never fire on these inputs.

    Args:
        z: feature activations (N, F), usually on a held-out set.

    Returns:
        Python float in [0, 1].
    """
    return (feature_frequency(z) == 0).float().mean().item()


@torch.no_grad()
def spliced_accuracy(victim, sae, x, y, layer):
    """Victim accuracy with the layer's activations replaced by the SAE reconstruction.

    Args:
        victim: nn.Sequential MLP. sae: TopKSAE trained on that layer.
        x: images (N, 64). y: labels (N,). layer: "h1" or "h2".

    Returns:
        dict with
            'original': accuracy of the unchanged victim,
            'spliced': accuracy when a is replaced by a_hat,
            'spliced_with_error': accuracy with a_hat + (a - a_hat). This adds the
                SAE's error back, so it must equal 'original' (sanity check).
    """
    a = get_activations(victim, x, layer)
    a_hat, _ = sae(a)
    original = (run_from_layer(victim, a, layer).argmax(1) == y).float().mean().item()
    spliced = (run_from_layer(victim, a_hat, layer).argmax(1) == y).float().mean().item()
    with_error = a_hat + (a - a_hat)
    spliced_with_error = (run_from_layer(victim, with_error, layer).argmax(1) == y).float().mean().item()
    return {"original": original, "spliced": spliced, "spliced_with_error": spliced_with_error}


def save_sae(sae, path):
    """Save an SAE's sizes and weights to `path` (a .pt file)."""
    torch.save({"d": sae.d, "n_features": sae.n_features, "k": sae.k, "state_dict": sae.state_dict()}, path)


def load_sae(path):
    """Load an SAE saved with `save_sae`. Returns a TopKSAE in eval mode."""
    saved = torch.load(path, weights_only=True)
    sae = TopKSAE(saved["d"], saved["n_features"], saved["k"])
    sae.load_state_dict(saved["state_dict"])
    return sae.eval()


def checkpoint_path(layer, k, multiplier, seed, prefix="sae"):
    """Where an SAE for the notebook victim is saved: checkpoints/<prefix>_<layer>_k<k>_x<mult>_seed<seed>.pt.

    checkpoints/ is gitignored; `make sae` recreates the files.
    """
    return CHECKPOINT_DIR / f"{prefix}_{layer}_k{k}_x{multiplier}_seed{seed}.pt"

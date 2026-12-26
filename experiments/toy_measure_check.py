"""Which way does the participation ratio per width point? A check in the toy model, where superposition is known.

Choice 7 in prereg.md makes `participation_ratio_per_width` H4's primary measure, read as "higher = more
superposition". That direction was written down after the dev H4 readout. The toy model of superposition gives an
independent check that uses no attack and no robustness number: its amount of superposition is known
(`features_per_dimension`: features stored per hidden dimension, about 1 or less means none) and rises with sparsity.

For each of the 25 toy models (5 sparsities x 5 seeds, the same recipe as `make toy`), on 10,000 of the model's own
sparse inputs, compute three measures of its hidden activations h = x W^T and their Spearman correlation with
features per dimension:
  - pr_per_width: participation ratio of h divided by the hidden width (5), as for the victims;
  - sae_score: `superposition_score` of a TopK SAE trained on h, as for the victims (dictionary 4x width = 20, which
    is also the true number of features; k = 2, below the width; features firing on >= 1% of inputs);
  - true_score: the same mean squared cosine computed on the toy's real feature directions (the columns of W with
    norm > 0.5, the "represented" features of `make toy`), the quantity the SAE score tries to recover.
Positive correlation: higher values go with more superposition. Caveat: the toy hidden layer is linear (no ReLU).

    uv run python experiments/toy_measure_check.py      (about 1 minute)
Writes results/toy_measure_check/{per_model.csv, README.md}.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import sae as sae_lib  # noqa: E402
from src import toy  # noqa: E402
from src.metrics import participation_ratio, superposition_score  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
SEEDS = [0, 1, 2, 3, 4]
N_INPUTS = 10_000
SAE_K = 2
SAE_STEPS = 3000
MIN_FREQ = 0.01
REPRESENTED_NORM = 0.5  # configs/toy.yaml


def hidden_activations(model, sparsity, seed):
    """The toy's hidden activations h = x W^T on N_INPUTS of its own sparse inputs (tensor (N, m))."""
    generator = torch.Generator().manual_seed(1000 + seed)
    x = toy.sample_features(N_INPUTS, sparsity, generator)  # (N, n)
    with torch.no_grad():
        return x @ model.W.T


def sae_score(h, seed):
    """`superposition_score` of a TopK SAE (dictionary 4x width, k = SAE_K) trained on h (N, m). Python float."""
    sae, _ = sae_lib.train_sae(h, 4 * h.shape[1], SAE_K, steps=SAE_STEPS, seed=seed)
    with torch.no_grad():
        _, z = sae(h)
    return superposition_score(sae.W_dec.detach(), sae_lib.feature_frequency(z), MIN_FREQ)


def true_score(W):
    """Mean squared cosine between the represented feature directions (columns of W (m, n) with norm > 0.5)."""
    norms = W.norm(dim=0)
    # Give represented features frequency 1 and the rest 0, so superposition_score keeps only the represented ones.
    freq = (norms > REPRESENTED_NORM).float()
    return superposition_score(W, freq, min_freq=0.5)


def pr_per_width(model, sparsity, seed):
    """Participation ratio of the hidden activations on the model's own input distribution, divided by the width.

    Args:
        model: a trained toy.ToyModel (W has shape (m, n)).
        sparsity: the sparsity the model was trained at.
        seed: seed for drawing the inputs.

    Returns:
        Python float in [1/m, 1].
    """
    generator = torch.Generator().manual_seed(1000 + seed)
    x = toy.sample_features(N_INPUTS, sparsity, generator)  # (N, n)
    with torch.no_grad():
        h = x @ model.W.T  # (N, m), the toy's hidden layer
    return participation_ratio(h) / model.W.shape[0]


def main():
    """Train the 25 toy models, measure both quantities, write the table and a README."""
    rows = []
    for sparsity in toy.SPARSITIES:
        for seed in SEEDS:
            model, _ = toy.train_toy(sparsity, seed)
            W = model.W.detach()
            rows.append({"sparsity": sparsity, "seed": seed,
                         "features_per_dimension": toy.features_per_dimension(W),
                         "pr_per_width": pr_per_width(model, sparsity, seed),
                         "sae_score": sae_score(hidden_activations(model, sparsity, seed), seed),
                         "true_score": true_score(W)})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    measures = ["pr_per_width", "sae_score", "true_score"]
    correlations = pd.DataFrame([{"measure": name, "spearman_vs_features_per_dimension":
                                  spearmanr(table["features_per_dimension"], table[name], nan_policy="omit")[0]}
                                 for name in measures])
    by_sparsity = table.groupby("sparsity")[["features_per_dimension"] + measures].mean().round(3)

    out = REPO_ROOT / "results" / "toy_measure_check"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_model.csv", index=False)
    (out / "README.md").write_text(f"""# Toy-model check of the direction of `pr_per_width` (exploratory)

> Generated by `experiments/toy_measure_check.py`. No attack and no robustness number is used.

In the toy model (20 sparse features, 5 hidden dimensions, 5 seeds per sparsity) superposition is known:
`features_per_dimension` rises with sparsity. Here is the participation ratio of the hidden activations per width,
the SAE superposition score (TopK, dictionary 20, k = {SAE_K}) and the true score on the real feature directions,
each on the model's own inputs (means over 5 seeds).

{by_sparsity.to_markdown()}

Spearman correlation with features per dimension across the 25 models (positive = higher value goes with more
superposition):

{correlations.round(2).to_markdown(index=False)}

Caveats: the toy hidden layer is linear and has 5 dimensions, unlike the victim's h2; the SAE's k and steps here
are chosen for the toy, not copied from the victims.
""")
    print(by_sparsity.to_string())
    print(correlations.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

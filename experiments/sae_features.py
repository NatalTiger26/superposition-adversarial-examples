"""Layer 2: look at the default SAE's features.

For each feature: how often it fires on the training images, which digit
classes drive it, its top-activating training digits, and the input gradient
of the feature's pre-activation (which pixels would raise it), as an 8x8 image.
The gradient is a saliency map for one internal feature, averaged over that
feature's top images. It is not an attack and does not touch the victim's output.

Writes to results/sae/:
    features_<layer>.csv                     one row per feature
    figures/feature_contact_sheet_<layer>.png the 32 most frequently active features

Run after experiments/train_sae.py: uv run python experiments/sae_features.py   (or: make sae)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src import sae as sae_lib  # noqa: E402
from src.activations import collect, get_activations  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import DIVERGING, TEXT_SECONDARY, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def feature_table(z, labels):
    """Per-feature statistics on the training images.

    Args:
        z: feature activations (N, F). labels: digit labels (N,).

    Returns:
        DataFrame with one row per feature: frequency, mean activation when active,
        mean activation per class (class_0 ... class_9), and the class with the highest mean.
    """
    frequency = sae_lib.feature_frequency(z)
    active_sum = z.sum(dim=0)
    active_count = (z > 0).sum(dim=0).clamp_min(1)
    class_means = torch.stack([z[labels == c].mean(dim=0) for c in range(10)], dim=1)  # (F, 10)
    table = pd.DataFrame({"feature": np.arange(z.shape[1]), "frequency": frequency.numpy(),
                          "mean_when_active": (active_sum / active_count).numpy(),
                          "top_class": class_means.argmax(dim=1).numpy()})
    for c in range(10):
        table[f"class_{c}"] = class_means[:, c].numpy()
    return table


def input_gradient(victim, sae, layer, x):
    """Gradient of a feature's pre-activation with respect to the input pixels.

    Args:
        victim: nn.Sequential. sae: TopKSAE for `layer`.
        layer: "h1" or "h2". x: images (n, 64), the feature's top-activating images.

    Returns:
        function feature index -> gradient (64,) averaged over the n images.
    """
    def gradient_for(feature):
        """Gradient (64,) of feature `feature`'s pre-activation, averaged over the images x."""
        x_in = x.clone().requires_grad_(True)
        pre = sae.pre_activation(get_activations(victim, x_in, layer))[:, feature]
        grad, = torch.autograd.grad(pre.sum(), x_in)
        return grad.mean(dim=0)
    return gradient_for


def contact_sheet(m, sae, layer, z, table, path, n_features=32, n_top=6):
    """One row per feature: its top training digits, then its input gradient. Two blocks of rows side by side."""
    order = table.sort_values("frequency", ascending=False)["feature"].values[:n_features]
    x_train = m.X[m.train]
    rows_per_block = n_features // 2
    n_cols = 2 * (n_top + 1) + 1  # two blocks plus a spacer column
    fig, axes = plt.subplots(rows_per_block, n_cols, figsize=(0.62 * n_cols, 0.68 * rows_per_block))
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for position, feature in enumerate(order):
        row, block = position % rows_per_block, position // rows_per_block
        first_col = block * (n_top + 2)
        top_images = torch.topk(z[:, feature], n_top).indices
        for j, image_index in enumerate(top_images):
            axes[row, first_col + j].imshow(x_train[image_index].reshape(8, 8), cmap="gray", vmin=-1, vmax=1)
        gradient = input_gradient(m.V, sae, layer, x_train[top_images])(feature)
        limit = gradient.abs().max().item() + 1e-12
        axes[row, first_col + n_top].imshow(gradient.reshape(8, 8), cmap=DIVERGING, vmin=-limit, vmax=limit)
        freq = table.loc[feature, "frequency"]
        axes[row, first_col].set_ylabel(f"f{feature}\n{100 * freq:.0f}%", rotation=0, ha="right", va="center",
                                        fontsize=7, color=TEXT_SECONDARY)
        if row == 0:
            axes[row, first_col].set_title("top digits →", fontsize=7, loc="left", color=TEXT_SECONDARY)
            axes[row, first_col + n_top].set_title("gradient", fontsize=7, color=TEXT_SECONDARY)
    fig.suptitle(f"SAE features at layer {layer}: {n_features} most frequent (label: index, firing rate). "
                 f"Gradient: red raises the feature, blue lowers it", fontsize=9, y=0.995)
    fig.subplots_adjust(top=0.95, hspace=0.12, wspace=0.08)
    save(fig, path)


def main():
    """Load the default SAE for each layer, then write its feature table and contact sheet."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "sae.yaml"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "sae"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_style()

    m = load_all()
    default = config["default"]
    for layer in config["layers"]:
        path = sae_lib.checkpoint_path(layer, default["k"], default["multiplier"], config["sweep_seed"])
        if not path.exists():
            sys.exit(f"Missing {path}. Run experiments/train_sae.py (make sae) first.")
        sae = sae_lib.load_sae(path)
        with torch.no_grad():
            z = sae.encode(collect(m.V, m.X[m.train], layer))
        table = feature_table(z, m.Y[m.train])
        table.to_csv(out / f"features_{layer}.csv", index=False)
        contact_sheet(m, sae, layer, z, table, out / "figures" / f"feature_contact_sheet_{layer}.png")
        print(f"{layer}: {len(table)} features, {int((table['frequency'] > 0).sum())} fire on training images")
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()

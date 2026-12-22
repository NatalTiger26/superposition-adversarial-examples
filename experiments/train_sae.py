"""Layer 2: train TopK SAEs on the victim's hidden activations and check their quality.

SAEs are trained on the victim's activations for the TRAINING images. Quality
is measured on the training images and on the dev batch (held out from SAE
training). The holdout images are never used.

Writes to results/sae/:
    quality.csv           one row per (layer, k, multiplier, seed)
    figures/sae_sweep.png variance explained and dead fraction across the sweep
    README.md             quality table, whether the guide's bars are met, the default
and saves the default SAE for each layer to checkpoints/sae_<layer>_k<k>_x<mult>_seed<seed>.pt.

Run: uv run python experiments/train_sae.py   (or: make sae)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src import sae as sae_lib  # noqa: E402
from src.activations import collect, layer_width  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import SERIES, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def evaluate(sae, m, layer, acts_train, acts_dev, x_dev, y_dev):
    """Quality of one SAE on the training images and on the dev batch.

    Args:
        sae: TopKSAE. m: NotebookSetup. layer: "h1" or "h2".
        acts_train: training activations (1347, d). acts_dev: dev activations (200, d).
        x_dev, y_dev: dev images (200, 64) and labels (200,).

    Returns:
        dict of floats: variance explained, dead fraction, mean L0, accuracies and the spliced drop.
    """
    with torch.no_grad():
        a_hat_train, z_train = sae(acts_train)
        a_hat_dev, z_dev = sae(acts_dev)
    spliced_train = sae_lib.spliced_accuracy(m.V, sae, m.X[m.train], m.Y[m.train], layer)
    spliced_dev = sae_lib.spliced_accuracy(m.V, sae, x_dev, y_dev, layer)
    # Sanity check (T3.3): adding the error back must give the original accuracy. a_hat + (a - a_hat)
    # can differ from a by about 1e-7, so only an exact tie in the logits could break this; warn, don't crash.
    if spliced_dev["spliced_with_error"] != spliced_dev["original"]:
        print(f"Warning: spliced_with_error {spliced_dev['spliced_with_error']} != original {spliced_dev['original']}")
    return {
        "variance_explained_train": sae_lib.variance_explained(acts_train, a_hat_train),
        "variance_explained_dev": sae_lib.variance_explained(acts_dev, a_hat_dev),
        "dead_fraction_train": sae_lib.dead_fraction(z_train),
        "dead_fraction_dev": sae_lib.dead_fraction(z_dev),
        "mean_l0_dev": (z_dev > 0).float().sum(dim=1).mean().item(),
        "accuracy_train": spliced_train["original"],
        "spliced_accuracy_train": spliced_train["spliced"],
        "accuracy_dev": spliced_dev["original"],
        "spliced_accuracy_dev": spliced_dev["spliced"],
        "spliced_drop_dev": spliced_dev["original"] - spliced_dev["spliced"],
    }


def meets_bars(row, bars):
    """True if a quality row meets all three rough bars from the guide (dev batch)."""
    return (row["variance_explained_dev"] >= bars["variance_explained"]
            and row["dead_fraction_dev"] <= bars["dead_fraction"]
            and row["spliced_drop_dev"] <= bars["spliced_drop"])


def plot_sweep(quality, config, path):
    """Variance explained and dead fraction (dev batch) against dictionary multiplier, per layer and k."""
    sweep = quality[quality["seed"] == config["sweep_seed"]]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for col, layer in enumerate(config["layers"]):
        for color, k in zip(SERIES, config["ks"]):
            rows = sweep[(sweep["layer"] == layer) & (sweep["k"] == k)].sort_values("multiplier")
            axes[0, col].plot(rows["multiplier"], rows["variance_explained_dev"], marker="o", color=color,
                              label=f"k = {k}")
            axes[1, col].plot(rows["multiplier"], rows["dead_fraction_dev"], marker="o", color=color,
                              label=f"k = {k}")
        axes[0, col].axhline(config["bars"]["variance_explained"], color="#8a8984", linestyle="--", linewidth=1)
        axes[1, col].axhline(config["bars"]["dead_fraction"], color="#8a8984", linestyle="--", linewidth=1)
        axes[0, col].set_title(f"layer {layer} (width {int(sweep[sweep['layer'] == layer]['width'].iloc[0])})")
        axes[1, col].set_xlabel("dictionary size / layer width")
        axes[1, col].set_xscale("log", base=2)
        axes[1, col].set_xticks(config["multipliers"])
        axes[1, col].set_xticklabels([f"{mult}x" for mult in config["multipliers"]])
        axes[1, col].minorticks_off()
    axes[0, 0].set_ylabel("variance explained (dev)")
    axes[1, 0].set_ylabel("dead fraction (dev)")
    axes[0, 0].legend()
    fig.suptitle("SAE sweep on the victim (dashed lines: rough quality bars)")
    save(fig, path)


def write_readme(quality, config, path):
    """Quality table, the bar check for every setting, and the default with its seed spread."""
    bars = config["bars"]
    default = config["default"]
    quality = quality.copy()
    quality["meets_bars"] = quality.apply(lambda row: meets_bars(row, bars), axis=1)
    columns = ["layer", "width", "k", "multiplier", "n_features", "seed", "variance_explained_train",
               "variance_explained_dev", "dead_fraction_train", "dead_fraction_dev", "spliced_accuracy_dev",
               "spliced_drop_dev", "meets_bars"]
    sweep = quality[quality["seed"] == config["sweep_seed"]][columns].round(3)

    is_default = (quality["k"] == default["k"]) & (quality["multiplier"] == default["multiplier"])
    default_rows = quality[is_default]
    lines = []
    for layer, rows in default_rows.groupby("layer"):
        ve, dead, drop = rows["variance_explained_dev"], rows["dead_fraction_dev"], rows["spliced_drop_dev"]
        n_pass = int(rows["meets_bars"].sum())
        lines.append(
            f"- **{layer}** ({len(rows)} seeds): variance explained {ve.mean():.3f} "
            f"(range {ve.min():.3f} to {ve.max():.3f}), dead fraction {dead.mean():.3f} "
            f"(range {dead.min():.3f} to {dead.max():.3f}; on the training images "
            f"{rows['dead_fraction_train'].mean():.3f}), spliced-accuracy drop {100 * drop.mean():.1f} points. "
            f"Meets all three bars in {n_pass} of {len(rows)} seeds."
        )
    all_pass = bool(default_rows["meets_bars"].all())
    verdict = ("The default meets all three bars for both layers and every seed."
               if all_pass else
               "The default does NOT meet every bar for every layer and seed. See the rows above; the main "
               "analysis layer is h2.")
    passing = sweep[sweep["meets_bars"]][["layer", "k", "multiplier"]]
    passing_text = ", ".join(f"{r.layer} k={r.k} {r.multiplier}x" for r in passing.itertuples()) or "none"

    text = f"""# Layer 2: SAE quality on the victim

_Generated by `experiments/train_sae.py` (config `configs/sae.yaml`). Rerun with `make sae`._

TopK SAEs trained on the victim's hidden activations for the {int(quality['n_train'].iloc[0])} training images,
{config['steps']} Adam steps, dead-feature resampling every {config['resample_every']} steps, then a linear
learning-rate decay over the last {int(100 * config['decay_frac'])}%. Quality is measured on the training images
and on the 200-image dev batch, which the SAE never saw. The holdout is not used.

## Rough bars from the project guide (dev batch)

Variance explained at least {bars['variance_explained']}, dead fraction at most {bars['dead_fraction']},
spliced-accuracy drop at most {int(100 * bars['spliced_drop'])} points ("a few points"). These are our own rules
of thumb for this tiny model, not published standards.

## Default: k = {default['k']}, dictionary {default['multiplier']}x the layer width

{chr(10).join(lines)}

**{verdict}**

Why this default: it was fixed in advance in the project guide (about 8 active features, dictionary 4x the
width), before looking at these numbers, and the sweep below shows it sits in a reasonable place. Smaller k
explains less variance. Larger dictionaries leave more features dead, because there are only 1,347 training
activations to learn from. Sweep settings that meet all three bars (seed {config['sweep_seed']}): {passing_text}.

Caveat: with only 200 dev images, a feature that fires on fewer than about 1 in 200 inputs can look dead
there, so the dev dead fraction overstates the problem. The training-image dead fraction is also given.

## Sweep (seed {config['sweep_seed']})

{sweep.to_markdown(index=False)}

## Files

- `quality.csv`: every setting and seed
- `figures/sae_sweep.png`: variance explained and dead fraction across the sweep
- `figures/feature_contact_sheet_<layer>.png`: top-activating digits and input gradients (from `experiments/sae_features.py`)
- Default SAEs are saved to `checkpoints/` (gitignored). `make sae` recreates them.
"""
    path.write_text(text)


def main():
    """Run the SAE sweep and the default seeds, write the quality table, figure and README."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "sae.yaml"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "sae"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "checkpoints").mkdir(exist_ok=True)
    setup_style()

    m = load_all()
    x_dev, y_dev, _ = m.get_batch(m.dev_idx)
    default = config["default"]
    rows = []
    for layer in config["layers"]:
        acts_train = collect(m.V, m.X[m.train], layer)
        acts_dev = collect(m.V, x_dev, layer)
        width = layer_width(m.V, layer)
        # The full sweep with one seed, plus extra seeds for the default setting.
        runs = [(k, mult, config["sweep_seed"]) for k in config["ks"] for mult in config["multipliers"]]
        runs += [(default["k"], default["multiplier"], seed) for seed in config["default_seeds"]
                 if seed != config["sweep_seed"]]
        for k, multiplier, seed in runs:
            start = time.time()
            sae, _ = sae_lib.train_sae(acts_train, multiplier * width, k, steps=config["steps"], seed=seed,
                                       resample_every=config["resample_every"], decay_frac=config["decay_frac"])
            row = {"layer": layer, "width": width, "k": k, "multiplier": multiplier,
                   "n_features": multiplier * width, "seed": seed, "n_train": len(acts_train),
                   **evaluate(sae, m, layer, acts_train, acts_dev, x_dev, y_dev)}
            rows.append(row)
            if k == default["k"] and multiplier == default["multiplier"]:
                sae_lib.save_sae(sae, sae_lib.checkpoint_path(layer, k, multiplier, seed))
            print(f"{layer} k={k} {multiplier}x seed {seed}: VE dev {row['variance_explained_dev']:.3f}, "
                  f"dead dev {row['dead_fraction_dev']:.3f}, spliced drop {row['spliced_drop_dev']:.3f} "
                  f"({time.time() - start:.1f}s)")

    quality = pd.DataFrame(rows)
    quality.to_csv(out / "quality.csv", index=False)
    plot_sweep(quality, config, out / "figures" / "sae_sweep.png")
    write_readme(quality, config, out / "README.md")
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()

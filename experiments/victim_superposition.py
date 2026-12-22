"""H4: how much superposition does each retrained victim have at h2?

For every victim from experiments/train_victims.py: train one TopK SAE on its h2
activations for the training images (dictionary 4x the width, k = 8, as for the
main SAE), then compute
  - superposition_score: mean squared cosine between decoder directions of
    features active on at least min_freq of the training images (SAE-based);
  - participation_ratio of the h2 activation covariance (SAE-free).
SAE quality per victim is saved too, because a poor SAE makes its score less
trustworthy.

Writes results/victims/superposition.csv, results/victims/summary.csv and
results/victims/figures/superposition_vs_width.png, plus a README.

Run after experiments/train_victims.py: uv run python experiments/victim_superposition.py   (or: make victims)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.train_victims import victim_settings  # noqa: E402
from src import metrics, victims  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import SERIES, plt, save, setup_style  # noqa: E402
from src.toy import seeds_mean_and_interval  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def measure(model, width, m, x_dev, config, seed):
    """Train an SAE on one victim's h2 and return its superposition measures and SAE quality.

    Args:
        model: victim nn.Sequential. width: its h2 width. m: NotebookSetup.
        x_dev: dev images (200, 64). config: parsed configs/victims.yaml. seed: SAE seed.

    Returns:
        dict of floats: superposition_score, n_frequent_features, participation_ratio (and per width),
        frac_zero_activations, SAE variance explained (train, dev) and dead fraction (train).
    """
    acts_train = collect(model, m.X[m.train], "h2")
    acts_dev = collect(model, x_dev, "h2")
    sae, _ = sae_lib.train_sae(acts_train, config["sae"]["multiplier"] * width, config["sae"]["k"], seed=seed)
    with torch.no_grad():
        a_hat_train, z_train = sae(acts_train)
        a_hat_dev, z_dev = sae(acts_dev)
    freq = sae_lib.feature_frequency(z_train)
    return {
        "superposition_score": metrics.superposition_score(sae.W_dec.detach(), freq, config["min_freq"]),
        "n_frequent_features": int((freq >= config["min_freq"]).sum()),
        "participation_ratio": metrics.participation_ratio(acts_train),
        "participation_ratio_per_width": metrics.participation_ratio(acts_train) / width,
        "frac_zero_activations": (acts_train == 0).float().mean().item(),
        "sae_variance_explained_train": sae_lib.variance_explained(acts_train, a_hat_train),
        "sae_variance_explained_dev": sae_lib.variance_explained(acts_dev, a_hat_dev),
        "sae_dead_fraction_train": sae_lib.dead_fraction(z_train),
    }


def summarise(table):
    """Mean over seeds and a 95% interval (mean +/- 1.96 SE) per victim type."""
    rows = []
    for (width, l1), group in table.groupby(["width", "l1"]):
        row = {"width": width, "l1": l1, "n_seeds": len(group)}
        for column in ["superposition_score", "participation_ratio", "participation_ratio_per_width",
                       "frac_zero_activations", "sae_variance_explained_dev", "dev_accuracy"]:
            mean, low, high = seeds_mean_and_interval(group[column])
            row.update({column: mean, f"{column}_low": low, f"{column}_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def plot(summary, path):
    """Superposition score and participation ratio against width (L1 variant as a separate marker)."""
    standard = summary[summary["l1"] == 0].sort_values("width")
    penalised = summary[summary["l1"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, label in [(axes[0], "superposition_score", "superposition score (SAE)"),
                              (axes[1], "participation_ratio", "participation ratio (no SAE)")]:
        error = [standard[column] - standard[f"{column}_low"], standard[f"{column}_high"] - standard[column]]
        ax.errorbar(standard["width"], standard[column], yerr=error, marker="o", capsize=3, color=SERIES[0],
                    label="standard")
        error_l1 = [penalised[column] - penalised[f"{column}_low"], penalised[f"{column}_high"] - penalised[column]]
        ax.errorbar(penalised["width"], penalised[column], yerr=error_l1, marker="s", markersize=8, capsize=3,
                    color=SERIES[1], linestyle="none", label=f"L1 penalty ({penalised['l1'].iloc[0]})")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(summary["width"].unique()))
        ax.set_xticklabels([str(w) for w in sorted(summary["width"].unique())])
        ax.minorticks_off()
        ax.set_xlabel("width of h2")
        ax.set_ylabel(label)
    axes[0].legend()
    fig.suptitle(f"Superposition at h2 of the retrained victims ({int(summary['n_seeds'].max())} seeds, 95% interval)")
    save(fig, path)


def write_readme(summary, path):
    """Table of the summary and a note on how to read it."""
    columns = ["width", "l1", "n_seeds", "dev_accuracy", "superposition_score", "superposition_score_low",
               "superposition_score_high", "participation_ratio", "participation_ratio_per_width",
               "frac_zero_activations", "sae_variance_explained_dev"]
    text = f"""# H4 victims: clean accuracy and superposition at h2

_Generated by `experiments/train_victims.py` and `experiments/victim_superposition.py` (config `configs/victims.yaml`).
Rerun with `make victims`._

Victims: 64 -> 96 -> width -> 10, trained on the notebook's training images with Adam and cross-entropy (our recipe;
the notebook victim's recipe is not given), plus an L1 activation penalty on h2 at width 64. One TopK SAE per victim
on h2 (dictionary 4x width, k = 8). Robustness to the two attacks is NOT measured here: that needs the graded attack
functions and is the next step (H4).

- `superposition_score`: mean squared cosine between SAE decoder directions of features active on at least 1% of
  training images. Higher = frequent features share directions more.
- `participation_ratio`: (sum of covariance eigenvalues)^2 / sum of squared eigenvalues of the h2 activations.
  The number of directions the activations effectively use. `participation_ratio_per_width` divides by the width.
- Accuracies: training images and dev batch only (the dev batch was selected as images the notebook victim gets
  right, so dev accuracy is an easy-image check). Intervals: mean +/- 1.96 SE over seeds.

{summary[columns].round(4).to_markdown(index=False)}

Files: `accuracies.csv` (every victim), `superposition.csv` (every victim), `summary.csv`,
`figures/superposition_vs_width.png`.
"""
    path.write_text(text)


def main():
    """Measure superposition for every saved victim, then write the tables, figure and README."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "victims.yaml"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "victims"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_style()

    m = load_all()
    x_dev, _, _ = m.get_batch(m.dev_idx)
    accuracies = pd.read_csv(out / "accuracies.csv")
    rows = []
    for width, l1 in victim_settings(config):
        for seed in config["seeds"]:
            name = victims.victim_name(width, seed, l1)
            path = victims.CHECKPOINT_DIR / f"{name}.pt"
            if not path.exists():
                sys.exit(f"Missing {path}. Run experiments/train_victims.py (make victims) first.")
            start = time.time()
            model, _, _ = victims.load_victim(path)
            row = {"name": name, "width": width, "l1": l1, "seed": seed,
                   **measure(model, width, m, x_dev, config, seed)}
            rows.append(row)
            print(f"{name}: score {row['superposition_score']:.4f}, PR {row['participation_ratio']:.2f}, "
                  f"SAE VE dev {row['sae_variance_explained_dev']:.3f} ({time.time() - start:.1f}s)")

    table = pd.DataFrame(rows).merge(accuracies[["name", "train_accuracy", "dev_accuracy"]], on="name")
    table.to_csv(out / "superposition.csv", index=False)
    summary = summarise(table)
    summary.to_csv(out / "summary.csv", index=False)
    plot(summary, out / "figures" / "superposition_vs_width.png")
    write_readme(summary, out / "README.md")
    print(summary.round(4).to_string(index=False))
    if np.isnan(table["superposition_score"]).any():
        print("Warning: some victims had fewer than two frequent SAE features (score is NaN).")


if __name__ == "__main__":
    main()

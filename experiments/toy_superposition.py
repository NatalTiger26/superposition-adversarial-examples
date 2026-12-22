"""Layer 1: does the interference attack get stronger as the toy model moves into superposition?

Trains the toy model (src/toy.py) at every sparsity and seed in configs/toy.yaml,
attacks every feature at every epsilon, and writes to results/toy/:
    models.csv          one row per trained model (superposition measures, loss)
    features.csv        one row per feature per model (norm, dimensionality)
    vulnerability.csv   one row per model, epsilon and target feature
    summary.csv         mean over seeds with a 95% interval, per sparsity and epsilon
    figures/            W^T W heatmaps, vulnerability vs sparsity, vulnerability vs superposition
    README.md           a plain-language paragraph generated from the numbers

Run: uv run python experiments/toy_superposition.py   (or: make toy)
"""

import argparse
import sys
from pathlib import Path

# Make `import src` work when this file is run as a script from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from src import toy  # noqa: E402
from src.plotting import DIVERGING, SERIES, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def run(config):
    """Train and attack every model. Returns (models, features, vulnerability) DataFrames and seed-0 W per sparsity."""
    model_rows, feature_rows, vuln_rows = [], [], []
    example_W = {}
    for sparsity in config["sparsities"]:
        for seed in config["seeds"]:
            model, loss = toy.train_toy(sparsity, seed, steps=config["train_steps"])
            W = model.W.detach()
            norms = toy.feature_norms(W)
            dims = toy.feature_dimensionality(W)
            represented = norms > config["represented_norm"]
            if seed == config["seeds"][0]:
                example_W[sparsity] = W.numpy()
            model_rows.append({
                "sparsity": sparsity, "seed": seed, "final_loss": loss,
                "features_per_dim": toy.features_per_dimension(W),
                "n_represented": int(represented.sum()),
                # Mean D over all features is always about m/n (dimensions are shared out),
                # so the informative number is the mean over represented features.
                "mean_dim_represented": dims[represented].mean().item(),
            })
            for i in range(W.shape[1]):
                feature_rows.append({"sparsity": sparsity, "seed": seed, "feature": i,
                                     "importance": toy.importances()[i].item(),
                                     "norm": norms[i].item(), "dimensionality": dims[i].item(),
                                     "represented": bool(represented[i])})
            for eps in config["epsilons"]:
                per_feature = toy.vulnerability(model, sparsity, eps, n_inputs=config["inputs_per_feature"],
                                                seed=seed, steps=config["attack_steps"])
                for i, value in enumerate(per_feature.tolist()):
                    vuln_rows.append({"sparsity": sparsity, "seed": seed, "eps": eps, "feature": i,
                                      "vulnerability": value, "represented": bool(represented[i])})
            print(f"sparsity {sparsity:.2f} seed {seed}: loss {loss:.4f}, "
                  f"{int(represented.sum())} features represented")
    return pd.DataFrame(model_rows), pd.DataFrame(feature_rows), pd.DataFrame(vuln_rows), example_W


def summarise(models, vuln):
    """Per sparsity and epsilon: mean over seeds and a 95% interval of each model's mean vulnerability."""
    per_model_all = vuln.groupby(["sparsity", "eps", "seed"])["vulnerability"].mean()
    per_model_rep = vuln[vuln["represented"]].groupby(["sparsity", "eps", "seed"])["vulnerability"].mean()
    rows = []
    for (sparsity, eps), group in per_model_all.groupby(level=["sparsity", "eps"]):
        mean, low, high = toy.seeds_mean_and_interval(group.values)
        rep = per_model_rep.loc[(sparsity, eps)]
        rep_mean, rep_low, rep_high = toy.seeds_mean_and_interval(rep.values)
        seeds = models[models["sparsity"] == sparsity]
        rows.append({"sparsity": sparsity, "eps": eps,
                     "vulnerability_mean": mean, "vulnerability_low": low, "vulnerability_high": high,
                     "vulnerability_represented_mean": rep_mean,
                     "vulnerability_represented_low": rep_low, "vulnerability_represented_high": rep_high,
                     "features_per_dim_mean": seeds["features_per_dim"].mean(),
                     "n_represented_mean": seeds["n_represented"].mean(),
                     "mean_dim_represented": seeds["mean_dim_represented"].mean()})
    return pd.DataFrame(rows)


def plot_gram(example_W, path):
    """One W^T W heatmap per sparsity (first seed)."""
    sparsities = sorted(example_W)
    fig, axes = plt.subplots(1, len(sparsities), figsize=(3.0 * len(sparsities), 2.9))
    limit = max(np.abs(W.T @ W).max() for W in example_W.values())
    for ax, sparsity in zip(axes, sparsities):
        W = example_W[sparsity]
        image = ax.imshow(W.T @ W, cmap=DIVERGING, vmin=-limit, vmax=limit)
        ax.set_title(f"S = {sparsity}")
        ax.set_xticks([0, 19])
        ax.set_yticks([0, 19])
        ax.grid(False)
    axes[0].set_ylabel("feature i")
    for ax in axes:
        ax.set_xlabel("feature j")
    fig.colorbar(image, ax=axes, shrink=0.8, label="W_i · W_j")
    fig.suptitle("W^T W: diagonal = features kept, off-diagonal = interference (seed 0)", y=0.98)
    save(fig, path)


def plot_vulnerability(summary, n_seeds, path):
    """Vulnerability vs sparsity, one line per epsilon, 95% intervals over `n_seeds` seeds."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for color, (eps, group) in zip(SERIES, summary.groupby("eps")):
        x = 1 / (1 - group["sparsity"])  # 1, 3.3, 10, 33, 100: evenly spaced on a log axis
        y = group["vulnerability_mean"]
        error = [y - group["vulnerability_low"], group["vulnerability_high"] - y]
        ax.errorbar(x, y, yerr=error, color=color, marker="o", capsize=3, label=f"ε = {eps}")
    sparsities = sorted(summary["sparsity"].unique())
    ax.set_xscale("log")
    ax.set_xticks([1 / (1 - s) for s in sparsities])
    ax.set_xticklabels([f"{s}" for s in sparsities])
    ax.minorticks_off()
    ax.set_xlabel("feature sparsity S")
    ax.set_ylabel("mean |change in x̂_i|")
    ax.set_title(f"Interference attack on the toy model ({n_seeds} seeds, 95% interval)")
    ax.legend(title="attack radius")
    save(fig, path)


def plot_vs_superposition(models, vuln, eps, path):
    """Each model's vulnerability at one epsilon against its features per dimension."""
    per_model = vuln[vuln["eps"] == eps].groupby(["sparsity", "seed"])["vulnerability"].mean()
    merged = models.set_index(["sparsity", "seed"]).join(per_model)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.scatter(merged["features_per_dim"], merged["vulnerability"], s=40, color=SERIES[0],
               edgecolor="white", linewidth=1)
    ax.axvline(1.0, color="#8a8984", linewidth=1, linestyle="--")
    ax.text(1.03, ax.get_ylim()[1] * 0.92, "1 feature per dimension", color="#52514e", fontsize=9)
    ax.set_xlabel("features per hidden dimension, ||W||²_F / m")
    ax.set_ylabel(f"mean |change in x̂_i| at ε = {eps}")
    ax.set_title(f"Superposition vs interference ({len(merged)} models)")
    save(fig, path)
    return spearmanr(merged["features_per_dim"], merged["vulnerability"])[0]


def write_readme(summary, models, rho, config, path):
    """A plain-language result paragraph built from the numbers, plus the summary table."""
    eps = config["headline_eps"]
    at_eps = summary[summary["eps"] == eps].set_index("sparsity")
    first, last = min(at_eps.index), max(at_eps.index)
    v_first, v_last = at_eps.loc[first, "vulnerability_mean"], at_eps.loc[last, "vulnerability_mean"]
    trend = "rises" if v_last > v_first else "does not rise"
    paragraph = (
        f"We trained the toy model of superposition (20 sparse features squeezed through 5 hidden neurons) "
        f"at {len(config['sparsities'])} sparsities with {len(config['seeds'])} seeds each, then attacked it: every input feature "
        f"except the target feature could change by at most ε, and we measured how far the target's output "
        f"moved. With dense features (S = {first}) the model keeps about "
        f"{at_eps.loc[first, 'n_represented_mean']:.0f} features ({at_eps.loc[first, 'features_per_dim_mean']:.1f} "
        f"per hidden neuron), and the attack moves the target output by {v_first:.3f} on average "
        f"(ε = {eps}). With the sparsest features (S = {last}) the "
        f"model stores {at_eps.loc[last, 'features_per_dim_mean']:.1f} features per neuron, and the same attack "
        f"moves the target output by {v_last:.3f}, so vulnerability {trend} with sparsity "
        f"({v_last / max(v_first, 1e-9):.0f} times the dense value). Across all {len(models)} models, "
        f"vulnerability tracks the amount of superposition (Spearman ρ = {rho:.2f} between features per neuron "
        f"and vulnerability). The target feature itself is never touched, so any change has to come from other "
        f"features that share its direction: that is the interference superposition creates. This supports the "
        f"premise of the project where superposition is known exactly. It does not show that the digit victim "
        f"works the same way. That is what Layer 2 tests."
    )
    table = summary[["sparsity", "eps", "vulnerability_mean", "vulnerability_low", "vulnerability_high",
                     "vulnerability_represented_mean", "features_per_dim_mean", "n_represented_mean",
                     "mean_dim_represented"]].round(4)
    text = f"""# Layer 1: toy model of superposition

_Generated by `experiments/toy_superposition.py` (config `configs/toy.yaml`). Rerun with `make toy`._

## Result

{paragraph}

## Setup

- Model: `x_hat = ReLU(W^T W x + b)`, n = 20 features, m = 5 hidden, importance I_i = 0.9^i, importance-weighted squared error, Adam (lr 1e-3, batch 1024, {config['train_steps']} steps).
- Sparsity S: each feature is 0 with probability S, otherwise uniform on [0, 1).
- Attack: PGD in an L-infinity ball of radius ε with δ_i = 0 (the target feature is never changed) and x + δ kept in [0, 1]. Two ascents per input (push x_hat_i up, push it down), keep the larger |change|. {config['attack_steps']} steps each, {config['inputs_per_feature']} inputs per target feature drawn from the model's own data distribution with feature i forced active.
- Vulnerability of a model = mean |change in x_hat_i| over all 20 target features and their inputs. "Represented" features have ||W_i|| > {config['represented_norm']}. Dropped features have vulnerability near 0 by construction, so the represented-only mean is also given.
- Intervals: mean ± 1.96 standard errors over the {len(config['seeds'])} seeds.

## Numbers

{table.to_markdown(index=False)}

## Files

- `models.csv`, `features.csv`, `vulnerability.csv`, `summary.csv`
- `figures/wtw_heatmaps.png`: W^T W per sparsity (seed 0)
- `figures/vulnerability_vs_sparsity.png`: vulnerability vs sparsity for each ε
- `figures/vulnerability_vs_superposition.png`: each model's vulnerability (ε = {eps}) vs features per dimension
"""
    path.write_text(text)


def main():
    """Train and attack every toy model in the config, then write the CSVs, figures and README."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "toy.yaml"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "toy"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_style()

    models, features, vuln, example_W = run(config)
    summary = summarise(models, vuln)
    models.to_csv(out / "models.csv", index=False)
    features.to_csv(out / "features.csv", index=False)
    vuln.to_csv(out / "vulnerability.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)

    plot_gram(example_W, out / "figures" / "wtw_heatmaps.png")
    plot_vulnerability(summary, len(config["seeds"]), out / "figures" / "vulnerability_vs_sparsity.png")
    rho = plot_vs_superposition(models, vuln, config["headline_eps"],
                                out / "figures" / "vulnerability_vs_superposition.png")
    write_readme(summary, models, rho, config, out / "README.md")
    print(summary.round(4).to_string(index=False))
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()

"""The report's and slides' summary figures, drawn from results that already exist (no new attacks except fig 1).

  fig1_examples.png     clean / FGSM / diffusion versions of the same dev images, with what the victim and the SVM see
  fig2_hypotheses.png   H1 to H3 effects with 95% intervals: MLP (dev or holdout) and CNN (dev)
  fig3_causal.png       H3: recovery when the top-k changed features are reset vs k random active ones, per attack
  fig4_h5.png           H5: superposition score and robustness, standard vs adversarially trained victims

`--split dev` (default) reads the dev results and labels every figure EXPLORATORY. `--split holdout` reads
results/confirmatory/ (written by `make confirmatory`) for figs 2 and 3; fig 1 always uses dev images.

    uv run python experiments/report_figures.py [--split holdout]
Writes results/figures/<split>/.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src import attacks  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import SERIES, TEXT_SECONDARY, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ATTACK_COLOURS = {"fgsm": SERIES[1], "diffusion": SERIES[0]}  # orange FGSM, blue diffusion, in every figure


def result_dir(split):
    """Where the MLP attack-feature results of this split live."""
    if split == "dev":
        return REPO_ROOT / "results" / "attack_features"
    return REPO_ROOT / "results" / "confirmatory" / "attack_features"


def fig_examples(path, n=6):
    """Fig 1: n dev images that both attacks fool while the SVM still sees the original digit."""
    config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    m = load_all()
    x, y, target = m.get_batch(m.dev_idx)
    edited = {"clean": x,
              "FGSM": attacks.targeted_fgsm(x, target, config["fgsm"]["eta"], m.victim),
              "diffusion": attacks.diffusion_attack(x, target, config["diffusion"]["start"],
                                                    config["diffusion"]["w"], m.victim, m.denoiser,
                                                    seed=config["diffusion"]["seed"])}
    both = np.ones(len(x), dtype=bool)
    for name in ["FGSM", "diffusion"]:
        ok = (m.predict_v(edited[name]) == target) & (m.predict_ref(edited[name]) == y)
        both &= ok.cpu().numpy()
    picks = np.flatnonzero(both)[:n]
    fig, axes = plt.subplots(3, n, figsize=(1.5 * n, 5.2))
    for row, name in enumerate(edited):
        for col, i in enumerate(picks):
            ax = axes[row, col]
            image = edited[name][i:i + 1]
            ax.imshow(image.reshape(8, 8).detach().numpy(), cmap="gray_r", vmin=-1, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"MLP {m.predict_v(image).item()} · SVM {m.predict_ref(image).item()}", fontsize=8)
            if col == 0:
                ax.set_ylabel(name, fontsize=10)
    fig.suptitle("Same dev images, same target: MLP is fooled, the SVM still sees the original digit", fontsize=10)
    save(fig, path)


def forest_rows(table, model):
    """The H1-H3 rows with an interval, as (label, mean, low, high, model)."""
    rows = []
    for _, row in table.iterrows():
        if pd.isna(row.get("ci_low")):
            continue
        rows.append((f"{row['hypothesis']}: {row['test']}", row["mean"], row["ci_low"], row["ci_high"], model))
    return rows


def fig_hypotheses(split, path):
    """Fig 2: every H1-H3 effect with its interval, MLP (this split) and CNN (dev)."""
    mlp = pd.read_csv(result_dir(split) / "hypotheses.csv")
    rows = forest_rows(mlp, f"MLP ({split})")
    cnn_path = REPO_ROOT / "results" / "cnn" / "attack_features" / "hypotheses.csv"
    if cnn_path.exists():
        rows += forest_rows(pd.read_csv(cnn_path), "CNN (dev)")
    # Each effect has its own scale (counts of features vs fractions), so one small panel per effect.
    fig, axes = plt.subplots(len(rows), 1, figsize=(7, 0.55 * len(rows) + 1), sharex=False)
    for ax, (label, mean, low, high, model) in zip(axes, rows):
        colour = SERIES[0] if model.startswith("MLP") else SERIES[2]
        ax.errorbar([mean], [0], xerr=[[mean - low], [high - mean]], fmt="o", color=colour, capsize=3)
        ax.axvline(0, color="grey", linewidth=0.8)
        ax.set_yticks([])
        ax.text(0.0, 1.05, f"{model} · {label}", transform=ax.transAxes, fontsize=8, color=TEXT_SECONDARY)
        span = max(abs(low), abs(high)) * 1.3 or 1
        ax.set_xlim(-span, span)
        ax.tick_params(axis="x", labelsize=7)
    title = "H1 to H3: mean effect and 95% interval"
    fig.suptitle(title + (" (EXPLORATORY, dev)" if split == "dev" else " (holdout)"), fontsize=10)
    fig.tight_layout()
    save(fig, path)


def fig_causal(split, path, layer="h2"):
    """Fig 3: recovery vs k for the top-k reset and the random-active reset, both attacks (hit images)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for attack in ["fgsm", "diffusion"]:
        table = pd.read_csv(result_dir(split) / attack / "causal.csv")
        table = table[(table["layer"] == layer) & (table["subset"] == "hit") & (table["control"] == "random_active")]
        colour = ATTACK_COLOURS[attack]
        ax.plot(table["k"], table["recovery_top"], "-o", color=colour, label=f"{attack}: top-k changed")
        ax.plot(table["k"], table["recovery_control"], "--o", color=colour, label=f"{attack}: k random active")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], labels=["1", "2", "4", "8"])
    ax.set_xlabel("features reset to their clean value (k)")
    ax.set_ylabel("fraction of attacks undone")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"H3 at {layer}" + (" (EXPLORATORY, dev)" if split == "dev" else " (holdout)"))
    ax.legend(fontsize=8)
    save(fig, path)


def fig_h5(split, path):
    """Fig 4: H5 per victim: superposition score and both robustness values, standard vs adversarial training.

    dev: the exploratory run (seeds 0-4, results/victims/h5/). holdout: the confirmatory run on fresh seeds 20-24
    (results/confirmatory/h5/, written by experiments/h5_fresh.py), which has no PGD group.
    """
    if split == "dev":
        table = pd.read_csv(REPO_ROOT / "results" / "victims" / "h5" / "per_victim.csv")
        tag = "EXPLORATORY (dev), seeds 0-4"
    else:
        table = pd.read_csv(REPO_ROOT / "results" / "confirmatory" / "h5" / "per_victim.csv")
        tag = "CONFIRMATORY, fresh seeds 20-24"
    groups = [g for g in ["standard", "fgsm", "pgd"] if g in set(table["group"])]
    names = {"standard": "standard", "fgsm": "FGSM-trained", "pgd": "PGD-trained"}
    panels = [("superposition_score", "superposition score"), ("robustness_fgsm", "robustness to FGSM"),
              ("robustness_diffusion", "robustness to diffusion")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    rng = np.random.default_rng(0)
    for ax, (column, title) in zip(axes, panels):
        for i, group in enumerate(groups):
            values = table.loc[table["group"] == group, column].to_numpy()
            jitter = rng.uniform(-0.12, 0.12, len(values))  # spread the 5 seeds so they do not overlap
            ax.scatter(np.full(len(values), i) + jitter, values, color=SERIES[i], s=22)
            ax.hlines(values.mean(), i - 0.25, i + 0.25, color=SERIES[i], linewidth=2)
        ax.set_xticks(range(len(groups)), labels=[names[g] for g in groups], fontsize=8)
        ax.set_title(title)
    # Both runs measure robustness on the dev images (a sanity check; H5 itself is about the superposition score).
    fig.suptitle(f"H5 ({tag}): width-64 victims (dots), mean (bar); robustness on dev images", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def main():
    """Draw the four figures for the chosen split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    args = parser.parse_args()
    setup_style()
    out = REPO_ROOT / "results" / "figures" / args.split
    out.mkdir(parents=True, exist_ok=True)
    fig_examples(out / "fig1_examples.png")
    fig_hypotheses(args.split, out / "fig2_hypotheses.png")
    fig_causal(args.split, out / "fig3_causal.png")
    fig_h5(args.split, out / "fig4_h5.png")
    print(f"Wrote 4 figures to {out}")


if __name__ == "__main__":
    main()

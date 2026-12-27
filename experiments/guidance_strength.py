"""Why does H1 reverse on MNIST? Is it the strength of the diffusion guidance? (dev images, exploratory)

On the 8 x 8 digits FGSM switches more features than the diffusion attack; on MNIST it switches fewer. The two setups
also differ in the guidance strength w (8 against 64). Here only w changes; the start step stays at each setup's own
value. For every w, FGSM's eta is matched again to the diffusion attack's RMSE.

How to read it, fixed on 27 Dec 2026 before the first run ("H1 difference" = features switched, FGSM - diffusion):
  - Guidance matters if the H1 difference falls from the lowest to the highest w in both setups (95% interval over
    victims below 0).
  - Guidance alone explains the reversal if, in addition, the sign follows w in both setups: above 0 at the lowest w
    on MNIST and below 0 at the highest w on the digits.
Main version: images both attacks hit, as in H1. These images change with w, so a second version uses all images.

    uv run python experiments/guidance_strength.py
Writes results/guidance_strength/{per_victim.csv, summary.csv, README.md, guidance_strength.png}. Needs data/mnist/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments import mnist_study  # noqa: E402
from experiments.generality import LAYER, VICTIM_SEEDS, load_or_train, pooled_rmse, top_wrong_class  # noqa: E402
from src import attacks, metrics  # noqa: E402
from src.activations import collect  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import SERIES, TEXT_SECONDARY, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "guidance_strength"
STRENGTHS = {"digits": [4, 8, 16, 32, 64], "mnist": [8, 16, 32, 64]}


def compare(victim, sae, x, target, x_diffusion, eta_step):
    """Match FGSM to one diffusion attack and compare how many features the two attacks switch.

    Args:
        victim: model on flat images. sae: its SAE. x, x_diffusion: clean and attacked images (B, D). target: (B,).
        eta_step: grid step for eta.

    Returns:
        dict of measures (floats).
    """
    eta = mnist_study.matched_eta(victim, x, target, pooled_rmse(x_diffusion, x), eta_step)
    images = {"fgsm": attacks.targeted_fgsm(x, target, eta, victim), "diffusion": x_diffusion}
    a_clean = collect(victim, x, LAYER)
    switched, push, hit = {}, {}, {}
    with torch.no_grad():
        was_active = sae.encode(a_clean) > 0
        for name, x_adv in images.items():
            a_adv = collect(victim, x_adv, LAYER)
            switched[name] = ((sae.encode(a_adv) > 0) != was_active).sum(dim=1).float()
            push[name] = (a_adv - a_clean).norm(dim=1)
            hit[name] = victim(x_adv).argmax(dim=1) == target
    both = hit["fgsm"] & hit["diffusion"]
    difference = switched["fgsm"] - switched["diffusion"]
    ratio = push["fgsm"] / push["diffusion"]
    return {"eta": eta, "rmse": pooled_rmse(x_diffusion, x), "fgsm success": hit["fgsm"].float().mean().item(),
            "diffusion success": hit["diffusion"].float().mean().item(), "both hit": int(both.sum()),
            "H1 difference, both hit": difference[both].mean().item(), "push ratio, both hit": ratio[both].mean().item(),
            "H1 difference, all images": difference.mean().item(), "push ratio, all images": ratio.mean().item()}


def run_digits():
    """The 10 extra 8 x 8 victims of generality.py (SAE seed 0) on the dev batch. Returns a list of row dicts."""
    config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    train_config = yaml.safe_load((REPO_ROOT / "configs" / "victims.yaml").read_text())
    m = load_all()
    x_dev, y_dev, _ = m.get_batch(m.dev_idx)
    rows = []
    for seed in VICTIM_SEEDS:
        victim, sae = load_or_train(m, "victims", seed, 0, train_config)
        with torch.no_grad():
            usable = (victim(x_dev).argmax(dim=1) == y_dev) & (m.predict_ref(x_dev) == y_dev)
        x, y = x_dev[usable], y_dev[usable]
        target = top_wrong_class(victim, x, y)
        for w in STRENGTHS["digits"]:
            x_diffusion = attacks.diffusion_attack(x, target, config["diffusion"]["start"], w, victim, m.denoiser,
                                                   seed=config["diffusion"]["seed"])
            rows.append({"setup": "digits", "victim": seed, "w": w,
                         **compare(victim, sae, x, target, x_diffusion, config["eta_grid_step"])})
    return rows


def run_mnist():
    """The 5 MNIST victims on the 500 dev images. Returns a list of row dicts."""
    config = yaml.safe_load((REPO_ROOT / "configs" / "mnist.yaml").read_text())
    victims, saes, unet, judge = mnist_study.load_models(config)
    x, y = mnist_study.choose_images("dev", config["images"]["dev"], victims, judge, config["images"]["seed"])
    rows = []
    for seed, victim, sae in zip(config["victim_seeds"], victims, saes):
        target = top_wrong_class(victim, x, y)
        for w in STRENGTHS["mnist"]:
            x_diffusion = mnist_study.diffusion_images(x, target, config["attack"]["start"], w, victim, unet,
                                                       config["noise_seed"])
            rows.append({"setup": "mnist", "victim": seed, "w": w,
                         **compare(victim, sae, x, target, x_diffusion, config["eta_grid_step"])})
            print(rows[-1], flush=True)
    return rows


def summarise(table):
    """Mean and 95% interval over victims of the H1 difference: at each w, and highest minus lowest w.

    Args:
        table: per-victim DataFrame.

    Returns:
        DataFrame with columns setup, version, w, mean, ci_low, ci_high, push ratio.
    """
    rows = []
    for setup, strengths in STRENGTHS.items():
        for version in ["both hit", "all images"]:
            part = table[table["setup"] == setup]
            wide = part.pivot(index="victim", columns="w", values=f"H1 difference, {version}")
            push = part.groupby("w")[f"push ratio, {version}"].mean()
            columns = [(w, wide[w], push[w]) for w in strengths]
            columns.append(("highest - lowest", wide[strengths[-1]] - wide[strengths[0]], np.nan))
            for label, values, ratio in columns:
                low, high = metrics.bootstrap_ci(values.to_numpy())
                rows.append({"setup": setup, "version": version, "w": label, "mean": values.mean(), "ci_low": low,
                             "ci_high": high, "push ratio": ratio})
    return pd.DataFrame(rows)


def conclusion(summary):
    """Apply the reading rule of the module docstring to the both-hit version. Returns one sentence."""
    part = summary[summary["version"] == "both hit"].set_index(["setup", "w"])
    falls = all(part.loc[(setup, "highest - lowest"), "ci_high"] < 0 for setup in STRENGTHS)
    follows = part.loc[("mnist", 8), "ci_low"] > 0 and part.loc[("digits", 64), "ci_high"] < 0
    if falls and follows:
        return "Guidance strength alone explains the reversal."
    if falls:
        return "Guidance strength matters in both setups, but does not explain the reversal alone."
    return "The difference does not fall with guidance in both setups, so guidance strength is not shown to be the reason."


def figure(table, path):
    """H1 difference (left) and push ratio (right) against w, one line per setup, with a dot per victim."""
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, column, level, label in [(axes[0], "H1 difference, both hit", 0, "extra features switched by FGSM"),
                                     (axes[1], "push ratio, both hit", 1, "hidden change: FGSM / diffusion")]:
        for (setup, name), colour in zip([("digits", "8×8 digits (10 victims)"), ("mnist", "MNIST (5 victims)")], SERIES):
            part = table[table["setup"] == setup]
            ax.scatter(part["w"], part[column], color=colour, s=14, alpha=0.35, linewidths=0)
            ax.plot(part.groupby("w")[column].mean(), color=colour, marker="o", label=name)
        ax.axhline(level, color=TEXT_SECONDARY, linewidth=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 32, 64], labels=["4", "8", "16", "32", "64"])
        ax.set_xlabel("guidance strength w")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=9)
    fig.suptitle("EXPLORATORY, dev images: the same pixel change for both attacks at every w", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def main():
    """Run both setups and write the tables, the figure and the README."""
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(run_digits() + run_mnist())
    table.to_csv(OUT / "per_victim.csv", index=False)
    summary = summarise(table)
    summary.to_csv(OUT / "summary.csv", index=False)
    figure(table, OUT / "guidance_strength.png")
    means = table.groupby(["setup", "w"]).mean().drop(columns="victim").reset_index()
    (OUT / "README.md").write_text(f"""# Does guidance strength explain why H1 reverses on MNIST?

_Generated by `experiments/guidance_strength.py`. EXPLORATORY: dev images only. The reading rule was fixed before the run (see the script)._

**{conclusion(summary)}**

H1 difference = features switched, FGSM − diffusion. Intervals: 95% bootstrap over victims.

{summary.round(3).to_markdown(index=False)}

## Means over victims

{means.round(3).to_markdown(index=False)}
""")
    print(conclusion(summary))
    print(summary.round(3).to_string(index=False))
    print(means.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

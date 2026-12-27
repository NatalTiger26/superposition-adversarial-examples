"""Figures for the MNIST study: the M1 to M5 measures per victim, and example attacks (dev images only).

    uv run python experiments/mnist_figure.py --split test
Reads results/mnist/<split>/measures.csv. Writes predictions.png next to it and, for dev, examples.png.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments import mnist_study  # noqa: E402
from experiments.generality import top_wrong_class  # noqa: E402
from experiments.generality_figure import DIFFUSION, FGSM, dot_row  # noqa: E402
from src import attacks  # noqa: E402
from src.plotting import SERIES, TEXT_SECONDARY, plt, save, setup_style  # noqa: E402


def predictions_figure(measures, split, path):
    """Three panels with one dot per victim: size of the push, concentration, shared features.

    Args:
        measures: table with columns victim, measure, mean. split: "dev" or "test". path: output file.
    """
    def values(name):
        """The 5 victims' means of one measure, float array (5,)."""
        return measures[measures["measure"] == name]["mean"].to_numpy()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax = axes[0]
    rows = [("equal pixel change", "H1 switched"), ("equal hidden change", "H1 switched, fgsm rescaled")]
    for y, (_, name) in enumerate(rows):
        dot_row(ax, y, values(name), SERIES[2], "{:+.2f}")
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_yticks(range(len(rows)), labels=[row[0] for row in rows], fontsize=8)
    ax.set_ylim(-0.6, 1.5)
    ax.set_xlabel("extra features switched by FGSM")
    ax.set_title("M1, M2: size of the push")

    panels = [(axes[1], "M3, M4: how concentrated the attack is",
               [("reset top 2 features", "{} top2"), ("reset 2 random\nactive features", "{} random_active"),
                ("straight back, same\nprogress to clean", "{} projection")]),
              (axes[2], "M5: whose top 2 features are reset",
               [("the attack's own", "{}: own"), ("the other attack's,\nsame image", "{}: cross"),
                ("the other attack's, other image,\nsame original and target", "{}: cross_same_pair"),
                ("the other attack's, other image,\nsame target", "{}: cross_other_image")])]
    for ax, title, edits in panels:
        for y, (_, name) in enumerate(edits):
            for offset, attack, colour in [(-0.32, "fgsm", FGSM), (0.32, "diffusion", DIFFUSION)]:
                dot_row(ax, y * 1.4 + offset, values(name.format(attack)), colour, "{:.0%}")
        ax.set_yticks([y * 1.4 for y in range(len(edits))], labels=[edit[0] for edit in edits], fontsize=8)
        ax.set_xlim(0, 1.03)
        ax.set_xlabel("share of attacks undone")
        ax.set_title(title)
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    for attack, colour in [("FGSM", FGSM), ("diffusion", DIFFUSION)]:
        axes[1].scatter([], [], color=colour, s=22, label=attack)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncols=2, fontsize=9, bbox_to_anchor=(0.5, -0.05))
    label = "final test, 1,000 unseen images" if split == "test" else "EXPLORATORY, dev images"
    fig.suptitle(f"MNIST ({label}). Dots: 5 victims; bars: means", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def examples_figure(path, n=8):
    """The first n dev images clean, after FGSM and after the diffusion attack on victim 0."""
    root = mnist_study.REPO_ROOT
    config = yaml.safe_load((root / "configs" / "mnist.yaml").read_text())
    victims, _, unet, judge = mnist_study.load_models(config)
    x, y = mnist_study.choose_images("dev", n, victims, judge, config["images"]["seed"])
    target = top_wrong_class(victims[0], x, y)
    attack = config["attack"]
    rows = [("clean", x), ("FGSM", attacks.targeted_fgsm(x, target, attack["eta"][0], victims[0])),
            ("diffusion", mnist_study.diffusion_images(x, target, attack["start"], attack["w"], victims[0], unet,
                                                       config["noise_seed"]))]
    fig, axes = plt.subplots(3, n, figsize=(1.35 * n, 4.8))
    for row, (name, images) in enumerate(rows):
        with torch.no_grad():
            predicted = victims[0](images).argmax(dim=1)
        for i in range(n):
            axes[row, i].imshow(images[i].reshape(28, 28).numpy(), cmap="gray", vmin=-1, vmax=1)
            axes[row, i].set_xticks([])
            axes[row, i].set_yticks([])
            axes[row, i].set_title(f"victim: {predicted[i]}", fontsize=8)
        axes[row, 0].set_ylabel(name)
    fig.suptitle("MNIST dev images, victim 0", fontsize=10)
    fig.tight_layout()
    save(fig, path)


def main():
    """Draw the figures of one split."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    split = parser.parse_args().split
    out = mnist_study.RESULTS / split
    setup_style()
    predictions_figure(pd.read_csv(out / "measures.csv"), split, out / "predictions.png")
    if split == "dev":
        examples_figure(out / "examples.png")


if __name__ == "__main__":
    main()

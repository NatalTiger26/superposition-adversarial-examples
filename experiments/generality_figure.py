"""One figure from results/generality/: what the two attacks share, and what the pre-registered effects mean.

  left:   H1 at equal pixel change, and again at equal change of the hidden activation
  middle: H3 against moves of the whole activation straight back towards its clean value
  right:  share of attacks undone with the attack's own features, the other attack's, and those of other images

Every dot is one SAE seed (top rows of the left panel) or one victim (3 SAE seeds averaged). Bars are means over dots.

    uv run python experiments/generality_figure.py
Writes results/figures/dev/fig5_generality.png.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.plotting import SERIES, TEXT, TEXT_SECONDARY, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
FGSM, DIFFUSION = SERIES[1], SERIES[0]  # the colours of every other figure


def units(cases, study, measure):
    """One value per SAE seed (sae_seeds study) or per victim (victims study). Returns a float array."""
    rows = cases[(cases["study"] == study) & (cases["measure"] == measure)]
    return rows.groupby("sae_seed" if study == "sae_seeds" else "victim_seed")["mean"].mean().to_numpy()


def dot_row(ax, y, values, colour, label_format):
    """One row of dots at height y with a bar at the mean and the mean written above it."""
    spread = np.linspace(-0.12, 0.12, len(values))  # so that equal values do not hide each other
    ax.scatter(values, y + spread, color=colour, s=16, alpha=0.75, linewidths=0, zorder=2)
    ax.vlines(values.mean(), y - 0.2, y + 0.2, color=TEXT, linewidth=2, zorder=3)
    ax.text(values.mean(), y - 0.24, label_format.format(values.mean()), ha="center", va="bottom", fontsize=8, color=TEXT)


def main():
    """Draw the three panels from cases.csv."""
    cases = pd.read_csv(REPO_ROOT / "results" / "generality" / "cases.csv")
    setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1, 1, 1]})

    ax = axes[0]
    rows = [("20 SAEs,\nequal pixel change", "sae_seeds", "H1 switched: fgsm - diffusion"),
            ("10 victims,\nequal pixel change", "victims", "H1 switched: fgsm - diffusion"),
            ("20 SAEs,\nequal hidden change", "sae_seeds", "H1 switched, fgsm rescaled: fgsm - diffusion"),
            ("10 victims,\nequal hidden change", "victims", "H1 switched, fgsm rescaled: fgsm - diffusion")]
    for y, (_, study, measure) in enumerate(rows):
        dot_row(ax, y, units(cases, study, measure), SERIES[2], "{:+.2f}")
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_yticks(range(len(rows)), labels=[row[0] for row in rows], fontsize=8)
    ax.set_xlabel("extra features switched by FGSM")
    ax.set_title("The extra features FGSM switches disappear\nonce the hidden change is equally large")

    ax = axes[1]
    edits = [("reset top 2 features", "top2"), ("straight back, same\nprogress to clean", "projection"),
             ("straight back, same\nedit length", "shrink"), ("random direction,\nsame edit length", "noise")]
    for y, (_, name) in enumerate(edits):
        for offset, attack, colour in [(-0.2, "fgsm", FGSM), (0.2, "diffusion", DIFFUSION)]:
            dot_row(ax, y * 1.4 + offset * 1.6, units(cases, "victims", f"{attack} {name}"), colour, "{:.0%}")
    ax.set_yticks([y * 1.4 for y in range(len(edits))], labels=[edit[0] for edit in edits], fontsize=8)
    ax.set_title("Two features undo about as many attacks as\nequal progress straight back to clean")

    ax = axes[2]
    sources = [("the attack's own", "own"), ("the other attack's,\nsame image", "cross"),
               ("the other attack's, other image,\nsame original and target", "cross_same_pair"),
               ("the other attack's, other image,\nsame target", "cross_other_image")]
    for y, (_, name) in enumerate(sources):
        for offset, attack, other, colour in [(-0.2, "fgsm", "diffusion", FGSM), (0.2, "diffusion", "fgsm", DIFFUSION)]:
            values = units(cases, "victims", f"{attack} edited with {other} features: {name}")
            dot_row(ax, y * 1.4 + offset * 1.6, values, colour, "{:.0%}")
    ax.set_yticks([y * 1.4 for y in range(len(sources))], labels=[source[0] for source in sources], fontsize=8)
    ax.set_title("Resetting the other attack's 2 features\nworks almost as well")

    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
    for ax in axes[1:]:
        ax.set_xlim(0, 1.03)
        ax.set_xlabel("share of attacks undone (10 victims)")
    for attack, colour in [("FGSM", FGSM), ("diffusion", DIFFUSION)]:
        axes[1].scatter([], [], color=colour, s=22, label=attack)
    axes[1].legend(title="attack", fontsize=8, loc="lower right")
    fig.suptitle("EXPLORATORY (dev). Dots: SAE seeds or newly trained victims; bars: means", fontsize=10)
    fig.tight_layout()
    save(fig, REPO_ROOT / "results" / "figures" / "dev" / "fig5_generality.png")


if __name__ == "__main__":
    main()

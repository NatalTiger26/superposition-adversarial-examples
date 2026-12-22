"""H4: retrain MLP victims with h2 width in {32, ..., 512} and an L1-penalty variant, 5 seeds each.

Writes checkpoints to checkpoints/victims/ (gitignored) and clean accuracies to
results/victims/accuracies.csv. Accuracy is reported on the training images and
on the dev batch only. The dev images were chosen as ones the notebook victim
gets right, so dev accuracy is an easy-image check, not a test accuracy.

Run: uv run python experiments/train_victims.py   (or: make victims)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src import victims  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def victim_settings(config):
    """List of (width, l1) pairs: every width without penalty, plus the L1 variant."""
    settings = [(width, 0.0) for width in config["widths"]]
    settings.append((config["l1"]["width"], config["l1"]["weight"]))
    return settings


def main():
    """Train every victim in the config, save checkpoints and write accuracies.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "victims.yaml"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "victims"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    m = load_all()
    x_train, y_train = m.X[m.train], m.Y[m.train]
    x_dev, y_dev, _ = m.get_batch(m.dev_idx)
    rows = []
    for width, l1 in victim_settings(config):
        for seed in config["seeds"]:
            start = time.time()
            model, history = victims.train_victim(x_train, y_train, width, seed, l1=l1, **config["train"])
            name = victims.victim_name(width, seed, l1)
            victims.save_victim(model, width, l1, victims.CHECKPOINT_DIR / f"{name}.pt")
            rows.append({"name": name, "width": width, "l1": l1, "seed": seed, "final_loss": history[-1],
                         "train_accuracy": victims.accuracy(model, x_train, y_train),
                         "dev_accuracy": victims.accuracy(model, x_dev, y_dev)})
            print(f"{name}: train {rows[-1]['train_accuracy']:.4f}, dev {rows[-1]['dev_accuracy']:.4f} "
                  f"({time.time() - start:.1f}s)")
    pd.DataFrame(rows).to_csv(out / "accuracies.csv", index=False)
    print(f"Wrote {out / 'accuracies.csv'}")


if __name__ == "__main__":
    main()

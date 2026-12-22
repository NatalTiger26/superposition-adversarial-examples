"""H5: adversarially train MLP victims with Ajay's targeted FGSM (or PGD), then measure their superposition.

The adversarial examples come ONLY from `targeted_fgsm` / `targeted_pgd` in
src/attacks.py, which Ajay writes himself (graded notebook code). Until they
are pasted in, this script stops with a clear message. It never uses a
self-written attack.

Each training batch uses half clean loss and half loss on adversarial
examples, targeted at the model's current highest-scoring wrong class (see
`src.victims.train_victim`). Checkpoints go to checkpoints/victims/adv_<method>_w<width>_seed<seed>.pt.
Results go to results/victims/adv_<method>.csv (accuracy and superposition per
victim), to compare with results/victims/superposition.csv for the standard victims.

Run: uv run python experiments/adv_train.py --method fgsm   (or --method pgd)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from experiments.victim_superposition import measure  # noqa: E402
from src import victims  # noqa: E402
from src.attacks import targeted_fgsm, targeted_pgd  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def make_adversarial_function(method, settings):
    """Wrap Ajay's attack as a function (images, targets, model) -> adversarial images, for train_victim."""
    if method == "fgsm":
        return lambda x, target, model: targeted_fgsm(x, target, settings["eta"], model)
    return lambda x, target, model: targeted_pgd(x, target, settings["eta"], settings["pgd_steps"],
                                                 settings["pgd_step_size"], model)


def main():
    """Adversarially train victims with the authors' graded attack, then measure their superposition."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--method", choices=["fgsm", "pgd"], default="fgsm")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "victims.yaml"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "victims"))
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    m = load_all()
    x_train, y_train = m.X[m.train], m.Y[m.train]
    x_dev, y_dev, target_dev = m.get_batch(m.dev_idx)
    make_adversarial = make_adversarial_function(args.method, config["adv"])

    # Stop early, with a clear message, if the graded attack is still a stub.
    function = "targeted_fgsm" if args.method == "fgsm" else "targeted_pgd"
    try:
        make_adversarial(x_dev[:2], target_dev[:2], victims.make_victim(64))
    except NotImplementedError:
        sys.exit(f"Adversarial training with --method {args.method} needs {function}, which is still a stub. "
                 f"Paste your own implementation into src/attacks.py ({function}) and rerun.")

    rows = []
    for width in config["adv"]["widths"]:
        for seed in config["seeds"]:
            start = time.time()
            model, history = victims.train_victim(x_train, y_train, width, seed, make_adversarial=make_adversarial,
                                                  **config["train"])
            name = victims.victim_name(width, seed, prefix=f"adv_{args.method}")
            victims.save_victim(model, width, 0.0, victims.CHECKPOINT_DIR / f"{name}.pt")
            rows.append({"name": name, "method": args.method, "eta": config["adv"]["eta"], "width": width,
                         "seed": seed, "final_loss": history[-1],
                         "train_accuracy": victims.accuracy(model, x_train, y_train),
                         "dev_accuracy": victims.accuracy(model, x_dev, y_dev),
                         **measure(model, width, m, x_dev, config, seed)})
            print(f"{name}: dev {rows[-1]['dev_accuracy']:.4f}, superposition score "
                  f"{rows[-1]['superposition_score']:.4f} ({time.time() - start:.1f}s)")
    pd.DataFrame(rows).to_csv(out / f"adv_{args.method}.csv", index=False)
    print(f"Wrote {out / f'adv_{args.method}.csv'}. Compare with {out / 'superposition.csv'} (width 64, l1 = 0).")


if __name__ == "__main__":
    main()

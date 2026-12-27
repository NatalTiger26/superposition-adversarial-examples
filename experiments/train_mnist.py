"""Train the MNIST denoiser, the 5 CNN victims, their SAEs and the SVM judge (uses the first 50,000 training images).

    uv run python experiments/train_mnist.py            (or: make mnist-train)
Writes checkpoints/mnist/ (gitignored) and results/mnist/training.csv. Existing checkpoints are kept, so a stopped run
can be continued. Uses the Mac's GPU ("mps") or CUDA for the networks if there is one.
"""

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from src import mnist, victims  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "mnist"


def pick_device():
    """The fastest device available: "mps" (Mac GPU), "cuda" or "cpu"."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def sae_path(seed, settings):
    """Checkpoint path of the SAE of victim `seed`, with its size in the name."""
    return mnist.CHECKPOINT_DIR / f"sae_victim{seed}_f{settings['n_features']}_k{settings['k']}.pt"


def main():
    """Train whatever is missing, then write a table with accuracies and losses."""
    config = yaml.safe_load((REPO_ROOT / "configs" / "mnist.yaml").read_text())
    device = pick_device()
    mnist.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    x, y = mnist.load_images("train")
    x_dev, y_dev = mnist.load_images("dev")
    rows = []

    for seed in config["victim_seeds"]:
        path = mnist.CHECKPOINT_DIR / f"victim_seed{seed}.pt"
        if not path.exists():
            torch.save(mnist.train_mnist_cnn(x, y, seed, device=device, **config["victim"]).state_dict(), path)
        victim = mnist.make_mnist_cnn()
        victim.load_state_dict(torch.load(path, weights_only=True))
        rows.append({"model": f"victim {seed}", "dev_accuracy": victims.accuracy(victim.eval(), x_dev, y_dev)})
        print(rows[-1], flush=True)
        if not sae_path(seed, config["sae"]).exists():
            sae, _ = sae_lib.train_sae(collect(victim, x, "h2"), config["sae"]["n_features"], config["sae"]["k"],
                                       seed=config["sae"]["seed"])
            sae_lib.save_sae(sae, sae_path(seed, config["sae"]))

    path = mnist.CHECKPOINT_DIR / "judge.pkl"
    if not path.exists():
        n = config["judge"]["n_train"]
        path.write_bytes(pickle.dumps(SVC(C=config["judge"]["C"]).fit(x[:n].numpy(), y[:n].numpy())))
    judge = pickle.loads(path.read_bytes())
    rows.append({"model": "SVM judge", "dev_accuracy": judge.score(x_dev.numpy(), y_dev.numpy())})
    print(rows[-1], flush=True)

    path = mnist.CHECKPOINT_DIR / "unet.pt"
    if not path.exists():
        start = time.time()
        unet, history = mnist.train_unet(x, device=device, **config["unet"])
        torch.save(unet.state_dict(), path)
        pd.DataFrame(history, columns=["step", "loss"]).to_csv(RESULTS / "unet_loss.csv", index=False)
        print(f"U-Net trained in {time.time() - start:.0f}s on {device}")
    pd.DataFrame(rows).to_csv(RESULTS / "training.csv", index=False)


if __name__ == "__main__":
    main()

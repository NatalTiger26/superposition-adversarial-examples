"""Which SAE size passes the quality gates on all 5 MNIST victims? Uses reconstruction quality only, no attack results.

The first try (512 features, k = 8) had too many dead features. The allowed alternatives are tried in a fixed order and
the first one that passes for every victim is used: at most 20% dead features on training images and at least 0.85
variance explained on dev images.

    uv run python experiments/mnist_sae_choice.py
Writes results/mnist/sae_choice.csv and the SAEs in checkpoints/mnist/. The choice goes into configs/mnist.yaml by hand.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from experiments.train_mnist import RESULTS, sae_path  # noqa: E402
from src import metrics, mnist  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect  # noqa: E402

ORDER = [(512, 8), (256, 8), (512, 16), (256, 16)]  # (features, k)


def run_job(job):
    """Train (or load) one SAE and measure its quality. job: (victim seed, features, k). Returns a dict."""
    seed, n_features, k = job
    torch.set_num_threads(1)  # the jobs run in parallel
    victim = mnist.make_mnist_cnn()
    victim.load_state_dict(torch.load(mnist.CHECKPOINT_DIR / f"victim_seed{seed}.pt", weights_only=True))
    a_train = collect(victim, mnist.load_images("train")[0], "h2")
    a_dev = collect(victim, mnist.load_images("dev")[0], "h2")
    path = sae_path(seed, {"n_features": n_features, "k": k})
    if not path.exists():
        sae_lib.save_sae(sae_lib.train_sae(a_train, n_features, k, seed=0)[0], path)
    sae = sae_lib.load_sae(path)
    with torch.no_grad():
        dead = sae_lib.dead_fraction(sae.encode(a_train))
        return {"n_features": n_features, "k": k, "victim": seed, "dead": dead,
                "variance_explained_dev": metrics.sae_fidelity(sae, a_dev)}


def main():
    """Measure every variant on every victim and print which one the rule picks."""
    jobs = [(seed, n_features, k) for n_features, k in ORDER for seed in range(5)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        table = pd.DataFrame(pool.map(run_job, jobs))
    table["passes"] = (table["dead"] <= 0.20) & (table["variance_explained_dev"] >= 0.85)
    table.to_csv(RESULTS / "sae_choice.csv", index=False)
    print(table.round(3).to_string(index=False))
    passing = [variant for variant in ORDER
               if table[(table["n_features"] == variant[0]) & (table["k"] == variant[1])]["passes"].all()]
    print("Chosen (features, k):", passing[0] if passing else "none")


if __name__ == "__main__":
    main()

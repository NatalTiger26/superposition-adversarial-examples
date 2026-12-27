"""Does an entropy-based feature count measure superposition better than our two H4 measures? (dev, exploratory)

`results/toy_measure_check/` showed that neither H4 measure tracks superposition in the toy model, where it is known.
Bereska et al. (2025, arXiv:2512.13568, Section 4) propose another one, computed from SAE codes z (N samples, F features):

    p_i = (sum of z_i over samples) / (sum of all z),   effective features = exp(-sum_i p_i log p_i)
    psi = effective features / number of neurons        (above 1 means superposition)

Step 1 (toy): compute psi on the 25 toy models with known superposition, with three kinds of SAE (dictionary 8x width):
    topk        our TopK SAE, k = 2 as in toy_measure_check.py
    l1_raw      their ReLU SAE with tied weights and an L1 penalty of 0.1
    l1_scaled   the same, after dividing the activations by their root-mean-square norm
Rule, fixed before any number was seen: a variant is used in step 2 only if its Spearman correlation with the known
features per dimension is at least 0.9. After a code review, every toy model gets 5 SAE seeds instead of 1, and the
median correlation over SAE seeds must pass. If several pass, the first in the order l1_scaled, l1_raw, topk is primary,
because victims' activations differ in scale and the L1 penalty depends on scale.

Step 2 (victims): psi for the 30 H4 victims and the 10 adversarially trained ones (dictionary 4x width as in their
Section 7; k = 8 for topk), then the H4 slope and the H5 difference with it, on the dev robustness numbers. The
robustness numbers were already known, so this cannot confirm anything. It does not replace a pre-registered measure.

    uv run python experiments/effective_features.py
Writes results/effective_features/{toy.csv, toy_correlations.csv, victims.csv, tests.csv}. The holdout is never used.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from experiments.h4_robustness import slope_with_interval  # noqa: E402
from experiments.toy_measure_check import SEEDS, hidden_activations  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src import toy, victims  # noqa: E402
from src.activations import collect  # noqa: E402
from src.metrics import bootstrap_diff_ci  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "effective_features"
VARIANTS = ["l1_scaled", "l1_raw", "topk"]  # in the order of preference for step 2
SAE_SEEDS = [0, 1, 2, 3, 4]  # for the toy models
L1_WEIGHT = 0.1
MIN_CORRELATION = 0.9


def effective_features(z):
    """exp(entropy) of the features' shares of total activation: the number of features in effective use.

    Args:
        z: non-negative SAE codes (N, F).

    Returns:
        float between 1 (one feature does everything) and F (all used equally).
    """
    share = z.sum(dim=0) / z.sum()
    share = share[share > 0]  # 0 log 0 counts as 0
    return torch.exp(-(share * share.log()).sum()).item()


def train_l1_sae_codes(a, n_features, steps=10000, batch=256, lr=1e-3, seed=0):
    """Train the paper's SAE and return its codes: z = ReLU(a W^T + b), a_hat = z W, loss = error + 0.1 * sum(z).

    Args:
        a: activations (N, d). n_features: dictionary size F. steps, batch, lr, seed: training settings.

    Returns:
        (codes z (N, F), variance explained as a float).
    """
    generator = torch.Generator().manual_seed(seed)
    W = torch.randn(n_features, a.shape[1], generator=generator)
    W = (W / W.norm(dim=1, keepdim=True)).requires_grad_(True)  # (F, d), used by both encoder and decoder
    b = torch.zeros(n_features, requires_grad=True)
    optimizer = torch.optim.Adam([W, b], lr=lr)
    for _ in range(steps):
        x = a[torch.randint(len(a), (batch,), generator=generator)]
        z = torch.relu(x @ W.T + b)
        loss = ((x - z @ W) ** 2).sum(dim=1).mean() + L1_WEIGHT * z.sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        z = torch.relu(a @ W.T + b)
        return z, sae_lib.variance_explained(a, z @ W)


def codes(a, variant, multiplier, k, seed=0):
    """SAE codes of activations a (N, d) for one variant, and the SAE's variance explained.

    Args:
        a: activations (N, d). variant: one of VARIANTS. multiplier: dictionary size / d. k: for topk only.
        seed: SAE seed.

    Returns:
        (codes (N, multiplier * d), float).
    """
    n_features = multiplier * a.shape[1]
    if variant == "topk":
        sae, _ = sae_lib.train_sae(a, n_features, k, seed=seed)
        with torch.no_grad():
            a_hat, z = sae(a)
        return z, sae_lib.variance_explained(a, a_hat)
    if variant == "l1_scaled":
        a = a / a.square().sum(dim=1).mean().sqrt()
    return train_l1_sae_codes(a, n_features, seed=seed)


def measure(job):
    """psi and SAE quality of every variant for one model.

    Args:
        job: (dict of identifying columns, activations (N, d), dictionary multiplier, k).

    Returns:
        dict: the identifying columns plus psi_<variant> and ve_<variant>.
    """
    info, a, multiplier, k = job
    torch.set_num_threads(1)
    row = dict(info)
    for variant in VARIANTS:
        z, explained = codes(a, variant, multiplier, k, info.get("sae_seed", 0))
        row[f"psi_{variant}"] = effective_features(z) / a.shape[1]
        row[f"ve_{variant}"] = explained
    return row


def toy_jobs():
    """The 25 toy models of `make toy` with their known features per dimension and hidden activations (10000, 5)."""
    jobs = []
    for sparsity in toy.SPARSITIES:
        for seed in SEEDS:
            model, _ = toy.train_toy(sparsity, seed)
            info = {"sparsity": sparsity, "seed": seed,
                    "features_per_dimension": toy.features_per_dimension(model.W.detach())}
            h = hidden_activations(model, sparsity, seed)
            jobs += [({**info, "sae_seed": sae_seed}, h, 8, 2) for sae_seed in SAE_SEEDS]
    return jobs


def victim_jobs():
    """h2 activations (1347, width) of the 30 H4 victims and the 10 adversarially trained ones."""
    m = load_all()
    h4 = pd.read_csv(REPO_ROOT / "results" / "h4" / "dev" / "per_victim.csv")
    h5 = pd.read_csv(REPO_ROOT / "results" / "victims" / "adv_fgsm.csv")["name"].tolist()
    h5 += pd.read_csv(REPO_ROOT / "results" / "victims" / "adv_pgd.csv")["name"].tolist()
    jobs = []
    for name in h4["name"].tolist() + h5:
        model, width, l1 = victims.load_victim(victims.CHECKPOINT_DIR / f"{name}.pt")
        jobs.append(({"name": name, "width": width, "l1": l1}, collect(model, m.X[m.train], "h2"), 4, 8))
    return jobs


def victim_tests(table, variant):
    """The H4 slope and the H5 differences with psi as the measure.

    Args:
        table: one row per victim (from `measure`), with D from the dev H4 run where it exists.
        variant: which psi to use.

    Returns:
        list of dicts with test, value, ci_low, ci_high.
    """
    column = f"psi_{variant}"
    h4 = table.dropna(subset=["D"])
    rows = []
    for test, part in [("H4 slope of D, all victims", h4), ("H4 slope of D, standard victims", h4[h4["l1"] == 0])]:
        slope, low, high = slope_with_interval(part[column].to_numpy(), part["D"].to_numpy())
        rows.append({"variant": variant, "test": test, "value": slope, "ci_low": low, "ci_high": high})
    standard = table[table["name"].str.startswith("victim_w64_")][column]
    for method in ["fgsm", "pgd"]:
        trained = table[table["name"].str.startswith(f"adv_{method}_")][column]
        low, high = bootstrap_diff_ci(trained, standard)
        rows.append({"variant": variant, "test": f"H5 {method}-trained - standard (width 64)",
                     "value": trained.mean() - standard.mean(), "ci_low": low, "ci_high": high})
    return rows


def main():
    """Validate psi in the toy model, then apply the variants that pass to the victims."""
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        toy_table = pd.DataFrame(pool.map(measure, toy_jobs()))
        toy_table.to_csv(OUT / "toy.csv", index=False)
        rows = []
        for v in VARIANTS:
            # One correlation over the 25 toy models per SAE seed.
            by_seed = [spearmanr(part["features_per_dimension"], part[f"psi_{v}"])[0]
                       for _, part in toy_table.groupby("sae_seed")]
            rows.append({"variant": v, "median": np.median(by_seed), "min": min(by_seed), "max": max(by_seed)})
        correlations = pd.DataFrame(rows)
        correlations["passes"] = correlations["median"] >= MIN_CORRELATION
        correlations.to_csv(OUT / "toy_correlations.csv", index=False)
        print(toy_table.groupby("sparsity").mean().round(3).to_string())
        print(correlations.to_string(index=False), flush=True)
        passed = correlations.loc[correlations["passes"], "variant"].tolist()
        if not passed:
            print("No variant passes the toy check, so the victims are not measured.")
            return
        victim_table = pd.DataFrame(pool.map(measure, victim_jobs()))
    dev = pd.read_csv(REPO_ROOT / "results" / "h4" / "dev" / "per_victim.csv")[["name", "D"]]
    victim_table = victim_table.merge(dev, on="name", how="left")
    victim_table.to_csv(OUT / "victims.csv", index=False)
    tests = pd.DataFrame([row for variant in passed for row in victim_tests(victim_table, variant)])
    tests.to_csv(OUT / "tests.csv", index=False)
    print(victim_table.assign(type=victim_table["name"].str.replace(r"_seed\d+", "", regex=True))
          .drop(columns="name").groupby("type").mean().round(3).to_string())
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

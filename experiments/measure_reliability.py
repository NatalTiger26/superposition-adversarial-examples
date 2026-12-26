"""Exploratory: which superposition measure is reliable enough to be H4's primary measure?

Input for prereg open choices 7 (the H4 measure) and 2 (SAE k). No attack is run
and no robustness number is computed, so the choice stays blind to the H4 result.
Training images and the dev batch only; the holdout is not used.

For many victim seeds (20 by default, against 5 in H4) of every H4 victim type,
train the victim, then measure superposition at h2 with SAEs of two sizes
(k = 8 and 16) and two SAE seeds. For each candidate measure this gives:
  - retest: Spearman correlation across all victims between SAE seed 0 and seed 1.
    Low retest means the score mostly reflects SAE training noise, which would
    blur the H4 regression slope.
  - retest_within: the same correlation within each victim type, averaged over types.
    Width alone makes the overall retest high, so this is the stricter test: can the
    measure tell apart two victims of the same type?
  - width_rho: Spearman correlation with width (standard victims): its direction and strength.
  - l1_minus_std: L1 victims minus standard width-64 victims, with a 95% bootstrap interval over seeds.
  - seed_cv: spread across victim seeds within a victim type (SD / |mean|, averaged over types).

The work is split into shards so it can run as a Slurm array (one shard per task):
  uv run python experiments/measure_reliability.py --shard 3 --n-shards 12
  uv run python experiments/measure_reliability.py --summarise
Writes results/measure_reliability/{shards/shard_*.csv, per_victim.csv, summary.csv, README.md}.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from experiments.train_victims import victim_settings  # noqa: E402
from src import metrics, victims  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "measure_reliability"


def victim_list(config):
    """Every (width, l1, seed) victim to train, in a fixed order."""
    return [(width, l1, seed) for width, l1 in victim_settings(config) for seed in config["seeds"]]


def sae_measures(acts_train, acts_dev, width, k, multiplier, sae_seed, min_freq):
    """Train one SAE on a victim's h2 and return its superposition measures and quality.

    Args:
        acts_train: h2 activations of the training images (N, width). acts_dev: dev batch (200, width).
        width: h2 width d. k, multiplier: TopK k and dictionary size / d. sae_seed: SAE seed.
        min_freq: features firing on at least this fraction of training images count as frequent.

    Returns:
        dict of floats: score, score_x_width, frequent_per_width, sae_ve_dev, sae_dead.
    """
    sae, _ = sae_lib.train_sae(acts_train, multiplier * width, k, seed=sae_seed)
    with torch.no_grad():
        _, z_train = sae(acts_train)
        a_hat_dev, _ = sae(acts_dev)
    freq = sae_lib.feature_frequency(z_train)
    score = metrics.superposition_score(sae.W_dec.detach(), freq, min_freq)
    return {
        "score": score,
        # Random directions in d dimensions have mean squared cosine 1/d, so score x d compares with chance.
        "score_x_width": score * width,
        "frequent_per_width": int((freq >= min_freq).sum()) / width,
        "sae_ve_dev": sae_lib.variance_explained(acts_dev, a_hat_dev),
        "sae_dead": sae_lib.dead_fraction(z_train),
    }


def run_shard(config, shard, n_shards, out):
    """Train this shard's victims, measure them, and write out/shards/shard_<shard>.csv.

    One row per (victim, k, SAE seed). The participation ratio does not depend on the SAE,
    so it is repeated on each of the victim's rows.
    """
    m = load_all()
    x_train, y_train = m.X[m.train], m.Y[m.train]
    x_dev, y_dev, _ = m.get_batch(m.dev_idx)
    rows = []
    for width, l1, seed in victim_list(config)[shard::n_shards]:
        start = time.time()
        model, _ = victims.train_victim(x_train, y_train, width, seed, l1=l1, **config["train"])
        acts_train, acts_dev = collect(model, x_train, "h2"), collect(model, x_dev, "h2")
        victim = {"width": width, "l1": l1, "seed": seed,
                  "dev_accuracy": victims.accuracy(model, x_dev, y_dev),
                  "participation_ratio": metrics.participation_ratio(acts_train)}
        victim["pr_per_width"] = victim["participation_ratio"] / width
        for k in config["sae_ks"]:
            for sae_seed in config["sae_seeds"]:
                measured = sae_measures(acts_train, acts_dev, width, k, config["multiplier"], sae_seed,
                                        config["min_freq"])
                rows.append({**victim, "k": k, "sae_seed": sae_seed, **measured})
        print(f"width {width} l1 {l1} seed {seed}: {time.time() - start:.0f}s", flush=True)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "shards" / f"shard_{shard}.csv", index=False)


def interval_of_difference(a, b):
    """Mean of a minus mean of b, with a 95% bootstrap interval (resampling seeds in each group)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    low, high = metrics.bootstrap_diff_ci(a, b)
    return float(np.nanmean(a) - np.nanmean(b)), low, high


def summarise(table):
    """One row per (measure, k): retest, width_rho, l1_minus_std (with interval), seed_cv.

    Args:
        table: all shard rows (one per victim, k, SAE seed).

    Returns:
        DataFrame.
    """
    rows = []
    sae_based = ["score", "score_x_width", "frequent_per_width"]
    for k in sorted(table["k"].unique()):
        at_k = table[table["k"] == k]
        # The two SAE seeds to compare (0 and 1 in the main run; a replication can use others).
        first, second = sorted(at_k["sae_seed"].unique())[:2]
        seed0 = at_k[at_k["sae_seed"] == first].set_index(["width", "l1", "seed"]).sort_index()
        seed1 = at_k[at_k["sae_seed"] == second].set_index(["width", "l1", "seed"]).sort_index()
        # Average the two SAE seeds per victim for the other statistics.
        per_victim = at_k.groupby(["width", "l1", "seed"], as_index=False).mean(numeric_only=True)
        standard = per_victim[per_victim["l1"] == 0]
        l1_rows = per_victim[per_victim["l1"] > 0]
        std64 = standard[standard["width"] == l1_rows["width"].iloc[0]]
        for measure in sae_based + ["participation_ratio", "pr_per_width"]:
            retest, retest_within = 1.0, 1.0  # the participation ratio has no SAE, so no SAE noise
            if measure in sae_based:
                retest = spearmanr(seed0[measure], seed1[measure])[0]
                within = [spearmanr(seed0.loc[(w, l1), measure], seed1.loc[(w, l1), measure])[0]
                          for w, l1 in seed0.index.droplevel("seed").unique()]
                retest_within = float(np.nanmean(within))
            diff, low, high = interval_of_difference(l1_rows[measure], std64[measure])
            spreads = per_victim.groupby(["width", "l1"])[measure].agg(["std", "mean"])
            rows.append({"k": k, "measure": measure, "sae_based": measure in sae_based,
                         "retest": retest, "retest_within": retest_within,
                         "width_rho": spearmanr(standard["width"], standard[measure])[0],
                         "l1_minus_std": diff, "l1_minus_std_low": low, "l1_minus_std_high": high,
                         "seed_cv": float((spreads["std"] / spreads["mean"].abs()).mean())})
    return pd.DataFrame(rows)


def quality(table):
    """SAE quality per k (mean over every victim and SAE seed): dev variance explained and dead fraction."""
    return table.groupby("k")[["sae_ve_dev", "sae_dead"]].agg(["mean", "min", "max"]).round(3)


def write_readme(summary, table, config, out):
    """README with how to read the summary. Exploratory: it informs a choice, it tests nothing."""
    n_victims = len(table.groupby(["width", "l1", "seed"]))
    text = f"""# Exploratory: reliability of the candidate H4 superposition measures

_Generated by `experiments/measure_reliability.py` (config `configs/measure_reliability.yaml`). Exploratory, not
confirmatory: it informs prereg open choices 7 and 2. No attacks were run and no robustness was computed, so the
choice of measure stays blind to the H4 result. Training images and dev batch only._

{n_victims} victims ({len(config['seeds'])} seeds of each H4 victim type, same recipe as `configs/victims.yaml`), each with
SAEs at k = {config['sae_ks']} and SAE seeds {config['sae_seeds']} (dictionary {config['multiplier']}x width).
Run on CPU, with the shards split across machines (the Plaksha HPC was unreachable, so the GPU laptop's CPU and
the Mac ran them). PyTorch builds differ between machines, so the numbers for seeds 0 to 4 are close to, not
identical with, `results/victims/`.

How to read `summary.csv`:
- `retest`: Spearman across victims between SAE seed 0 and seed 1 (1.0 for the SAE-free participation ratio).
  Low retest means the measure mostly reflects SAE training noise.
- `retest_within`: the same within each victim type, averaged. Width alone makes `retest` high, so this is
  the stricter check that the measure separates victims of the same type.
- `width_rho`: Spearman with width over the standard victims.
- `l1_minus_std`: L1 victims minus standard width-64 victims, 95% bootstrap interval over seeds.
- `seed_cv`: SD / |mean| across victim seeds within a victim type, averaged over types.

{summary.round(3).to_markdown(index=False)}

SAE quality per k (dev variance explained, dead fraction over training images):

{quality(table).to_markdown()}

Files: `per_victim.csv` (every victim, k and SAE seed), `summary.csv`, `shards/`.
"""
    (out / "README.md").write_text(text)


def main():
    """Run one shard, or (with --summarise) combine every shard and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "measure_reliability.yaml"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n-shards", type=int, default=1)
    parser.add_argument("--summarise", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out)
    if not args.summarise:
        run_shard(config, args.shard, args.n_shards, out)
        return
    table = pd.concat([pd.read_csv(path) for path in sorted((out / "shards").glob("shard_*.csv"))])
    expected = len(victim_list(config)) * len(config["sae_ks"]) * len(config["sae_seeds"])
    if len(table) != expected:
        sys.exit(f"Found {len(table)} rows, expected {expected}: some shards are missing.")
    table = table.sort_values(["k", "width", "l1", "seed", "sae_seed"])
    table.to_csv(out / "per_victim.csv", index=False)
    summary = summarise(table)
    summary.to_csv(out / "summary.csv", index=False)
    write_readme(summary, table, config, out)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

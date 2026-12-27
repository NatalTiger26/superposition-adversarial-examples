"""H5 check: does the superposition score still fall when both groups' SAEs are equally good? (exploratory, post hoc)

In H5 the standard victims' SAEs had about 38% dead features and the FGSM-trained victims' about 20%, which could
explain part of the difference in the score. Here the same 20 width-64 victims get SAEs with a dictionary of 1x, 2x and
4x the layer width (3 SAE seeds each), because smaller dictionaries have fewer dead features.

Rule fixed before running: the main comparison is the largest dictionary where BOTH groups average at most 20% dead
features and at least 0.85 variance explained. All sizes are reported. The H5 decision itself does not change.

    uv run python experiments/h5_sae_quality.py            (or: make h5-quality)
Needs the victims of `make adv-train` and `make confirmatory` in checkpoints/victims/. Uses training images for the SAEs
and the dev batch for variance explained; the holdout is never used. Writes results/h5_sae_quality/.
"""

import copy
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.victim_superposition import measure  # noqa: E402
from src import metrics, victims  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "results" / "h5_sae_quality"
VICTIM_SEEDS = {"first run": [0, 1, 2, 3, 4], "fresh seeds": [20, 21, 22, 23, 24]}
MULTIPLIERS = [1, 2, 4]
SAE_SEEDS = [0, 1, 2]
PREFIX = {"standard": "victim", "fgsm": "adv_fgsm"}


def run_job(job):
    """Train one SAE and measure it.

    Args:
        job: (run, group, victim_seed, multiplier, sae_seed).

    Returns:
        dict with the job, the superposition score, dead fraction and variance explained on dev.
    """
    run, group, victim_seed, multiplier, sae_seed = job
    torch.set_num_threads(1)  # the jobs run in parallel
    config = copy.deepcopy(yaml.safe_load((REPO_ROOT / "configs" / "victims.yaml").read_text()))
    config["sae"]["multiplier"] = multiplier
    m = load_all()
    model, width, _ = victims.load_victim(victims.CHECKPOINT_DIR / f"{PREFIX[group]}_w64_seed{victim_seed}.pt")
    x_dev, _, _ = m.get_batch(m.dev_idx)
    result = measure(model, width, m, x_dev, config, sae_seed)
    return {"run": run, "group": group, "victim_seed": victim_seed, "multiplier": multiplier, "sae_seed": sae_seed,
            "score": result["superposition_score"], "dead": result["sae_dead_fraction_train"],
            "variance_explained": result["sae_variance_explained_dev"], "n_frequent": result["n_frequent_features"]}


def summarise(table):
    """One row per run and dictionary size: group means, and the score difference with a 95% bootstrap interval.

    The SAE seeds are averaged first, so the interval is over victims.
    """
    rows = []
    runs = {**{name: table[table["run"] == name] for name in VICTIM_SEEDS}, "all 10 per group": table}
    for run, part in runs.items():
        for multiplier, cell in part.groupby("multiplier"):
            columns = ["score", "dead", "variance_explained", "n_frequent"]
            per_victim = cell.groupby(["group", "victim_seed"])[columns].mean()
            standard, fgsm = per_victim.loc["standard"], per_victim.loc["fgsm"]
            low, high = metrics.bootstrap_diff_ci(fgsm["score"], standard["score"])
            passes = (max(standard["dead"].mean(), fgsm["dead"].mean()) <= 0.20
                      and min(standard["variance_explained"].mean(), fgsm["variance_explained"].mean()) >= 0.85)
            rows.append({"run": run, "multiplier": multiplier, "dead_standard": standard["dead"].mean(),
                         "dead_fgsm": fgsm["dead"].mean(), "var_standard": standard["variance_explained"].mean(),
                         "var_fgsm": fgsm["variance_explained"].mean(), "passes_gates": passes,
                         "score_standard": standard["score"].mean(), "score_fgsm": fgsm["score"].mean(),
                         "diff": fgsm["score"].mean() - standard["score"].mean(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def main():
    """Train all SAEs in parallel and write the tables."""
    jobs = [(run, group, victim_seed, multiplier, sae_seed) for run, seeds in VICTIM_SEEDS.items()
            for group in PREFIX for victim_seed in seeds for multiplier in MULTIPLIERS for sae_seed in SAE_SEEDS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        table = pd.DataFrame(pool.map(run_job, jobs))
    summary = summarise(table)
    passing = summary[(summary["run"] == "all 10 per group") & summary["passes_gates"]]
    chosen = f"{passing['multiplier'].max()}x" if len(passing) else "none (no size passes the gates in both groups)"
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "per_sae.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "README.md").write_text(f"""# H5 with SAEs of equal quality

_Generated by `experiments/h5_sae_quality.py`. EXPLORATORY and post hoc: it does not change the H5 decision._

Width-64 victims, standard and FGSM-trained. `multiplier` is the dictionary size divided by 64. `diff` is
mean(FGSM-trained) - mean(standard) of the superposition score, with a 95% bootstrap interval over victims
({len(SAE_SEEDS)} SAE seeds averaged per victim). Gates: at most 20% dead features and at least 0.85 variance explained, for both groups.

**Main comparison: {chosen}.** Rule fixed in advance: the largest dictionary where both groups pass the gates, over all 10 victims per group.
The intervals treat the groups as independent, as in prereg.md. The victims are in fact paired by seed; pairing them hardly changes the intervals.

{summary.round(4).to_markdown(index=False)}
""")
    print(summary.round(4).to_string(index=False))
    print("Main comparison:", chosen)


if __name__ == "__main__":
    main()

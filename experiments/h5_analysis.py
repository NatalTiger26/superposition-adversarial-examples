"""H5: does adversarial training lower superposition? Compares adversarially trained and standard width-64 victims.

Reads the victims' superposition measures (already computed on training activations):
  results/victims/superposition.csv     standard victims (width 64, l1 = 0, 5 seeds)
  results/victims/adv_<method>.csv      adversarially trained victims (5 seeds), from experiments/adv_train.py

For each method (fgsm primary, pgd secondary) and each measure (superposition_score primary,
participation_ratio_per_width secondary): mean(adversarial) - mean(standard) with a 95% bootstrap
interval over seeds (prereg H5). Supported if the superposition-score interval lies below 0.

Sanity check (not a hypothesis test): adversarial training should make the victim harder to attack.
Each victim is attacked with the frozen FGSM and diffusion attacks on the DEV batch, and its
robustness (1 - targeted success) is reported. The holdout is never used here.

    uv run python experiments/h5_analysis.py
Writes results/victims/h5/{per_victim.csv, summary.csv, README.md}.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from experiments.h4_robustness import attack_victim, frozen_attack_settings, victim_batch  # noqa: E402
from src import metrics, victims  # noqa: E402
from src.models import load_all  # noqa: E402
from src.prereg import prereg_problems  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
MEASURES = ["superposition_score", "participation_ratio_per_width"]


def load_groups(victims_dir, methods):
    """One table of all width-64 victims: the 5 standard ones and the adversarially trained ones.

    Returns:
        DataFrame with name, group ("standard" or the method), seed and the two measures.
    """
    standard = pd.read_csv(victims_dir / "superposition.csv")
    standard = standard[(standard["width"] == 64) & (standard["l1"] == 0)].copy()
    standard["group"] = "standard"
    tables = [standard]
    for method in methods:
        path = victims_dir / f"adv_{method}.csv"
        if not path.exists():
            sys.exit(f"Missing {path}: run `uv run python experiments/adv_train.py --method {method}` first.")
        adversarial = pd.read_csv(path)
        adversarial["group"] = method
        tables.append(adversarial)
    columns = ["name", "group", "seed"] + MEASURES
    return pd.concat([table[columns] for table in tables], ignore_index=True)


def add_robustness(table, m, features_config):
    """Attack every victim on the dev batch and add robustness_fgsm and robustness_diffusion columns."""
    settings = frozen_attack_settings(features_config)
    rows = []
    for name in table["name"]:
        model, _, _ = victims.load_victim(victims.CHECKPOINT_DIR / f"{name}.pt")
        x, target = victim_batch(model, m, m.dev_idx)
        rows.append(attack_victim(model, m, x, target, settings, placeholder=False))
        print(f"{name}: {rows[-1]}")
    return pd.concat([table, pd.DataFrame(rows)], axis=1)


def compare(table, methods):
    """Adversarial minus standard, per method and measure, with a bootstrap interval over seeds.

    Returns:
        DataFrame with method, measure, mean_standard, mean_adversarial, diff, ci_low, ci_high, decision.
    """
    standard = table[table["group"] == "standard"]
    rows = []
    for method in methods:
        adversarial = table[table["group"] == method]
        for measure in MEASURES + ["robustness_fgsm", "robustness_diffusion"]:
            low, high = metrics.bootstrap_diff_ci(adversarial[measure], standard[measure])
            diff = adversarial[measure].mean() - standard[measure].mean()
            decision = ""
            if measure == "superposition_score":
                # The prereg's rule: supported only if the whole interval is below 0.
                decision = "supported" if high < 0 else ("contradicted" if low > 0 else "inconclusive")
            rows.append({"method": method, "measure": measure, "mean_standard": standard[measure].mean(),
                         "mean_adversarial": adversarial[measure].mean(), "diff": diff,
                         "ci_low": low, "ci_high": high, "decision": decision})
    return pd.DataFrame(rows)


def main():
    """Compare the groups, attack each victim on dev as a sanity check, and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=["fgsm", "pgd"])
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "victims" / "h5"))
    args = parser.parse_args()

    features_config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    table = load_groups(REPO_ROOT / "results" / "victims", args.methods)
    table = add_robustness(table, load_all(), features_config)
    summary = compare(table, args.methods)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "per_victim.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    # H5 never touches the holdout, but its result counts as confirmatory only once the prereg is final.
    status = "EXPLORATORY: prereg.md was not final when this ran." if prereg_problems() else "prereg.md final."
    (out / "README.md").write_text(f"""# H5: adversarial training and superposition

_Generated by `experiments/h5_analysis.py`. {status}_

Width-64 victims, 5 seeds per group. `diff` = mean(adversarial) - mean(standard), 95% bootstrap interval over
seeds (rough with 5 seeds). Robustness = 1 - targeted success of the frozen attacks on the dev batch (a sanity
check that adversarial training worked, not part of the H5 test).

{summary.round(4).to_markdown(index=False)}

## All victims

{table.round(4).to_markdown(index=False)}
""")
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

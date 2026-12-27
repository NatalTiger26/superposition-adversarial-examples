"""H1 to H3: compare FGSM with the diffusion attack, using the decision rules in prereg.md.

Reads the per-image results of the two attack-feature runs (experiments/attack_features.py)
and writes one row per test with its mean, 95% bootstrap interval and decision.

    uv run python experiments/hypotheses.py                    # dev batch: EXPLORATORY preview
    uv run python experiments/hypotheses.py --split holdout    # the confirmatory readout

Pairing (prereg.md "Pairing"): the primary analysis uses images that BOTH attacks hit,
with paired per-image differences (`bootstrap_ci`). If fewer than 30 images were hit by
both, each attack's own hit set is used instead (unpaired, `bootstrap_diff_ci`), and the
table says so.

Writes hypotheses.csv and hypotheses.md next to the two runs
(results/attack_features/ or results/confirmatory/attack_features/).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import metrics  # noqa: E402
from src.prereg import load_choices  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
MIN_BOTH_HIT = 30  # prereg.md "Pairing" (open choice 6)
# prereg.md H1: the primary breadth metric (open choice 1), from configs/prereg_choices.yaml, which the holdout
# guard checks against prereg.md. The other metric is reported as secondary.
H1_PRIMARY = load_choices()["h1_primary"]
H1_SECONDARY = "l0" if H1_PRIMARY == "switched" else "switched"


def decide(low, high, predicted):
    """Decision word for an interval and a predicted direction (prereg.md "Decision language").

    Args:
        low, high: interval ends (floats, may be NaN). predicted: "+" (above 0) or "-" (below 0).

    Returns:
        "supported", "contradicted", "inconclusive" or "no data".
    """
    if np.isnan(low) or np.isnan(high):
        return "no data"
    above, below = low > 0, high < 0
    if (predicted == "+" and above) or (predicted == "-" and below):
        return "supported"
    if (predicted == "+" and below) or (predicted == "-" and above):
        return "contradicted"
    return "inconclusive"


def load_runs(root):
    """Join the two runs' per-image tables on image index.

    Args:
        root: folder holding fgsm/ and diffusion/ from experiments/attack_features.py.

    Returns:
        (DataFrame with `_fgsm` and `_diffusion` column suffixes, dict of the two settings).
    """
    tables, settings = {}, {}
    for attack in ["fgsm", "diffusion"]:
        folder = Path(root) / attack
        if not (folder / "per_image.csv").exists():
            sys.exit(f"Missing {folder / 'per_image.csv'}. Run experiments/attack_features.py --attack {attack} first.")
        tables[attack] = pd.read_csv(folder / "per_image.csv").set_index("image_index")
        settings[attack] = json.loads((folder / "settings.json").read_text())
    joined = pd.merge(tables["fgsm"], tables["diffusion"], left_index=True, right_index=True,
                      suffixes=("_fgsm", "_diffusion"))
    return joined, settings


def compare(joined, column, predicted, both_hit):
    """FGSM minus diffusion for one per-image metric, paired on both-hit images or unpaired as a fallback.

    Args:
        joined: from `load_runs`. column: metric name such as "h2_l0". predicted: "+" or "-".
        both_hit: True to use the paired analysis, False for the unpaired fallback.

    Returns:
        dict with analysis, n, mean, ci_low, ci_high, decision.
    """
    fgsm, diffusion = joined[f"{column}_fgsm"], joined[f"{column}_diffusion"]
    if both_hit:
        mask = joined["hit_fgsm"] & joined["hit_diffusion"]
        differences = (fgsm[mask] - diffusion[mask]).dropna().to_numpy()
        low, high = metrics.bootstrap_ci(differences)
        mean, n, analysis = (differences.mean() if len(differences) else np.nan), len(differences), "paired, both hit"
    else:
        a = fgsm[joined["hit_fgsm"]].dropna().to_numpy()
        b = diffusion[joined["hit_diffusion"]].dropna().to_numpy()
        low, high = metrics.bootstrap_diff_ci(a, b)
        mean = (a.mean() - b.mean()) if len(a) and len(b) else np.nan
        n, analysis = f"{len(a)} vs {len(b)}", "unpaired, own hit sets"
    return {"analysis": analysis, "n": n, "mean": mean, "ci_low": low, "ci_high": high,
            "decision": decide(low, high, predicted)}


def own_hit_set(joined, column, attack):
    """One attack's per-image values on its own hit set, with the interval and decision (predicted above 0)."""
    values = joined.loc[joined[f"hit_{attack}"], f"{column}_{attack}"].dropna().to_numpy()
    low, high = metrics.bootstrap_ci(values)
    return {"analysis": f"{attack} hit set", "n": len(values), "mean": values.mean() if len(values) else np.nan,
            "ci_low": low, "ci_high": high, "decision": decide(low, high, "+")}


def h2_overall(selectivity, interference):
    """Combined H2 decision: both intervals in the predicted direction, one, or either reversed."""
    decisions = [selectivity["decision"], interference["decision"]]
    if "contradicted" in decisions:
        return "contradicted"
    if decisions.count("supported") == 2:
        return "supported"
    return "partly supported" if "supported" in decisions else "inconclusive"


def run(joined, layer="h2"):
    """Every H1 to H3 test for one layer.

    Returns:
        (DataFrame, one row per test; bool: whether the paired analysis was used; int: both-hit count)
    """
    n_both = int((joined["hit_fgsm"] & joined["hit_diffusion"]).sum())
    paired = n_both >= MIN_BOTH_HIT
    rows = []

    def add(hypothesis, test, predicted, result):
        """Append one test's row (result: dict from `compare` or `own_hit_set`)."""
        rows.append({"hypothesis": hypothesis, "test": test, "predicted": predicted, **result})

    for metric, role in [(H1_PRIMARY, "primary"), (H1_SECONDARY, "secondary")]:
        add("H1", f"{layer}_{metric} FGSM - diffusion ({role})", "+", compare(joined, f"{layer}_{metric}", "+", paired))
    selectivity = compare(joined, f"{layer}_selectivity_up", "-", paired)
    interference = compare(joined, f"{layer}_interference_up", "+", paired)
    add("H2", f"{layer}_selectivity_up FGSM - diffusion", "-", selectivity)
    add("H2", f"{layer}_interference_up FGSM - diffusion", "+", interference)
    add("H2", "overall", "", {"decision": h2_overall(selectivity, interference)})
    fgsm_h3, diffusion_h3 = own_hit_set(joined, f"{layer}_h3_diff", "fgsm"), own_hit_set(joined, f"{layer}_h3_diff",
                                                                                         "diffusion")
    add("H3", "top-2 minus random_active, FGSM", "+", fgsm_h3)
    add("H3", "top-2 minus random_active, diffusion", "+", diffusion_h3)
    both = "supported" if fgsm_h3["decision"] == diffusion_h3["decision"] == "supported" else "not supported"
    add("H3", "overall (both attacks above 0)", "", {"decision": both})
    between = compare(joined, f"{layer}_h3_diff", "+", True)
    between["decision"] = "reported (direction not predicted)"
    add("H3", "FGSM - diffusion, both hit", "", between)
    return pd.DataFrame(rows), paired, n_both


def write_markdown(table, settings, split, paired, n_both, path):
    """Markdown version of the table, with a banner saying what kind of run it is."""
    if any(s.get("placeholder_not_an_attack") for s in settings.values()):
        banner = "> **PLACEHOLDER INPUT, NOT FINDINGS.**\n\n"
    elif split == "dev":
        banner = "> **EXPLORATORY (dev batch).** The confirmatory readout is `--split holdout`.\n\n"
    else:
        banner = "> **CONFIRMATORY (holdout)**, settings frozen from the dev batch, rules from the committed prereg.md.\n\n"
    pairing = (f"Paired analysis on the {n_both} images both attacks hit." if paired else
               f"Only {n_both} images were hit by both attacks (fewer than {MIN_BOTH_HIT}), so each attack's own "
               "hit set is used (unpaired).")
    text = f"""# H1 to H3: FGSM vs diffusion

{banner}_Generated by `experiments/hypotheses.py`. RMSE: FGSM {settings['fgsm']['rmse']:.4f}, diffusion
{settings['diffusion']['rmse']:.4f}. {pairing} 95% percentile bootstrap intervals (1,000 resamples, seed 0)._

{table.round(4).to_markdown(index=False)}
"""
    path.write_text(text)


def main():
    """Read both runs for the chosen split, apply the decision rules, write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--root", help="folder with fgsm/ and diffusion/ (default: from --split)")
    parser.add_argument("--layer", default="h2", help="h2 is primary; h1 is exploratory")
    args = parser.parse_args()
    default = REPO_ROOT / "results" / ("confirmatory" if args.split == "holdout" else "") / "attack_features"
    root = Path(args.root) if args.root else default
    joined, settings = load_runs(root)
    if {s.get("split", "dev") for s in settings.values()} != {args.split}:
        sys.exit(f"The runs in {root} are not both {args.split} runs.")
    table, paired, n_both = run(joined, args.layer)
    suffix = "" if args.layer == "h2" else f"_{args.layer}"
    table.to_csv(root / f"hypotheses{suffix}.csv", index=False)
    write_markdown(table, settings, args.split, paired, n_both, root / f"hypotheses{suffix}.md")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

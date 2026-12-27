"""H4: do victims with less superposition resist FGSM better, but not the diffusion attack?

For each of the 30 H4 victims (experiments/train_victims.py) and both attacks, with the
frozen settings (prereg.md H4):
  - images: those in the split that this victim (and the SVM, true for every eligible image)
    classifies correctly, each with this victim's own top-wrong-class target;
  - robustness = 1 - targeted success.
Then D_v = robustness_FGSM - robustness_diffusion, and the OLS slope of D_v on the victim's
superposition measure, with a 95% bootstrap interval from resampling victims (1,000, seed 0).
Supported if the interval lies below 0. The slope of each attack's robustness on its own is
reported too.

    uv run python experiments/h4_robustness.py                       # dev batch: exploratory
    uv run python experiments/h4_robustness.py --split holdout       # holdout: also exploratory (prereg.md H4 status); needs final prereg.md
    uv run python experiments/h4_robustness.py --placeholder --limit 3   # pipeline test, NOT an attack

The superposition measure (prereg open choice 7) is --measure, default superposition_score;
it is read from results/victims/superposition.csv.

Writes results/h4/<dev|confirmatory|placeholder>/: per_victim.csv, regression.csv, README.md,
figures/d_vs_superposition.png.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.train_victims import victim_settings  # noqa: E402
from src import attacks, victims  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import SERIES, plt, save, setup_style  # noqa: E402
from src.prereg import load_choices, require_final_prereg  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
N_BOOT, BOOT_SEED = 1000, 0  # prereg.md H4


def frozen_attack_settings(features_config):
    """The frozen settings: FGSM's dev-matched eta, and the diffusion start, w and noise seed.

    Returns:
        dict with eta, start, w, seed.
    """
    saved_path = REPO_ROOT / "results" / "attack_features" / "fgsm" / "settings.json"
    if not saved_path.exists():
        sys.exit(f"Missing {saved_path}: run `make real-features` on the dev batch first (it freezes FGSM's eta).")
    saved = json.loads(saved_path.read_text())
    if saved.get("placeholder_not_an_attack") or saved.get("split", "dev") != "dev":
        sys.exit(f"{saved_path} is not a dev-batch FGSM run.")
    diffusion = features_config["diffusion"]
    return {"eta": saved["strength"], "start": diffusion["start"], "w": diffusion["w"], "seed": diffusion["seed"]}


def victim_batch(model, m, indices):
    """The images in `indices` this victim classifies correctly, with its own top-wrong-class targets.

    Args:
        model: victim nn.Sequential. m: NotebookSetup. indices: test-image indices (numpy array).

    Returns:
        x (B, 64), target (B,), both only for the images the victim gets right.
    """
    x, y = m.X[indices], m.Y[indices]
    with torch.no_grad():
        logits = model(x)
    correct = logits.argmax(dim=1) == y
    wrong_logits = logits.clone()
    wrong_logits[torch.arange(len(y)), y] = -float("inf")  # never target the true class
    return x[correct], wrong_logits.argmax(dim=1)[correct]


def targeted_success(model, x_adv, target):
    """Fraction of attacked images the victim classifies as the target (float)."""
    with torch.no_grad():
        return (model(x_adv).argmax(dim=1) == target).float().mean().item()


def attack_victim(model, m, x, target, settings, placeholder):
    """Robustness of one victim to both attacks.

    Args:
        model: victim. m: NotebookSetup. x, target: from `victim_batch`. settings: from `frozen_attack_settings`.
        placeholder: True to use random +/-eta noise for both (pipeline test only, NOT an attack).

    Returns:
        dict: robustness_fgsm, robustness_diffusion (floats in [0, 1]).
    """
    if placeholder:
        x_fgsm = attacks.random_sign_perturbation(x, 0.5, seed=0)
        x_diffusion = attacks.random_sign_perturbation(x, 0.2, seed=1)
    else:
        x_fgsm = attacks.targeted_fgsm(x, target, settings["eta"], model)
        x_diffusion = attacks.diffusion_attack(x, target, settings["start"], settings["w"], model, m.denoiser,
                                               seed=settings["seed"])
    return {"robustness_fgsm": 1 - targeted_success(model, x_fgsm, target),
            "robustness_diffusion": 1 - targeted_success(model, x_diffusion, target)}


def slope_with_interval(x, y):
    """OLS slope of y on x, with a 95% percentile bootstrap interval from resampling (x, y) pairs.

    Args:
        x, y: 1-D arrays, one value per victim.

    Returns:
        (slope, low, high) as floats. Resamples with no spread in x are skipped.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    slope = np.polyfit(x, y, 1)[0]
    rng = np.random.default_rng(BOOT_SEED)
    slopes = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(x), len(x))
        if np.ptp(x[pick]) > 0:
            slopes.append(np.polyfit(x[pick], y[pick], 1)[0])
    return float(slope), float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))


def regression(table, measure, secondary_measure=None):
    """The H4 test and the two per-attack slopes, plus the D slope on the secondary measure if one is given.

    Args:
        table: one row per victim with D, both robustness columns, l1 and the measure columns.
        measure: the primary superposition measure (column name).
        secondary_measure: the prereg's secondary measure (column name), or None.

    Returns:
        DataFrame with one row per outcome: slope, interval and (for D) the decision.
    """
    rows = []
    for outcome in ["D", "robustness_fgsm", "robustness_diffusion"]:
        slope, low, high = slope_with_interval(table[measure], table[outcome])
        row = {"outcome": outcome, "victims": "all", "measure": measure, "n_victims": len(table), "slope": slope,
               "ci_low": low, "ci_high": high}
        if outcome == "D":
            row["decision"] = "supported" if high < 0 else ("contradicted" if low > 0 else "inconclusive")
        rows.append(row)
    # prereg.md H4, secondary: the same slope over the standard victims only (suggested by the dev data,
    # so it is reported, never used as the H4 decision).
    standard = table[table["l1"] == 0]
    if load_choices()["h4_standard_only_secondary"] and 2 < len(standard) < len(table):
        slope, low, high = slope_with_interval(standard[measure], standard["D"])
        rows.append({"outcome": "D", "victims": "standard only (secondary)", "measure": measure,
                     "n_victims": len(standard), "slope": slope, "ci_low": low, "ci_high": high,
                     "decision": "reported (suggested by dev data)"})
    # prereg.md H4: the secondary superposition measure is reported alongside, never used as the decision.
    if secondary_measure and secondary_measure != measure:
        slope, low, high = slope_with_interval(table[secondary_measure], table["D"])
        rows.append({"outcome": "D", "victims": "all", "measure": f"{secondary_measure} (secondary)",
                     "n_victims": len(table), "slope": slope, "ci_low": low, "ci_high": high,
                     "decision": "reported (secondary measure)"})
    return pd.DataFrame(rows)


def plot(table, measure, fit, title, path):
    """D_v against the superposition measure, one colour per victim type, with the OLS lines (all; standard only)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, ((width, l1), group) in enumerate(table.groupby(["width", "l1"])):
        label = f"width {width}" + (f", L1 {l1}" if l1 > 0 else "")
        ax.scatter(group[measure], group["D"], color=SERIES[i % len(SERIES)], label=label, s=28)
    xs = np.linspace(table[measure].min(), table[measure].max(), 50)
    intercept = np.polyfit(table[measure], table["D"], 1)[1]
    ax.plot(xs, fit * xs + intercept, color="black", linewidth=1.5, label="fit, all victims (H4)")
    # The secondary fit over the standard victims only (prereg.md H4, secondary), dashed.
    standard = table[table["l1"] == 0]
    if load_choices()["h4_standard_only_secondary"] and 2 < len(standard) < len(table):
        slope, intercept = np.polyfit(standard[measure], standard["D"], 1)
        xs = np.linspace(standard[measure].min(), standard[measure].max(), 50)
        ax.plot(xs, slope * xs + intercept, color="black", linewidth=1.2, linestyle="--",
                label="fit, standard victims only")
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel(measure)
    ax.set_ylabel("D = robustness FGSM - robustness diffusion")
    ax.set_title(title)
    ax.legend(fontsize=8)
    save(fig, path)


def main():
    """Attack every victim, fit the H4 regression and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--measure", help="column of results/victims/superposition.csv (default: holdout - "
                        "configs/prereg_choices.yaml; dev - superposition_score, as in the committed dev results)")
    parser.add_argument("--placeholder", action="store_true", help="random noise instead of the attacks (NOT an attack)")
    parser.add_argument("--limit", type=int, help="only the first N victims (for testing)")
    parser.add_argument("--out", help="output folder")
    args = parser.parse_args()
    if args.split == "holdout":
        require_final_prereg()
        if args.placeholder or args.limit:
            sys.exit("A holdout run uses the real attacks on all victims: drop --placeholder and --limit.")

    config = yaml.safe_load((REPO_ROOT / "configs" / "victims.yaml").read_text())
    features_config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    settings = None if args.placeholder else frozen_attack_settings(features_config)
    kind = "placeholder" if args.placeholder else ("confirmatory" if args.split == "holdout" else "dev")
    out = Path(args.out) if args.out else REPO_ROOT / "results" / "h4" / kind
    (out / "figures").mkdir(parents=True, exist_ok=True)
    setup_style()

    # The dev run stays on the score and skips the secondary measure, so the dev slope on the prereg's (newer)
    # primary measure is not computed before the prereg is final. The holdout run uses the prereg's choices.
    if args.measure is None:
        args.measure = load_choices()["h4_measure"] if args.split == "holdout" else "superposition_score"
    secondary = load_choices()["h4_secondary_measure"] if args.split == "holdout" else None
    m = load_all()
    indices = m.holdout_idx if args.split == "holdout" else m.dev_idx
    measures = pd.read_csv(REPO_ROOT / "results" / "victims" / "superposition.csv").set_index("name")
    names = [victims.victim_name(width, seed, l1) for width, l1 in victim_settings(config) for seed in config["seeds"]]
    rows = []
    try:
        for name in names[:args.limit]:
            model, width, l1 = victims.load_victim(victims.CHECKPOINT_DIR / f"{name}.pt")
            x, target = victim_batch(model, m, indices)
            row = {"name": name, "width": width, "l1": l1, "n_images": len(x),
                   **attack_victim(model, m, x, target, settings, args.placeholder),
                   args.measure: measures.loc[name, args.measure]}
            if secondary in measures.columns and secondary != args.measure:
                row[secondary] = measures.loc[name, secondary]
            row["D"] = row["robustness_fgsm"] - row["robustness_diffusion"]
            rows.append(row)
            print(f"{name}: {len(x)} images, robustness FGSM {row['robustness_fgsm']:.3f}, "
                  f"diffusion {row['robustness_diffusion']:.3f}", flush=True)
    except NotImplementedError as error:
        sys.exit(f"{error}. H4 needs targeted_fgsm and attack_predictor in src/attacks.py "
                 f"(or --placeholder to test the pipeline).")

    table = pd.DataFrame(rows)
    result = regression(table, args.measure, secondary if secondary in table.columns else None)
    table.to_csv(out / "per_victim.csv", index=False)
    result.to_csv(out / "regression.csv", index=False)
    title = {"placeholder": "PLACEHOLDER (random noise, not an attack)", "dev": "H4 on the dev batch (exploratory)",
             "confirmatory": "H4 on the holdout (exploratory, see prereg.md H4)"}[kind]
    plot(table, args.measure, result.loc[0, "slope"], title, out / "figures" / "d_vs_superposition.png")
    banner = "> **PLACEHOLDER RESULTS, NOT FINDINGS.**\n\n" if args.placeholder else ""
    (out / "README.md").write_text(f"""# {title}

{banner}_Generated by `experiments/h4_robustness.py --split {args.split}`. Settings: {json.dumps(settings)}._

Per victim: images it classifies correctly in the {args.split} split, its own top-wrong-class targets.
D = robustness to FGSM minus robustness to diffusion. Slopes are OLS on `{args.measure}` with 95% bootstrap
intervals over victims ({N_BOOT} resamples, seed {BOOT_SEED}). H4 is supported if the D slope's interval lies below 0.

{result.round(4).to_markdown(index=False)}

Per-victim values: `per_victim.csv`.
""")
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

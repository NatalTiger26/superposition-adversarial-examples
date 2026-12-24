"""Layer 2: how does an attack change the victim's SAE features? (dev batch by default)

Pipeline: clean dev images -> attacked images -> victim activations -> SAE codes
-> breadth, selectivity, interference, causal recovery and SAE fidelity, with
bootstrap intervals.

The holdout is used only with --split holdout, for the confirmatory run. That mode
refuses to start unless prereg.md is final and committed (src/prereg.py), uses the
frozen settings (FGSM's dev-matched eta from results/attack_features/fgsm/settings.json,
diffusion start and w from the config), allows no overrides, skips the sweep, and
writes to results/confirmatory/attack_features/<attack>/.

    --attack placeholder   random +/-eta noise. NOT an attack: only tests the pipeline.
    --attack fgsm          needs Ajay's targeted_fgsm in src/attacks.py
    --attack diffusion     needs Ajay's attack_predictor in src/attacks.py

Comparing attacks at matched RMSE: run diffusion first, then
    uv run python experiments/attack_features.py --attack fgsm --match-diffusion
which picks FGSM's eta so its RMSE on the dev batch is closest to the diffusion attack's. RMSE here is
always the notebook's `attack_metrics` RMSE: pooled over all pixels of all images.

Writes to results/attack_features/<attack>/:
    settings.json   the attack settings and RMSE actually used
    per_image.csv   one row per dev image: success flags and every per-image metric, per layer
    summary.csv     mean and 95% bootstrap interval of every metric, per layer and subset
    causal.csv      causal recovery per layer, subset, k and control
    sweep.csv       success and feature metrics across attack strengths (metric vs RMSE)
    figures/        breadth histogram and metrics vs RMSE
    README.md       what was run and the headline numbers
    raw/images.npz  the attacked images (gitignored)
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
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src import attacks, metrics  # noqa: E402
from src.prereg import require_final_prereg  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect  # noqa: E402
from src.models import load_all  # noqa: E402
from src.plotting import SERIES, plt, save, setup_style  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
GRADED_FUNCTION = {"fgsm": "targeted_fgsm", "diffusion": "attack_predictor"}
H3_K, H3_CONTROL = 2, "random_active"  # the pre-registered primary causal test (prereg.md H3)


def attack_images(name, m, x, target, strength, config):
    """Attack a batch. `strength` is eta for placeholder and fgsm, and the guidance weight w for diffusion.

    Args:
        name: "placeholder", "fgsm" or "diffusion". m: NotebookSetup.
        x: clean images (B, 64). target: wrong targets (B,). strength: float.
        config: the parsed configs/features.yaml (with any command-line overrides applied).

    Returns:
        attacked images (B, 64).
    """
    if name == "placeholder":
        return attacks.random_sign_perturbation(x, strength, config["placeholder"]["seed"])
    if name == "fgsm":
        return attacks.targeted_fgsm(x, target, strength, m.victim)
    settings = config["diffusion"]
    return attacks.diffusion_attack(x, target, settings["start"], strength, m.victim, m.denoiser,
                                    seed=settings["seed"])


def match_eta(name, m, x, target, rmse_goal, config):
    """The eta on a fine grid whose RMSE on these images is closest to `rmse_goal`.

    RMSE is pooled over all pixels of all images, as in the notebook's `attack_metrics`.

    Args:
        name: "placeholder" or "fgsm". m: NotebookSetup. x: images (B, 64). target: (B,).
        rmse_goal: float. config: parsed config (uses `eta_grid_step`).

    Returns:
        eta (float).
    """
    step = config["eta_grid_step"]
    best_eta, best_gap = None, float("inf")
    for eta in np.arange(step, 1.0 + step / 2, step):
        x_adv = attack_images(name, m, x, target, float(eta), config)
        gap = abs((x_adv - x).square().mean().sqrt().item() - rmse_goal)
        if gap < best_gap:
            best_eta, best_gap = float(eta), gap
    return round(best_eta, 6)


def selectivity_table(z_train, labels):
    """Selectivity of every feature for every class: tensor (10, F). Row c is `metrics.selectivity(..., c)`."""
    return torch.stack([metrics.selectivity(z_train, labels, c) for c in range(10)])


def feature_metrics(sae, z_clean, z_adv, target, sel, config):
    """Per-image feature metrics for one layer.

    Args:
        sae: TopKSAE. z_clean, z_adv: SAE codes (B, F). target: wrong targets (B,).
        sel: selectivity table (10, F) from the training images.
        config: parsed config.

    Returns:
        dict of per-image arrays (B,): l0, gini, switched (features that turned on or off),
        selectivity_changed (mean target selectivity of the top-k changed features),
        interference_changed (mean interference of those features), and the same two
        means over only those top-k features that went UP (dz > 0), which are the
        features an attack pushes toward the target. Features among the top k with
        dz = 0 (possible when fewer than k changed) are left out. NaN if none remain.
    """
    dz = z_adv - z_clean
    result = metrics.breadth(dz, config["breadth_thresh"])
    # With TopK only the union of the two supports (at most 2k features) can change;
    # "switched" counts features that are active in exactly one of the two codes.
    switched = ((z_adv > 0) != (z_clean > 0)).sum(dim=1)
    changed = metrics.top_changed(dz, config["k_changed"])  # (B, k)
    sel_changed, interf_changed, sel_up, interf_up = [], [], [], []
    for b in range(len(dz)):
        target_sel = sel[target[b]]  # (F,)
        idx = changed[b][dz[b, changed[b]] != 0]  # top-k features that really changed
        if len(idx) == 0:
            sel_changed.append(np.nan)
            interf_changed.append(np.nan)
            sel_up.append(np.nan)
            interf_up.append(np.nan)
            continue
        interf = metrics.interference(sae.W_dec.detach(), idx, target_sel, top=config["interference_top"])
        sel_changed.append(target_sel[idx].mean().item())
        interf_changed.append(interf.mean().item())
        went_up = dz[b, idx] > 0  # bool, one per changed feature
        sel_up.append(target_sel[idx[went_up]].mean().item() if went_up.any() else np.nan)
        interf_up.append(interf[went_up].mean().item() if went_up.any() else np.nan)
    return {"l0": result["l0"].numpy(), "gini": result["gini"].numpy(), "switched": switched.numpy(),
            "selectivity_changed": np.array(sel_changed), "interference_changed": np.array(interf_changed),
            "selectivity_up": np.array(sel_up), "interference_up": np.array(interf_up)}


def summarise(per_image, layers, config):
    """Mean and bootstrap interval of every per-image metric, per layer and subset of images.

    Args:
        per_image: DataFrame with one row per dev image (success flags and `<layer>_<metric>` columns).
        layers: list such as ["h1", "h2"]. config: parsed config (uses `bootstrap`).

    Returns:
        DataFrame with columns layer, metric, subset, n, mean, ci_low, ci_high.
    """
    boot = config["bootstrap"]
    subsets = {"all": per_image.index == per_image.index, "hit": per_image["hit"],
               "joint": per_image["joint"], "flipped": per_image["flipped"]}
    rows = []
    for layer in layers:
        for metric in ["l0", "gini", "switched", "selectivity_changed", "interference_changed",
                       "selectivity_up", "interference_up"]:
            column = per_image[f"{layer}_{metric}"]
            for subset, mask in subsets.items():
                values = column[mask].dropna().to_numpy()  # the "_up" metrics are NaN when nothing went up
                low, high = metrics.bootstrap_ci(values, n=boot["n"], seed=boot["seed"])
                rows.append({"layer": layer, "metric": metric, "subset": subset, "n": len(values),
                             "mean": values.mean() if len(values) else np.nan, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def causal_table(m, sae, layer, x, x_adv, per_image, config):
    """Causal recovery for the 'hit' and 'flipped' subsets, every k and both controls.

    Args:
        m: NotebookSetup. sae: TopKSAE for `layer`. layer: "h1" or "h2".
        x: clean dev images (B, 64). x_adv: attacked images (B, 64).
        per_image: DataFrame with boolean `hit` and `flipped` columns (B rows).
        config: parsed config (uses `causal_ks`, `causal_seed`, `bootstrap`).

    Returns:
        DataFrame with one row per (subset, k, control): recovery with the top-k reset, with the
        random reset, their difference and a bootstrap interval for the per-image difference.
    """
    boot = config["bootstrap"]
    rows = []
    for subset in ["hit", "flipped"]:
        mask = torch.tensor(per_image[subset].to_numpy())
        if mask.sum() == 0:
            rows.append({"layer": layer, "subset": subset, "n": 0})
            continue
        for k in config["causal_ks"]:
            for control in ["random", "random_active"]:
                result = metrics.causal_recovery(m.V, sae, layer, x_adv[mask], x[mask], k, control=control,
                                                 seed=config["causal_seed"])
                top = result["top_per_image"].float().numpy()
                ctrl = result["control_per_image"].float().numpy()
                low, high = metrics.bootstrap_ci(top - ctrl, n=boot["n"], seed=boot["seed"])
                rows.append({"layer": layer, "subset": subset, "n": int(mask.sum()), "k": k, "control": control,
                             "recovery_top": result["top"], "recovery_control": result["control"],
                             "difference": result["top"] - result["control"],
                             "difference_ci_low": low, "difference_ci_high": high})
    return pd.DataFrame(rows)


def per_image_causal(m, sae, layer, x, x_adv, hit):
    """Per-image H3 value: recovery with the top-2 changed features reset minus with 2 random active ones.

    Saved per image so the two attacks can be compared on the images both hit (prereg.md H3).

    Args:
        m: NotebookSetup. sae: TopKSAE. layer: "h1" or "h2". x, x_adv: clean and attacked images (B, 64).
        hit: bool array (B,): the images the attack hit.

    Returns:
        float array (B,): 1, 0 or -1 on hit images, NaN elsewhere.
    """
    values = np.full(len(x), np.nan)
    mask = torch.tensor(hit)
    if mask.sum() > 0:
        result = metrics.causal_recovery(m.V, sae, layer, x_adv[mask], x[mask], H3_K, control=H3_CONTROL, seed=0)
        values[hit] = result["top_per_image"].float().numpy() - result["control_per_image"].float().numpy()
    return values


def frozen_settings(name, config):
    """The frozen attack strength for a holdout run (prereg.md, "Matched RMSE").

    FGSM: the eta saved by the dev-batch `--attack fgsm --match-diffusion` run. Diffusion: w from the config
    (its start is read from the config by `attack_images`).

    Returns:
        float: eta for fgsm, w for diffusion.
    """
    if name == "diffusion":
        return config["diffusion"]["w"]
    saved_path = REPO_ROOT / "results" / "attack_features" / "fgsm" / "settings.json"
    if not saved_path.exists():
        sys.exit(f"A holdout FGSM run needs the frozen dev eta in {saved_path}. Run the dev batch first.")
    saved = json.loads(saved_path.read_text())
    if saved.get("placeholder_not_an_attack") or saved.get("split", "dev") != "dev":
        sys.exit(f"{saved_path} is not a dev-batch FGSM run.")
    return saved["strength"]


def run_sweep(name, m, x, y, target, saes, config):
    """Attack success and mean feature metrics at each strength in the config's sweep list.

    Args:
        name: attack name. m: NotebookSetup. x, y, target: dev images (B, 64), labels and targets (B,).
        saes: dict layer -> (TopKSAE, selectivity table (10, F)). config: parsed config.

    Returns:
        DataFrame with one row per strength: attack_metrics plus, per layer, mean l0, mean
        features switched and SAE fidelity on the attacked activations.
    """
    rows = []
    for strength in config[name]["sweep"]:
        x_adv = attack_images(name, m, x, target, strength, config)
        row = {"strength": strength, **attacks.attack_metrics(x_adv, x, y, target, m.victim, m.ref)}
        for layer, (sae, sel) in saes.items():
            acts_clean, acts_adv = collect(m.V, x, layer), collect(m.V, x_adv, layer)
            with torch.no_grad():
                z_clean, z_adv = sae.encode(acts_clean), sae.encode(acts_adv)
            values = feature_metrics(sae, z_clean, z_adv, target, sel, config)
            row[f"{layer}_l0"] = values["l0"].mean()
            row[f"{layer}_switched"] = values["switched"].mean()
            row[f"{layer}_fidelity"] = metrics.sae_fidelity(sae, acts_adv)
        rows.append(row)
        print(f"  sweep strength {strength}: RMSE {row['RMSE']:.3f}, targeted success {row['targeted success']:.3f}")
    return pd.DataFrame(rows)


def figure_title(name):
    """Figure title naming the attack, with a warning for the placeholder."""
    return "PLACEHOLDER (random noise, not an attack)" if name == "placeholder" else f"attack: {name}"


def plot_breadth(name, per_image, layers, path):
    """Histogram of features switched on or off per image, per layer."""
    fig, axes = plt.subplots(1, len(layers), figsize=(4.5 * len(layers), 3.4), squeeze=False)
    for ax, layer in zip(axes[0], layers):
        values = per_image[f"{layer}_switched"]
        ax.hist(values, bins=np.arange(-0.5, values.max() + 1.5), color=SERIES[0], edgecolor="white")
        ax.set_title(f"layer {layer}")
        ax.set_xlabel("features switched on or off")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylabel("dev images")
    fig.suptitle(figure_title(name))
    save(fig, path)


def plot_sweep(name, sweep, layers, path):
    """Features switched and SAE fidelity against RMSE, one line per layer."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    fig.suptitle(figure_title(name))
    for color, layer in zip(SERIES, layers):
        axes[0].plot(sweep["RMSE"], sweep[f"{layer}_switched"], marker="o", color=color, label=layer)
        axes[1].plot(sweep["RMSE"], sweep[f"{layer}_fidelity"], marker="o", color=color, label=layer)
    axes[0].set_ylabel("mean features switched")
    axes[1].set_ylabel("SAE variance explained on attacked")
    for ax in axes:
        ax.set_xlabel("pixel RMSE")
    axes[0].legend(title="layer")
    save(fig, path)


def write_readme(name, settings, summary, causal, path):
    """What was run and the headline numbers, with a loud banner for the placeholder."""
    banner = ""
    split_text = "on the dev batch" if settings["split"] == "dev" else "on the HOLDOUT (confirmatory run)"
    holdout_text = "The holdout was not used." if settings["split"] == "dev" else "Settings frozen from the dev batch."
    if name == "placeholder":
        banner = ("> **PLACEHOLDER RESULTS, NOT FINDINGS.** These numbers come from `random_sign_perturbation`, "
                  "random +/-eta noise that uses no gradient and no model. They only show that the pipeline runs "
                  "end to end. Rerun with `--attack fgsm` and `--attack diffusion` once the graded functions are "
                  "in `src/attacks.py`.\n\n")
    headline = summary[summary["subset"].isin(["all", "hit"])].round(4)
    causal_text = causal.round(4).to_markdown(index=False) if len(causal) else "_no rows_"
    text = f"""# Attack features: {name}

{banner}_Generated by `experiments/attack_features.py` {split_text} ({settings['n_images']} images). {holdout_text}_

## Settings

```json
{json.dumps(settings, indent=2)}
```

## Per-image metrics (mean and 95% bootstrap interval)

Subsets: `all` = every dev image, `hit` = victim predicts the target, `joint` = hit and the SVM still sees the
original digit, `flipped` = victim no longer predicts the original label. `l0` = features with |dz| > threshold,
`switched` = features active in exactly one of the clean and attacked codes, `selectivity_changed` and
`interference_changed` = means over the top-{settings['k_changed']} changed features (by |dz|), `selectivity_up` and
`interference_up` = the same means over only those top features that went up (dz > 0). Note: with TopK at most
2k features can change, so `l0` is capped at 2k, and the Gini over the whole dictionary is close to 1 for every
image because most entries are zero.

{headline.to_markdown(index=False)}

Full table: `summary.csv`.

## Causal recovery

Fraction of attacked images whose original prediction comes back when the top-k changed features are reset to
their clean values (SAE error term kept), against k random features (`random`: from the whole dictionary;
`random_active`: from features active in either code). The interval is for the per-image difference.

{causal_text}
"""
    path.write_text(text)


def main():
    """Parse the arguments, attack the dev batch, compute every metric and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attack", required=True, choices=["placeholder", "fgsm", "diffusion"])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "features.yaml"))
    parser.add_argument("--eta", type=float, help="placeholder/fgsm: use this eta")
    parser.add_argument("--match-rmse", type=float, help="placeholder/fgsm: choose eta to match this (pooled) RMSE")
    parser.add_argument("--match-diffusion", action="store_true",
                        help="fgsm: match the RMSE saved by a previous --attack diffusion run")
    parser.add_argument("--start", type=int, help="diffusion: starting time (overrides the config)")
    parser.add_argument("--w", type=float, help="diffusion: guidance weight (overrides the config)")
    parser.add_argument("--no-sweep", action="store_true", help="skip the metric-vs-RMSE sweep")
    parser.add_argument("--out", default=None, help="output folder (default results/attack_features/<attack>)")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev",
                        help="holdout: the confirmatory run (needs the final, committed prereg.md)")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    name = args.attack
    holdout = args.split == "holdout"
    if holdout:
        require_final_prereg()
        if name == "placeholder":
            sys.exit("The placeholder is not an attack: it never runs on the holdout.")
        overrides = [args.eta, args.match_rmse, args.start, args.w]
        if any(value is not None for value in overrides) or args.match_diffusion:
            sys.exit("A holdout run uses the frozen settings only: drop --eta, --match-rmse, --match-diffusion, "
                     "--start and --w.")
        args.no_sweep = True  # the holdout is used once, for the pre-registered tests only
    default_root = REPO_ROOT / "results" / ("confirmatory" if holdout else "") / "attack_features"
    out = Path(args.out) if args.out else default_root / name
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    setup_style()

    m = load_all()
    indices = m.holdout_idx if holdout else m.dev_idx
    x, y, target = m.get_batch(indices)

    try:
        # Choose the attack strength.
        if holdout:
            strength = frozen_settings(name, config)
        elif name == "diffusion":
            if args.start is not None:
                config["diffusion"]["start"] = args.start
            strength = args.w if args.w is not None else config["diffusion"]["w"]
        elif args.eta is not None:
            strength = args.eta
        else:
            rmse_goal = args.match_rmse or config[name].get("match_rmse")
            if args.match_diffusion:
                saved_path = out.parent / "diffusion" / "settings.json"
                if not saved_path.exists():
                    sys.exit(f"--match-diffusion needs {saved_path}. Run --attack diffusion first.")
                saved = json.loads(saved_path.read_text())
                rmse_goal = saved["rmse"]
                print(f"Matching the diffusion attack's mean RMSE {rmse_goal:.4f}")
            strength = match_eta(name, m, x, target, rmse_goal, config) if rmse_goal else config[name]["eta"]
        x_adv = attack_images(name, m, x, target, strength, config)
    except NotImplementedError:
        sys.exit(f"The '{name}' attack needs {GRADED_FUNCTION[name]}, which is still a stub. Paste your notebook "
                 f"implementation into src/attacks.py ({GRADED_FUNCTION[name]}) and rerun. Until then only "
                 f"--attack placeholder runs.")

    success = attacks.attack_metrics(x_adv, x, y, target, m.victim, m.ref)
    pred_adv, ref_adv = m.predict_v(x_adv), m.predict_ref(x_adv)
    per_image = pd.DataFrame({
        "image_index": indices, "label": y.numpy(), "target": target.numpy(),
        "victim_pred": pred_adv.numpy(), "svm_pred": ref_adv.numpy(),
        "hit": (pred_adv == target).numpy(), "preserved": (ref_adv == y).numpy(),
        "flipped": (pred_adv != y).numpy(), "rmse": (x_adv - x).square().mean(dim=1).sqrt().numpy()})
    per_image["joint"] = per_image["hit"] & per_image["preserved"]

    saes, causal_rows, fidelity = {}, [], {}
    for layer in config["layers"]:
        path = sae_lib.checkpoint_path(layer, config["sae"]["k"], config["sae"]["multiplier"], config["sae"]["seed"])
        if not path.exists():
            sys.exit(f"Missing {path}. Run `make sae` first.")
        sae = sae_lib.load_sae(path)
        with torch.no_grad():
            z_train = sae.encode(collect(m.V, m.X[m.train], layer))
        sel = selectivity_table(z_train, m.Y[m.train])
        saes[layer] = (sae, sel)

        acts_clean, acts_adv = collect(m.V, x, layer), collect(m.V, x_adv, layer)
        with torch.no_grad():
            z_clean, z_adv = sae.encode(acts_clean), sae.encode(acts_adv)
        for metric, values in feature_metrics(sae, z_clean, z_adv, target, sel, config).items():
            per_image[f"{layer}_{metric}"] = values
        per_image[f"{layer}_h3_diff"] = per_image_causal(m, sae, layer, x, x_adv, per_image["hit"].to_numpy())
        fidelity[f"{layer}_fidelity_clean"] = metrics.sae_fidelity(sae, acts_clean)
        fidelity[f"{layer}_fidelity_attacked"] = metrics.sae_fidelity(sae, acts_adv)
        causal_rows.append(causal_table(m, sae, layer, x, x_adv, per_image, config))

    summary = summarise(per_image, config["layers"], config)
    causal = pd.concat(causal_rows, ignore_index=True)
    settings = {"attack": name, "split": args.split, "placeholder_not_an_attack": name == "placeholder",
                "strength": strength, "strength_meaning": "w" if name == "diffusion" else "eta",
                "start": config["diffusion"]["start"] if name == "diffusion" else None,
                "rmse": success["RMSE"], "n_images": len(x), "layers": config["layers"],
                "sae": config["sae"], "breadth_thresh": config["breadth_thresh"], "k_changed": config["k_changed"],
                **{key: round(value, 4) for key, value in success.items() if key != "RMSE"},
                **{key: round(value, 4) for key, value in fidelity.items()}}

    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    per_image.to_csv(out / "per_image.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    causal.to_csv(out / "causal.csv", index=False)
    np.savez(out / "raw" / "images.npz", x_adv=x_adv.numpy(), image_index=indices, target=target.numpy())
    plot_breadth(name, per_image, config["layers"], out / "figures" / "breadth_switched.png")
    if not args.no_sweep:
        sweep = run_sweep(name, m, x, y, target, saes, config)
        sweep.to_csv(out / "sweep.csv", index=False)
        plot_sweep(name, sweep, config["layers"], out / "figures" / "metrics_vs_rmse.png")
    write_readme(name, settings, summary, causal, out / "README.md")
    print(json.dumps(settings, indent=2))
    print(f"Wrote results to {out}")


if __name__ == "__main__":
    main()

"""Do H1 to H3 hold for other victims and other SAEs, and what exactly do the reset features do? (dev, exploratory)

The main analysis uses one victim (the notebook's) and one SAE. This script repeats it for
  - sae_seeds:  the notebook victim with 20 SAE seeds;
  - victims:    10 newly trained width-64 victims (seeds 40 to 49) with 3 SAE seeds each.
Seeds 20 to 24 are never used here, because prereg.md reserves them for H5.

Four questions, all at layer h2. The measures were fixed on 27 Dec 2026 before any of these numbers were seen:
  1. H1 to H3 as in experiments/hypotheses.py (same functions, same decision rule).
  2. Is it FGSM or gradient attacks in general? The same comparison with PGD in place of FGSM.
  3. Is H3 more than "a larger edit works better"? Resetting the top 2 features is compared with three edits:
       shrink:   move the activation straight back towards its clean value, by the same distance;
       noise:    move it in a random direction, by the same distance;
       neurons:  reset the 2 (or 4, 8) most-changed neurons instead of SAE features.
  4. Do both attacks use the same features? On images both attacks hit:
       shared:   how many of the top 2 changed features are the same, against another image with the same target;
       cross:    reset, in one attack's activation, the top 2 features of the OTHER attack.
Two stricter controls were added after seeing the numbers for the main victim and SAE only:
       shrink_same_share: move straight back until the remaining distance equals the one the top-2 reset leaves;
       same_pair:         the other image must share the original digit as well as the target.
Two more were added after the first full run, the first of them suggested by a code review:
       projection:        move straight back by only the part of the top-2 edit that points towards the clean value,
                          so that both edits make the same progress towards clean (the fairest control for H3);
       H1 at equal size:  does FGSM still switch more features where both attacks move the h2 activation equally far?
                          (a regression, and a direct version: FGSM's activation change rescaled to diffusion's length)

FGSM's and PGD's eta are matched to each victim's diffusion RMSE. The images are the dev images that this victim and
the SVM both classify correctly. The holdout is never used.

    uv run python experiments/generality.py --workers 4
Writes results/generality/{cases.csv, summary.csv} (README.md there is written by hand). Trained models go to checkpoints/generality/.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.attack_features import feature_metrics, selectivity_table  # noqa: E402
from experiments.hypotheses import decide  # noqa: E402
from src import attacks, metrics, victims  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect, run_from_layer  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS = REPO_ROOT / "checkpoints" / "generality"
LAYER, K = "h2", 2  # the pre-registered layer and number of features to reset (prereg.md H3)
SAE_SEEDS = list(range(20))
VICTIM_SEEDS = list(range(40, 50))
VICTIM_SAE_SEEDS = [0, 1, 2]


# --- The attacks -----------------------------------------------------------------------------------------------------

def top_wrong_class(model, x, y):
    """The highest-scoring wrong class per image, the notebook's target rule. x (B, 64), y (B,) -> (B,)."""
    with torch.no_grad():
        logits = model(x).clone()
    logits[torch.arange(len(y)), y] = -float("inf")
    return logits.argmax(dim=1)


def pooled_rmse(x_adv, x):
    """Root of the mean squared pixel change over all images, as in the notebook. x_adv, x: (B, 64) -> float."""
    return (x_adv - x).square().mean().sqrt().item()


def make_attacks(model, m, x, target, config):
    """The diffusion attack, and FGSM and PGD at the eta that best matches its RMSE.

    Args:
        model: victim nn.Sequential. m: NotebookSetup (for the denoiser). x: images (B, 64). target: (B,).
        config: parsed configs/features.yaml (frozen diffusion settings and the eta grid step).

    Returns:
        dict "fgsm" / "pgd" / "diffusion" -> attacked images (B, 64).
    """
    settings = config["diffusion"]
    diffusion = attacks.diffusion_attack(x, target, settings["start"], settings["w"], model, m.denoiser,
                                         seed=settings["seed"])
    goal = pooled_rmse(diffusion, x)
    etas = np.arange(0.05, 0.6, config["eta_grid_step"])
    result = {"diffusion": diffusion}
    # PGD uses 10 steps of eta / 4, as in configs/victims.yaml.
    for name, attack in [("fgsm", lambda eta: attacks.targeted_fgsm(x, target, eta, model)),
                         ("pgd", lambda eta: attacks.targeted_pgd(x, target, eta, 10, eta / 4, model))]:
        candidates = [attack(float(eta)) for eta in etas]
        gaps = [abs(pooled_rmse(images, x) - goal) for images in candidates]
        result[name] = candidates[int(np.argmin(gaps))]
    return result


# --- Edits of the attacked activation (question 3 and 4) -------------------------------------------------------------

def recovers(model, a_edited, original):
    """1.0 where the victim's prediction from the edited h2 activation (B, d) equals `original` (B,), else 0.0."""
    with torch.no_grad():
        return (run_from_layer(model, a_edited, LAYER).argmax(dim=1) == original).float().numpy()


def feature_edit(sae, z_adv, z_clean, indices):
    """Change of the activation when features `indices` go back to their clean values.

    The SAE error term cancels, so adding this to a_adv is the same edit as in `metrics.causal_recovery`.

    Args:
        sae: TopKSAE. z_adv, z_clean: codes (B, F). indices: features to reset, long (B, k).

    Returns:
        tensor (B, d).
    """
    dz = torch.zeros_like(z_adv)
    dz.scatter_(1, indices, (z_clean - z_adv).gather(1, indices))
    return dz @ sae.W_dec.detach().T


def shrink_edit(a_adv, a_clean, size):
    """A move of length `size` (B, 1) from a_adv straight towards a_clean (B, d), never past it. Returns (B, d)."""
    back = a_clean - a_adv
    distance = back.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return back * (size / distance).clamp(max=1.0)


def neuron_edit(a_adv, a_clean, k):
    """The change that resets the k most-changed neurons to their clean values. a_adv, a_clean: (B, d) -> (B, d)."""
    back = a_clean - a_adv
    indices = back.abs().topk(k, dim=1).indices
    edit = torch.zeros_like(back)
    return edit.scatter_(1, indices, back.gather(1, indices))


def share_removed(a_adv, a_clean, edit):
    """Fraction of the attack's squared activation change that the edit undoes, per image (B,)."""
    before = (a_adv - a_clean).square().sum(dim=1).clamp_min(1e-12)
    after = (a_adv + edit - a_clean).square().sum(dim=1)
    return (1 - after / before).numpy()


def edit_results(model, sae, a_adv, a_clean, original):
    """Recovery (0 or 1 per image) for the top-2 reset and every control, on one attack's hit images.

    Args:
        model: victim. sae: TopKSAE. a_adv, a_clean: h2 activations (B, d). original: clean predictions (B,).

    Returns:
        dict name -> float array (B,).
    """
    with torch.no_grad():
        z_adv, z_clean = sae.encode(a_adv), sae.encode(a_clean)
    top = feature_edit(sae, z_adv, z_clean, metrics.top_changed(z_adv - z_clean, K))
    size = top.norm(dim=1, keepdim=True)
    direction = torch.randn(a_adv.shape, generator=torch.Generator().manual_seed(0))
    noise = direction / direction.norm(dim=1, keepdim=True) * size
    shrink = shrink_edit(a_adv, a_clean, size)
    # Leave the same distance to a_clean as the top-2 reset does (never moving away from a_clean).
    change = a_adv - a_clean
    left = (change + top).norm(dim=1, keepdim=True) / change.norm(dim=1, keepdim=True).clamp_min(1e-12)
    same_share = change * (left.clamp(max=1.0) - 1)
    # The top-2 edit is a move straight back plus a sideways part. Keep only the move straight back.
    back = -change / change.norm(dim=1, keepdim=True).clamp_min(1e-12)
    projection = (top * back).sum(dim=1, keepdim=True) * back
    result = {"projection": recovers(model, a_adv + projection, original),
              "shrink_same_share": recovers(model, a_adv + same_share, original),
              "top2": recovers(model, a_adv + top, original), "shrink": recovers(model, a_adv + shrink, original),
              "noise": recovers(model, a_adv + noise, original), "removed_top2": share_removed(a_adv, a_clean, top),
              "removed_shrink": share_removed(a_adv, a_clean, shrink)}
    for k in [2, 4, 8]:
        edit = neuron_edit(a_adv, a_clean, k)
        result[f"neurons{k}"] = recovers(model, a_adv + edit, original)
        result[f"removed_neurons{k}"] = share_removed(a_adv, a_clean, edit)
    return result


def pick_partner(group, seed=0):
    """For every image, a random other image of the same group (-1 if there is none). group (B,) -> long (B,)."""
    rng = np.random.default_rng(seed)
    group = np.asarray(group)
    partner = np.full(len(group), -1)
    for i in range(len(group)):
        others = np.flatnonzero((group == group[i]) & (np.arange(len(group)) != i))
        if len(others):
            partner[i] = rng.choice(others)
    return torch.tensor(partner)


def shared_count(first, second):
    """How many features two sets have in common, per image. first, second: long (B, k) -> float array (B,)."""
    return (first[:, :, None] == second[:, None, :]).any(dim=2).sum(dim=1).float().numpy()


def cross_results(model, sae, a_first, a_second, a_clean, original, target):
    """Question 4 for one ordered pair of attacks, on images both hit.

    The FIRST attack's activation is edited, with features chosen from the SECOND attack.

    Args:
        model: victim. sae: TopKSAE. a_first, a_second, a_clean: h2 activations (B, d). original: clean
        predictions (B,). target: target classes (B,).

    Returns:
        dict name -> float array (B,): NaN where no other image has the same target.
    """
    with torch.no_grad():
        z_first, z_second, z_clean = sae.encode(a_first), sae.encode(a_second), sae.encode(a_clean)
    top_first = metrics.top_changed(z_first - z_clean, K)
    top_second = metrics.top_changed(z_second - z_clean, K)
    result = {"own": recovers(model, a_first + feature_edit(sae, z_first, z_clean, top_first), original),
              "cross": recovers(model, a_first + feature_edit(sae, z_first, z_clean, top_second), original),
              "shared": shared_count(top_first, top_second)}
    # Controls: the second attack's features on ANOTHER image with the same target, or the same original and target.
    for control, group in [("other_image", target), ("same_pair", 10 * original + target)]:
        partner = pick_partner(group)
        has_partner = (partner >= 0).numpy()
        top_other = top_second[partner.clamp_min(0)]
        recovered = recovers(model, a_first + feature_edit(sae, z_first, z_clean, top_other), original)
        result[f"cross_{control}"] = np.where(has_partner, recovered, np.nan)
        result[f"shared_{control}"] = np.where(has_partner, shared_count(top_first, top_other), np.nan)
    return result


# --- One case: a victim with an SAE ----------------------------------------------------------------------------------

def load_or_train(m, study, victim_seed, sae_seed, train_config):
    """The victim and its h2 SAE for one case, from disk if they exist.

    Args:
        m: NotebookSetup. study: "sae_seeds" (notebook victim) or "victims". victim_seed, sae_seed: ints.
        train_config: configs/victims.yaml.

    Returns:
        (victim nn.Sequential, TopKSAE).
    """
    x_train, y_train = m.X[m.train], m.Y[m.train]
    if study == "sae_seeds":
        model = m.V
        path = sae_lib.checkpoint_path(LAYER, 8, 4, sae_seed)  # seeds 0 to 2 exist: the main SAEs
    else:
        victim_path = CHECKPOINTS / f"victim_w64_seed{victim_seed}.pt"
        if victim_path.exists():
            model = victims.load_victim(victim_path)[0]
        else:
            model, _ = victims.train_victim(x_train, y_train, 64, victim_seed, **train_config["train"])
            victims.save_victim(model, 64, 0.0, victim_path)
        path = None
    if path is None or not path.exists():
        path = CHECKPOINTS / f"sae_{study}_victim{victim_seed}_seed{sae_seed}.pt"
    if path.exists():
        return model, sae_lib.load_sae(path)
    sae, _ = sae_lib.train_sae(collect(model, x_train, LAYER), 256, 8, seed=sae_seed)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    sae_lib.save_sae(sae, path)
    return model, sae


def difference_at_equal_size(difference, size_difference, n=1000, seed=0):
    """Mean difference between two attacks after removing what a larger activation change explains.

    Fits difference = intercept + slope * size_difference over images. The intercept is the expected difference for
    an image that both attacks move equally far. The interval comes from resampling images.

    Args:
        difference: paired per-image differences of a metric (n_images,).
        size_difference: paired per-image differences in ||a_adv - a_clean|| (n_images,).

    Returns:
        (intercept, low, high) as floats.
    """
    rng = np.random.default_rng(seed)
    intercepts = []
    for _ in range(n):
        pick = rng.integers(0, len(difference), len(difference))
        intercepts.append(np.polyfit(size_difference[pick], difference[pick], 1)[1])
    low, high = np.percentile(intercepts, [2.5, 97.5])
    return float(np.polyfit(size_difference, difference, 1)[1]), float(low), float(high)


def add_test(rows, name, values, predicted=""):
    """Append mean, 95% bootstrap interval over images and decision for one list of per-image values (n,)."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    low, high = metrics.bootstrap_ci(values)
    rows.append({"measure": name, "n": len(values), "mean": values.mean() if len(values) else np.nan, "ci_low": low,
                 "ci_high": high, "decision": decide(low, high, predicted) if predicted else ""})


def run_case(case):
    """Every measure for one victim and SAE.

    Args:
        case: (study, victim_seed, sae_seed).

    Returns:
        DataFrame, one row per measure, with the case's columns in front.
    """
    study, victim_seed, sae_seed = case
    torch.set_num_threads(1)  # the cases run in parallel
    config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    train_config = yaml.safe_load((REPO_ROOT / "configs" / "victims.yaml").read_text())
    m = load_all()
    model, sae = load_or_train(m, study, victim_seed, sae_seed, train_config)

    x, y, _ = m.get_batch(m.dev_idx)
    with torch.no_grad():
        usable = (model(x).argmax(dim=1) == y) & (m.predict_ref(x) == y)
    x, y = x[usable], y[usable]
    target = top_wrong_class(model, x, y)
    images = make_attacks(model, m, x, target, config)

    a_train = collect(model, m.X[m.train], LAYER)
    a_clean = collect(model, x, LAYER)
    with torch.no_grad():
        sel = selectivity_table(sae.encode(a_train), m.Y[m.train])
        z_clean = sae.encode(a_clean)
        a_hat_train, z_train = sae(a_train)
    acts, hit, features, h3 = {}, {}, {}, {}
    rows = [{"measure": "sae_variance_explained_train", "mean": sae_lib.variance_explained(a_train, a_hat_train)},
            {"measure": "sae_dead_fraction_train", "mean": sae_lib.dead_fraction(z_train)},
            {"measure": "n_images", "mean": len(x)}]
    for name, x_adv in images.items():
        acts[name] = collect(model, x_adv, LAYER)
        with torch.no_grad():
            hit[name] = model(x_adv).argmax(dim=1) == target
            features[name] = feature_metrics(sae, z_clean, sae.encode(acts[name]), target, sel, config)
        rows.append({"measure": f"{name}_rmse", "mean": pooled_rmse(x_adv, x)})
        rows.append({"measure": f"{name}_hit_rate", "mean": hit[name].float().mean().item()})

        # H3 with the pre-registered control, then the new controls, on this attack's hit images.
        mask = hit[name]
        with torch.no_grad():
            recovery = metrics.causal_recovery(model, sae, LAYER, x_adv[mask], x[mask], K, control="random_active", seed=0)
        top, control = recovery["top_per_image"].float().numpy(), recovery["control_per_image"].float().numpy()
        h3[name] = top - control
        add_test(rows, f"H3 {name}: top2 - random_active", h3[name], "+")
        edits = edit_results(model, sae, acts[name][mask], a_clean[mask], y[mask])
        assert np.array_equal(edits["top2"], top)  # the edit written here is the one in metrics.causal_recovery
        for edit, values in edits.items():
            add_test(rows, f"{name} {edit}", values)
        for edit in ["projection", "shrink", "shrink_same_share", "noise", "neurons2", "neurons4", "neurons8"]:
            add_test(rows, f"{name} top2 - {edit}", edits["top2"] - edits[edit], "+")

    for gradient_attack in ["fgsm", "pgd"]:
        both = (hit[gradient_attack] & hit["diffusion"]).numpy()
        rows.append({"measure": f"{gradient_attack}_diffusion_both_hit", "mean": int(both.sum())})
        for hypothesis, metric, predicted in [("H1", "switched", "+"), ("H1", "l0", "+"), ("H2", "selectivity_up", "-"),
                                              ("H2", "interference_up", "+")]:
            difference = features[gradient_attack][metric][both] - features["diffusion"][metric][both]
            add_test(rows, f"{hypothesis} {metric}: {gradient_attack} - diffusion", difference, predicted)
        size = {name: (acts[name] - a_clean).norm(dim=1).numpy()[both] for name in [gradient_attack, "diffusion"]}
        size_difference = size[gradient_attack] - size["diffusion"]
        add_test(rows, f"activation change: {gradient_attack} / diffusion", size[gradient_attack] / size["diffusion"])
        switched = features[gradient_attack]["switched"][both] - features["diffusion"]["switched"][both]
        value, low, high = difference_at_equal_size(switched.astype(float), size_difference)
        rows.append({"measure": f"H1 switched at equal size: {gradient_attack} - diffusion", "n": len(switched),
                     "mean": value, "ci_low": low, "ci_high": high, "decision": decide(low, high, "+")})
        rows.append({"measure": f"share of images where {gradient_attack} moves the activation less",
                     "n": len(switched), "mean": float((size_difference < 0).mean())})
        # The direct version: same direction as the gradient attack's change, but as long as diffusion's change.
        ratio = torch.tensor(size["diffusion"] / size[gradient_attack])[:, None]
        a_rescaled = a_clean[both] + ratio * (acts[gradient_attack][both] - a_clean[both])
        with torch.no_grad():
            active = sae.encode(a_rescaled) > 0
        rescaled = (active != (z_clean[both] > 0)).sum(dim=1).numpy() - features["diffusion"]["switched"][both]
        add_test(rows, f"H1 switched, {gradient_attack} rescaled: {gradient_attack} - diffusion", rescaled, "+")
        for first, second in [(gradient_attack, "diffusion"), ("diffusion", gradient_attack)]:
            result = cross_results(model, sae, acts[first][both], acts[second][both], a_clean[both], y[both], target[both])
            pair = f"{first} edited with {second} features"
            for name, values in result.items():
                add_test(rows, f"{pair}: {name}", values)
            for control in ["other_image", "same_pair"]:
                add_test(rows, f"{pair}: cross - {control}", result["cross"] - result[f"cross_{control}"], "+")
                add_test(rows, f"{pair}: shared - {control}", result["shared"] - result[f"shared_{control}"], "+")
    table = pd.DataFrame(rows)
    for position, (column, value) in enumerate([("study", study), ("victim_seed", victim_seed), ("sae_seed", sae_seed)]):
        table.insert(position, column, value)
    return table


# --- Summary over cases ----------------------------------------------------------------------------------------------

def summarise(cases):
    """One row per study and measure: the spread over SAE seeds or victims, and how often each decision came up.

    For the victims study the three SAE seeds are averaged first, so that each victim counts once in the mean and
    interval. The decision counts are over all cases (3 per victim). In the sae_seeds study the interval covers the
    choice of SAE only: every SAE sees the same images of the same victim.

    Args:
        cases: DataFrame from `run_case`, all cases stacked.

    Returns:
        DataFrame with n_units, mean, min, max, a 95% bootstrap interval over the units and decision counts.
    """
    rows = []
    for (study, measure), group in cases.groupby(["study", "measure"], sort=False):
        unit = "sae_seed" if study == "sae_seeds" else "victim_seed"
        values = group.groupby(unit)["mean"].mean().to_numpy()
        low, high = metrics.bootstrap_ci(values)
        counts = group["decision"].fillna("").value_counts()
        rows.append({"study": study, "measure": measure, "n_units": len(values), "mean": values.mean(),
                     "min": values.min(), "max": values.max(), "ci_low": low, "ci_high": high, "n_cases": len(group),
                     **{word: int(counts.get(word, 0)) for word in ["supported", "inconclusive", "contradicted"]}})
    return pd.DataFrame(rows)


def main():
    """Run all cases in parallel and write the two tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "generality"))
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = [("sae_seeds", 0, seed) for seed in SAE_SEEDS]
    # Train each new victim once, before its SAE seeds run in parallel.
    m = load_all()
    train_config = yaml.safe_load((REPO_ROOT / "configs" / "victims.yaml").read_text())
    for seed in VICTIM_SEEDS:
        load_or_train(m, "victims", seed, VICTIM_SAE_SEEDS[0], train_config)
        cases += [("victims", seed, sae_seed) for sae_seed in VICTIM_SAE_SEEDS]
        print(f"victim {seed} ready", flush=True)
    tables = []
    with ProcessPoolExecutor(args.workers) as pool:
        for case, table in zip(cases, pool.map(run_case, cases)):
            tables.append(table)
            print(f"{case}: done", flush=True)
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(out / "cases.csv", index=False)
    summarise(table).to_csv(out / "summary.csv", index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

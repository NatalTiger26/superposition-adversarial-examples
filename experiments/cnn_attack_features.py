"""Stretch S1: H1 to H3 on the CNN victim (DEV batch only). Does the MLP result replicate on a conv network?

Same design as experiments/attack_features.py and experiments/hypotheses.py, with the CNN (seed 0) as the victim
and the conv SAE (configs/cnn.yaml) on its last conv layer:

- Images: dev images the CNN classifies correctly, targeted at the CNN's own top wrong class.
- Attacks: the diffusion attack at the frozen start and w (configs/features.yaml) with the CNN's gradient, and
  targeted FGSM with eta matched to the diffusion attack's RMSE on these images (same rule as for the MLP).
- Codes: each image gives 16 position vectors (32 channels); the SAE turns each into 128 features. The image's
  code is the 16 x 128 = 2048 (position, feature) values.
  - H1 breadth: L0 (|dz| > 0.1) and `switched` over the 2048 values.
  - H2 selectivity and interference: on the image-level code summed over positions (128 features), because
    selectivity is a property of a feature for a class, wherever it fires.
  - H3 causal: reset the top-2 changed (position, feature) values to clean, versus 2 random active ones.
- Tests: paired FGSM - diffusion on images both attacks hit (H1, H2), and top-2 minus random_active per attack
  (H3), with 95% bootstrap intervals (1,000 resamples, seed 0). EXPLORATORY: dev only, not in the prereg.

    uv run python experiments/cnn_attack_features.py
Writes results/cnn/attack_features/{per_image.csv, hypotheses.csv, settings.json, README.md}.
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

from experiments.attack_features import feature_metrics, selectivity_table  # noqa: E402
from src import attacks, metrics, victims  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import cnn_channel_vectors, cnn_run_from_channel_vectors  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
POSITIONS = 16  # 4 x 4 positions in the last conv layer


def load_cnn_and_sae(cnn_config):
    """The seed-0 CNN and its conv SAE, both from `make cnn`."""
    cnn = victims.make_cnn()
    cnn.load_state_dict(torch.load(victims.CHECKPOINT_DIR / "cnn_seed0.pt", weights_only=True))
    settings = cnn_config["sae"]
    sae = sae_lib.load_sae(sae_lib.checkpoint_path("cnn", settings["k"], settings["multiplier"], 0))
    return cnn.eval(), sae


@torch.no_grad()
def image_codes(cnn, sae, x):
    """SAE codes of images x (B, 64), one row per image: (B, 16 * F), position by position."""
    z = sae.encode(cnn_channel_vectors(cnn, x))  # (B * 16, F)
    return z.reshape(len(x), -1)


def summed_codes(codes, n_features):
    """Image-level code (B, F): each feature's activation summed over the 16 positions."""
    return codes.reshape(len(codes), POSITIONS, n_features).sum(dim=1)


@torch.no_grad()
def cnn_causal_recovery(cnn, sae, x_adv, x_clean, k, seed=0):
    """Reset the top-k changed (position, feature) values to clean, or k random active ones; is the attack undone?

    The CNN version of `metrics.causal_recovery` with control "random_active". The attacked vectors' SAE error
    term is kept, so only the chosen values change.

    Args:
        cnn, sae: the victim and its conv SAE. x_adv, x_clean: attacked and clean images (B, 64). k: int.

    Returns:
        (top, control): bool tensors (B,), True where the prediction returns to the clean prediction.
    """
    vectors_adv = cnn_channel_vectors(cnn, x_adv)  # (B * 16, 32)
    z_adv = sae.encode(vectors_adv).reshape(len(x_adv), -1)  # (B, 16 * F)
    z_clean = image_codes(cnn, sae, x_clean)
    error = vectors_adv - sae.decode(z_adv.reshape(len(x_adv) * POSITIONS, -1))
    original = cnn(x_clean).argmax(dim=1)

    def recovered(indices):
        """Bool (B,): does the prediction return to `original` when values `indices` (B, k) are reset?"""
        z_fixed = z_adv.clone()
        z_fixed.scatter_(1, indices, z_clean.gather(1, indices))
        vectors = sae.decode(z_fixed.reshape(len(x_adv) * POSITIONS, -1)) + error
        return cnn_run_from_channel_vectors(cnn, vectors, len(x_adv)).argmax(dim=1) == original

    top_idx = metrics.top_changed(z_adv - z_clean, k)
    scores = torch.rand(z_adv.shape, generator=torch.Generator().manual_seed(seed))
    scores = scores + 2.0 * ~((z_adv > 0) | (z_clean > 0))  # inactive values sort after every active one
    return recovered(top_idx), recovered(scores.argsort(dim=1)[:, :k])


def cnn_targets(cnn, x, y):
    """Keep the images the CNN gets right; target each at the CNN's top wrong class. Returns (keep mask, target)."""
    with torch.no_grad():
        logits = cnn(x)
    keep = logits.argmax(dim=1) == y
    wrong = logits.clone()
    wrong[torch.arange(len(y)), y] = -float("inf")
    return keep, wrong.argmax(dim=1)


def rmse(a, b):
    """RMSE pooled over all pixels of all images (float), as in the notebook's attack_metrics."""
    return (a - b).square().mean().sqrt().item()


def matched_eta(cnn, x, target, goal, step):
    """The FGSM eta on the grid step, 2 * step, ... whose RMSE is closest to `goal`."""
    grid = np.arange(step, 1.0 + step / 2, step)
    gaps = [abs(rmse(attacks.targeted_fgsm(x, target, float(eta), cnn), x) - goal) for eta in grid]
    return float(grid[int(np.argmin(gaps))])


def per_attack(name, cnn, sae, m, x, y, target, x_adv, sel, config):
    """Per-image success flags and feature metrics for one attack (DataFrame, one row per image)."""
    with torch.no_grad():
        hit = (cnn(x_adv).argmax(dim=1) == target).numpy()
    preserved = (m.predict_ref(x_adv) == y).cpu().numpy()
    z_clean, z_adv = image_codes(cnn, sae, x), image_codes(cnn, sae, x_adv)
    n_features = sae.W_dec.shape[1]
    pooled = feature_metrics(sae, summed_codes(z_clean, n_features), summed_codes(z_adv, n_features),
                             target, sel, config)
    flat = metrics.breadth(z_adv - z_clean, config["breadth_thresh"])
    table = pd.DataFrame({
        "hit": hit, "preserved": preserved, "joint": hit & preserved,
        "l0": flat["l0"].numpy(), "switched": ((z_adv > 0) != (z_clean > 0)).sum(dim=1).numpy(),
        "selectivity_up": pooled["selectivity_up"], "interference_up": pooled["interference_up"]})
    h3 = np.full(len(x), np.nan)
    if hit.any():
        mask = torch.tensor(hit)
        top, control = cnn_causal_recovery(cnn, sae, x_adv[mask], x[mask], k=2)
        h3[hit] = top.float().numpy() - control.float().numpy()
    table["h3_diff"] = h3
    return table.add_prefix(f"{name}_")


def hypotheses(per_image, boot):
    """H1 to H3 on the CNN, as in experiments/hypotheses.py. Returns a DataFrame of tests."""
    both = per_image["fgsm_hit"] & per_image["diffusion_hit"]
    rows = []
    for hypothesis, metric, predicted in [("H1", "l0", "+"), ("H1", "switched", "+"),
                                          ("H2", "selectivity_up", "-"), ("H2", "interference_up", "+")]:
        diff = (per_image.loc[both, f"fgsm_{metric}"] - per_image.loc[both, f"diffusion_{metric}"]).dropna()
        rows.append({"hypothesis": hypothesis, "test": f"{metric} FGSM - diffusion", "predicted": predicted,
                     "n": len(diff), "values": diff.to_numpy()})
    for attack in ["fgsm", "diffusion"]:
        values = per_image[f"{attack}_h3_diff"].dropna()
        rows.append({"hypothesis": "H3", "test": f"top-2 minus random_active, {attack}", "predicted": "+",
                     "n": len(values), "values": values.to_numpy()})
    for row in rows:
        low, high = metrics.bootstrap_ci(row["values"], n=boot["n"], seed=boot["seed"])
        row.update({"mean": row["values"].mean(), "ci_low": low, "ci_high": high})
        sign = 1 if row["predicted"] == "+" else -1
        if low <= 0 <= high:
            row["reading"] = "inconclusive"  # the interval includes 0
        elif sign * row["mean"] > 0:
            row["reading"] = "as predicted"
        else:
            row["reading"] = "opposite"
        del row["values"]
    return pd.DataFrame(rows)


def main():
    """Attack the CNN on dev, compute the feature metrics, run the H1-H3 tests and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "cnn" / "attack_features"))
    args = parser.parse_args()
    features_config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    cnn_config = yaml.safe_load((REPO_ROOT / "configs" / "cnn.yaml").read_text())

    m = load_all()
    cnn, sae = load_cnn_and_sae(cnn_config)
    x_all, y_all, _ = m.get_batch(m.dev_idx)
    keep, target_all = cnn_targets(cnn, x_all, y_all)
    x, y, target = x_all[keep], y_all[keep], target_all[keep]

    diffusion = features_config["diffusion"]
    x_diffusion = attacks.diffusion_attack(x, target, diffusion["start"], diffusion["w"], cnn, m.denoiser,
                                           seed=diffusion["seed"])
    eta = matched_eta(cnn, x, target, rmse(x_diffusion, x), features_config["eta_grid_step"])
    x_fgsm = attacks.targeted_fgsm(x, target, eta, cnn)

    # Selectivity of the image-level (summed) features for every class, from the training images.
    with torch.no_grad():
        train_codes = summed_codes(image_codes(cnn, sae, m.X[m.train]), sae.W_dec.shape[1])
    sel = selectivity_table(train_codes, m.Y[m.train])

    per_image = pd.concat([
        pd.DataFrame({"image_index": m.dev_idx[keep.numpy()], "label": y.numpy(), "target": target.numpy()}),
        per_attack("fgsm", cnn, sae, m, x, y, target, x_fgsm, sel, features_config),
        per_attack("diffusion", cnn, sae, m, x, y, target, x_diffusion, sel, features_config)], axis=1)
    tests = hypotheses(per_image, features_config["bootstrap"])

    with torch.no_grad():
        fidelity = {name: sae_lib.variance_explained(cnn_channel_vectors(cnn, images),
                                                     sae(cnn_channel_vectors(cnn, images))[0])
                    for name, images in [("clean", x), ("fgsm", x_fgsm), ("diffusion", x_diffusion)]}
    settings = {"split": "dev", "n_images": int(len(x)), "diffusion_start": diffusion["start"],
                "diffusion_w": diffusion["w"], "fgsm_eta": eta,
                "rmse": {"fgsm": rmse(x_fgsm, x), "diffusion": rmse(x_diffusion, x)},
                "targeted_success": {a: float(per_image[f"{a}_hit"].mean()) for a in ["fgsm", "diffusion"]},
                "joint_success": {a: float(per_image[f"{a}_joint"].mean()) for a in ["fgsm", "diffusion"]},
                "both_hit": int((per_image["fgsm_hit"] & per_image["diffusion_hit"]).sum()),
                "sae_fidelity": fidelity}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_image.to_csv(out / "per_image.csv", index=False)
    tests.to_csv(out / "hypotheses.csv", index=False)
    (out / "settings.json").write_text(json.dumps(settings, indent=2))
    (out / "README.md").write_text(f"""# H1 to H3 on the CNN victim

> **EXPLORATORY (dev batch, CNN seed 0).** Not part of the pre-registration. A replication check of the MLP result.

_Generated by `experiments/cnn_attack_features.py`._ {len(x)} dev images the CNN gets right. Diffusion attack at
start {diffusion['start']}, w {diffusion['w']} (RMSE {settings['rmse']['diffusion']:.3f}); FGSM at eta {eta} (RMSE
{settings['rmse']['fgsm']:.3f}). Targeted success: FGSM {settings['targeted_success']['fgsm']:.3f}, diffusion
{settings['targeted_success']['diffusion']:.3f}. Joint success: FGSM {settings['joint_success']['fgsm']:.3f}, diffusion
{settings['joint_success']['diffusion']:.3f}. Both hit: {settings['both_hit']}.

Conv SAE variance explained: clean {fidelity['clean']:.3f}, FGSM {fidelity['fgsm']:.3f}, diffusion
{fidelity['diffusion']:.3f} (the MLP bar is 0.85).

L0 and `switched` count changed (position, feature) values out of 16 x 128. H2 uses each feature's activation summed
over positions. H3 resets 2 (position, feature) values. 95% bootstrap intervals (1,000 resamples, seed 0).

{tests.round(4).to_markdown(index=False)}
""")
    print(json.dumps(settings, indent=2))
    print(tests.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

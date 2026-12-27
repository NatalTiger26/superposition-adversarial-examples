"""Do the main findings of experiments/generality.py also hold on the CNN victims? (dev, exploratory)

For the 5 CNNs of `make cnn`, each with its own conv SAE, at the last conv layer. The questions were taken over from
generality.py and fixed before running. One difference: all resets here use only the images both attacks hit, while
generality.py uses each attack's own hit images for H3:
  - H1: features switched, FGSM minus diffusion, at equal pixel change and with FGSM's activation change rescaled to
    the diffusion attack's length;
  - H3: resetting the top k values against moving straight back with the same progress towards clean;
  - sharing: how many of the top k values the two attacks share, and whether resetting the OTHER attack's top k
    undoes the attack, against another image with the same original and target digit.
A "value" is one feature at one of the 16 positions (2,048 per image), so k = 2 is a much smaller share than on the
MLP. k = 8 is reported too.

    uv run python experiments/cnn_generality.py
Writes results/generality/cnn_cases.csv and cnn_summary.csv. The holdout is never used.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.cnn_attack_features import POSITIONS, cnn_targets, matched_eta, rmse  # noqa: E402
from experiments.generality import CHECKPOINTS, add_test, pick_partner, shared_count  # noqa: E402
from src import attacks, metrics, victims  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import cnn_channel_vectors, cnn_run_from_channel_vectors  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CNN_SEEDS = [0, 1, 2, 3, 4]


def load_cnn_and_sae(m, seed, settings):
    """CNN number `seed` from `make cnn` and its conv SAE (trained here if it does not exist yet).

    Args:
        m: NotebookSetup. seed: CNN seed. settings: the `sae` part of configs/cnn.yaml.

    Returns:
        (CNN in eval mode, TopKSAE).
    """
    cnn = victims.make_cnn()
    cnn.load_state_dict(torch.load(victims.CHECKPOINT_DIR / f"cnn_seed{seed}.pt", weights_only=True))
    path = sae_lib.checkpoint_path("cnn", settings["k"], settings["multiplier"], 0)  # the SAE of CNN 0
    if seed > 0:
        path = CHECKPOINTS / f"sae_cnn{seed}.pt"
    if not path.exists():
        with torch.no_grad():
            vectors = cnn_channel_vectors(cnn, m.X[m.train])  # (1347 * 16, 32)
        sae, _ = sae_lib.train_sae(vectors, settings["multiplier"] * vectors.shape[1], settings["k"], seed=0)
        path.parent.mkdir(parents=True, exist_ok=True)
        sae_lib.save_sae(sae, path)
    return cnn.eval(), sae_lib.load_sae(path)


@torch.no_grad()
def activations(cnn, x):
    """All 16 channel vectors of an image in one row: x (B, 64) -> (B, 16 * 32)."""
    return cnn_channel_vectors(cnn, x).reshape(len(x), -1)


@torch.no_grad()
def encode(sae, a):
    """SAE codes for activations a (B, 16 * 32), position by position: (B, 16 * F)."""
    return sae.encode(a.reshape(len(a) * POSITIONS, -1)).reshape(len(a), -1)


@torch.no_grad()
def value_edit(sae, z_adv, z_clean, indices):
    """Change of the activation when the (position, feature) values `indices` (B, k) go back to clean: (B, 16 * 32)."""
    dz = torch.zeros_like(z_adv)
    dz.scatter_(1, indices, (z_clean - z_adv).gather(1, indices))
    return (dz.reshape(len(dz) * POSITIONS, -1) @ sae.W_dec.T).reshape(len(dz), -1)


@torch.no_grad()
def recovers(cnn, a, original):
    """1.0 where the CNN's prediction from activations a (B, 16 * 32) equals `original` (B,), else 0.0."""
    logits = cnn_run_from_channel_vectors(cnn, a.reshape(len(a) * POSITIONS, -1), len(a))
    return (logits.argmax(dim=1) == original).float().numpy()


def run_cnn(m, seed, features_config, cnn_config):
    """Every measure for one CNN. Returns a DataFrame, one row per measure."""
    cnn, sae = load_cnn_and_sae(m, seed, cnn_config["sae"])
    x, y, _ = m.get_batch(m.dev_idx)
    keep, target = cnn_targets(cnn, x, y)
    x, y, target = x[keep], y[keep], target[keep]
    settings = features_config["diffusion"]
    images = {"diffusion": attacks.diffusion_attack(x, target, settings["start"], settings["w"], cnn, m.denoiser,
                                                    seed=settings["seed"])}
    eta = matched_eta(cnn, x, target, rmse(images["diffusion"], x), features_config["eta_grid_step"])
    images["fgsm"] = attacks.targeted_fgsm(x, target, eta, cnn)
    with torch.no_grad():
        hit = {name: cnn(x_adv).argmax(dim=1) == target for name, x_adv in images.items()}
    both = hit["fgsm"] & hit["diffusion"]
    y, target = y[both], target[both]
    a_clean = activations(cnn, x[both])
    acts = {name: activations(cnn, x_adv[both]) for name, x_adv in images.items()}
    z_clean = encode(sae, a_clean)
    codes = {name: encode(sae, a) for name, a in acts.items()}
    rows = [{"measure": f"{name}_hit_rate", "mean": hit[name].float().mean().item()} for name in images]
    rows += [{"measure": f"{name}_rmse", "mean": rmse(images[name], x)} for name in images]
    rows.append({"measure": "both_hit", "mean": int(both.sum())})

    # H1 at equal pixel change, then with FGSM's activation change as long as the diffusion attack's.
    size = {name: (a - a_clean).norm(dim=1, keepdim=True) for name, a in acts.items()}
    a_rescaled = a_clean + (acts["fgsm"] - a_clean) * size["diffusion"] / size["fgsm"]
    switched = {name: ((z > 0) != (z_clean > 0)).sum(dim=1).numpy()
                for name, z in [*codes.items(), ("rescaled", encode(sae, a_rescaled))]}
    add_test(rows, "activation change: fgsm / diffusion", (size["fgsm"] / size["diffusion"])[:, 0].numpy())
    add_test(rows, "H1 switched: fgsm - diffusion", switched["fgsm"] - switched["diffusion"], "+")
    add_test(rows, "H1 switched, fgsm rescaled: fgsm - diffusion", switched["rescaled"] - switched["diffusion"], "+")

    partner = pick_partner(10 * y + target)
    has_partner = (partner >= 0).numpy()
    for k in [2, 8]:
        top = {name: metrics.top_changed(z - z_clean, k) for name, z in codes.items()}
        shared = shared_count(top["fgsm"], top["diffusion"])
        shared_pair = np.where(has_partner, shared_count(top["fgsm"], top["diffusion"][partner.clamp_min(0)]), np.nan)
        add_test(rows, f"k={k} shared", shared)
        add_test(rows, f"k={k} shared - same_pair", shared - shared_pair, "+")
        for name, other in [("fgsm", "diffusion"), ("diffusion", "fgsm")]:
            a, z = acts[name], codes[name]
            own_edit = value_edit(sae, z, z_clean, top[name])
            back = (a_clean - a) / size[name]  # unit vector towards clean
            projection = (own_edit * back).sum(dim=1, keepdim=True) * back
            own = recovers(cnn, a + own_edit, y)
            straight = recovers(cnn, a + projection, y)
            cross = recovers(cnn, a + value_edit(sae, z, z_clean, top[other]), y)
            pair = recovers(cnn, a + value_edit(sae, z, z_clean, top[other][partner.clamp_min(0)]), y)
            pair = np.where(has_partner, pair, np.nan)
            for label, values in [("own", own), ("projection", straight), ("cross", cross), ("cross_same_pair", pair)]:
                add_test(rows, f"k={k} {name}: {label}", values)
            add_test(rows, f"k={k} {name}: own - projection", own - straight, "+")
            add_test(rows, f"k={k} {name}: cross - same_pair", cross - pair, "+")
    table = pd.DataFrame(rows)
    table.insert(0, "cnn_seed", seed)
    return table


def main():
    """Run the 5 CNNs and write one table per CNN and one over CNNs."""
    features_config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    cnn_config = yaml.safe_load((REPO_ROOT / "configs" / "cnn.yaml").read_text())
    m = load_all()
    cases = pd.concat([run_cnn(m, seed, features_config, cnn_config) for seed in CNN_SEEDS], ignore_index=True)
    rows = []
    for measure, group in cases.groupby("measure", sort=False):
        rows.append({"measure": measure, "n_cnns": len(group), "mean": group["mean"].mean(),
                     "min": group["mean"].min(), "max": group["mean"].max(),
                     "supported": int((group["decision"] == "supported").sum()),
                     "contradicted": int((group["decision"] == "contradicted").sum())})
    summary = pd.DataFrame(rows)
    out = REPO_ROOT / "results" / "generality"
    out.mkdir(parents=True, exist_ok=True)
    cases.to_csv(out / "cnn_cases.csv", index=False)
    summary.to_csv(out / "cnn_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

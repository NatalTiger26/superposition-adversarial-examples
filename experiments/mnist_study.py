"""H1 and H3 on MNIST, and tests of their explanations on images never used before (predictions M1 to M5).

The five predictions, for one victim (a prediction holds if at least 4 of the 5 victims support it):
  M1  FGSM switches more SAE features on or off than the diffusion attack, at equal pixel change.
  M2  Most of that is the size of the push: at equal hidden change less than half of the difference is left.
  M3  Resetting the top 2 changed features undoes more attacks than resetting 2 random active ones.
  M4  Those features are not special: moving straight back to clean by the same progress works as well (within 0.10).
  M5  The attacks share features: resetting the OTHER attack's top 2 from the same image undoes more attacks than
      those from another image with the same target.

    uv run python experiments/mnist_study.py --sweep         choose the attack settings (dev, victim 0)
    uv run python experiments/mnist_study.py --split dev     quality gates and M1 to M5 on dev images
    uv run python experiments/mnist_study.py --split test    the final test, once, after prereg_mnist.md is committed
Needs experiments/train_mnist.py first. Writes results/mnist/dev/ or results/mnist/test/.
"""

import argparse
import pickle
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from experiments.attack_features import feature_metrics, selectivity_table  # noqa: E402
from experiments.generality import K, LAYER, add_test, cross_results, edit_results, pooled_rmse, top_wrong_class  # noqa: E402
from experiments.train_mnist import sae_path  # noqa: E402
from src import attacks, metrics, mnist  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src.activations import collect  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results" / "mnist"
PREDICTIONS = ["M1", "M2", "M3", "M4", "M5"]
M4_MARGIN = 0.10
# These files fix the final test, so they must be committed before it runs.
FROZEN_FILES = ["prereg_mnist.md", "configs/mnist.yaml", "configs/features.yaml", "experiments/mnist_study.py",
                "experiments/generality.py", "experiments/attack_features.py", "experiments/train_mnist.py", "src"]


# --- Setup -----------------------------------------------------------------------------------------------------------

def load_models(config):
    """The trained networks from checkpoints/mnist/.

    Returns:
        (list of 5 victims, list of their SAEs, TinyUNet, SVM judge).
    """
    victims, saes = [], []
    for seed in config["victim_seeds"]:
        victim = mnist.make_mnist_cnn()
        victim.load_state_dict(torch.load(mnist.CHECKPOINT_DIR / f"victim_seed{seed}.pt", weights_only=True))
        victims.append(victim.eval())
        saes.append(sae_lib.load_sae(sae_path(seed, config["sae"])))
    unet = mnist.TinyUNet(config["unet"]["base"])
    unet.load_state_dict(torch.load(mnist.CHECKPOINT_DIR / "unet.pt", weights_only=True))
    judge = pickle.loads((mnist.CHECKPOINT_DIR / "judge.pkl").read_bytes())
    return victims, saes, unet.eval(), judge


def choose_images(part, n, victims, judge, seed):
    """A random sample of n images that all 5 victims and the judge classify correctly.

    Args:
        part: "dev" or "test". n: number of images. victims: list of models. judge: SVC. seed: seed of the sample.

    Returns:
        x (n, 784), y (n,).
    """
    x, y = mnist.load_images(part)
    usable = attacks.predict_ref(judge, x) == y
    with torch.no_grad():
        for victim in victims:
            usable &= victim(x).argmax(dim=1) == y
    pick = np.random.default_rng(seed).permutation(np.flatnonzero(usable.numpy()))[:n]
    return x[pick], y[pick]


def diffusion_images(x, target, start, w, victim, unet, seed, batch=100):
    """The diffusion attack in batches of 100 images, to limit memory. Each batch gets its own noise seed.

    Args:
        x: clean images (B, 784). target: (B,). start, w: attack settings. seed: noise seed of the first batch.

    Returns:
        attacked images (B, 784).
    """
    return torch.cat([attacks.diffusion_attack(x[i:i + batch], target[i:i + batch], start, w, victim, unet,
                                               seed=seed + i // batch) for i in range(0, len(x), batch)])


def matched_eta(victim, x, target, goal, step):
    """The FGSM eta on the grid step, 2 * step, ..., 1 whose RMSE is closest to `goal`. Returns a float."""
    grid = np.arange(step, 1 + step / 2, step)
    gaps = [abs(pooled_rmse(attacks.targeted_fgsm(x, target, float(eta), victim), x) - goal) for eta in grid]
    return round(float(grid[int(np.argmin(gaps))]), 4)


# --- Choosing the settings (dev only) --------------------------------------------------------------------------------

def sweep(config, victims, unet, judge):
    """Attack 200 dev images with every (start, w) on victim 0 and print the setting the notebook's rule picks.

    The rule: drop settings with label preservation below 0.75, then take the highest joint success. The chosen values
    are copied into configs/mnist.yaml by hand.
    """
    x, y = choose_images("dev", config["images"]["dev"], victims, judge, config["images"]["seed"])
    x, y = x[:200], y[:200]
    target = top_wrong_class(victims[0], x, y)
    rows = []
    settings = [(start, w) for grid in config["sweep"] for start in grid["start"] for w in grid["w"]]
    for start, w in dict.fromkeys(settings):  # each setting once, in order
        x_adv = diffusion_images(x, target, start, w, victims[0], unet, config["noise_seed"])
        rows.append({"start": start, "w": w, **attacks.attack_metrics(x_adv, x, y, target, victims[0], judge)})
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    (RESULTS / "dev").mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / "dev" / "sweep.csv", index=False)
    allowed = table[table["label preservation"] >= 0.75]
    print("Chosen:", allowed.loc[allowed["joint success"].idxmax()].to_dict() if len(allowed) else "no setting allowed")


# --- One victim ------------------------------------------------------------------------------------------------------

def predictions_table(rows):
    """Apply the decision rules of M1 to M5 to one victim's measures.

    Args:
        rows: list of dicts from `add_test`, with "measure", "ci_low", "ci_high".

    Returns:
        dict "M1".."M5" -> "supported", "contradicted" or "inconclusive".
    """
    interval = {row["measure"]: (row["ci_low"], row["ci_high"]) for row in rows if "ci_low" in row}

    def above_zero(names):
        """Supported if every interval is above 0, contradicted if any is below 0."""
        if all(interval[name][0] > 0 for name in names):
            return "supported"
        return "contradicted" if any(interval[name][1] < 0 for name in names) else "inconclusive"

    result = {"M1": above_zero(["H1 switched"]), "M2": above_zero(["H1 switched - 2 x rescaled"]),
              "M3": above_zero([f"{name} top2 - random_active" for name in ["fgsm", "diffusion"]]),
              "M5": above_zero([f"{name}: cross - other_image" for name in ["fgsm", "diffusion"]])}
    if result["M1"] != "supported" and result["M2"] == "supported":
        result["M2"] = "inconclusive"  # there is no difference to explain
    m4 = [interval[f"{name} top2 - projection"] for name in ["fgsm", "diffusion"]]
    if all(-M4_MARGIN < low and high < M4_MARGIN for low, high in m4):
        result["M4"] = "supported"
    elif any(low > M4_MARGIN or high < -M4_MARGIN for low, high in m4):
        result["M4"] = "contradicted"
    else:
        result["M4"] = "inconclusive"
    return {name: result[name] for name in PREDICTIONS}


def study_victim(seed, victim, sae, x, y, unet, judge, codes_train, y_train, eta, config, features_config):
    """Attack the images and compute every measure for one victim.

    Args:
        seed: victim seed. x: images (B, 784). y: labels (B,). codes_train: SAE codes of training images (N, F),
        y_train: their labels (for target selectivity, H2). eta: FGSM step, or None to match the diffusion RMSE.

    Returns:
        (list of measure rows, dict of M1 to M5 decisions, eta).
    """
    target = top_wrong_class(victim, x, y)
    images = {"diffusion": diffusion_images(x, target, config["attack"]["start"], config["attack"]["w"], victim, unet,
                                            config["noise_seed"])}
    if eta is None:
        eta = matched_eta(victim, x, target, pooled_rmse(images["diffusion"], x), config["eta_grid_step"])
    images["fgsm"] = attacks.targeted_fgsm(x, target, eta, victim)
    a_clean = collect(victim, x, LAYER)
    acts = {name: collect(victim, x_adv, LAYER) for name, x_adv in images.items()}
    with torch.no_grad():
        z_clean = sae.encode(a_clean)
        codes = {name: sae.encode(a) for name, a in acts.items()}
        hit = {name: victim(x_adv).argmax(dim=1) == target for name, x_adv in images.items()}
        both = hit["fgsm"] & hit["diffusion"]
        rows = [{"measure": "sae variance explained, clean", "mean": metrics.sae_fidelity(sae, a_clean)},
                {"measure": "images both attacks hit", "mean": int(both.sum())}]
        for name in images:
            rows.append({"measure": f"sae variance explained, {name}", "mean": metrics.sae_fidelity(sae, acts[name])})
            rows += [{"measure": f"{name} {key}", "mean": value} for key, value in
                     attacks.attack_metrics(images[name], x, y, target, victim, judge).items()]

    # M1 and M2: features switched, on images both attacks hit.
    change = {name: acts[name][both] - a_clean[both] for name in images}
    size = {name: d.norm(dim=1, keepdim=True) for name, d in change.items()}
    with torch.no_grad():
        # FGSM's change in the same direction, but as long as the diffusion attack's change.
        z_rescaled = sae.encode(a_clean[both] + change["fgsm"] * size["diffusion"] / size["fgsm"])
    was_active = z_clean[both] > 0
    switched = {name: ((z > 0) != was_active).sum(dim=1).numpy().astype(float) for name, z in
                [("fgsm", codes["fgsm"][both]), ("diffusion", codes["diffusion"][both]), ("rescaled", z_rescaled)]}
    for name in images:  # eta matches the RMSE over all images; this is the RMSE on the images M1 uses
        rows.append({"measure": f"{name} RMSE, both-hit images", "mean": pooled_rmse(images[name][both], x[both])})
    difference = switched["fgsm"] - switched["diffusion"]
    left = switched["rescaled"] - switched["diffusion"]
    add_test(rows, "activation change: fgsm / diffusion", (size["fgsm"] / size["diffusion"])[:, 0].numpy())
    add_test(rows, "H1 switched", difference)
    add_test(rows, "H1 switched, fgsm rescaled", left)
    add_test(rows, "H1 switched - 2 x rescaled", difference - 2 * left)

    # M3 and M4: feature resets, on the images each attack hit.
    for name in ["fgsm", "diffusion"]:
        mask = hit[name]
        recovery = metrics.causal_recovery(victim, sae, LAYER, images[name][mask], x[mask], K, control="random_active")
        control = recovery["control_per_image"].float().numpy()
        edits = edit_results(victim, sae, acts[name][mask], a_clean[mask], y[mask])
        assert np.array_equal(edits["top2"], recovery["top_per_image"].float().numpy())
        for label, values in [("top2", edits["top2"]), ("random_active", control), ("projection", edits["projection"]),
                              ("shrink", edits["shrink"])]:
            add_test(rows, f"{name} {label}", values)
        add_test(rows, f"{name} top2 - random_active", edits["top2"] - control)
        add_test(rows, f"{name} top2 - projection", edits["top2"] - edits["projection"])

    # M5: the other attack's features, on images both attacks hit.
    for name, other in [("fgsm", "diffusion"), ("diffusion", "fgsm")]:
        result = cross_results(victim, sae, acts[name][both], acts[other][both], a_clean[both], y[both], target[both])
        for label, values in result.items():
            add_test(rows, f"{name}: {label}", values)
        for label in ["other_image", "same_pair"]:
            add_test(rows, f"{name}: cross - {label}", result["cross"] - result[f"cross_{label}"])

    # H2, reported without a prediction.
    selectivity = selectivity_table(codes_train, y_train)
    kind = {name: feature_metrics(sae, z_clean[both], codes[name][both], target[both], selectivity, features_config)
            for name in images}
    for metric in ["selectivity_up", "interference_up"]:
        add_test(rows, f"H2 {metric}", kind["fgsm"][metric] - kind["diffusion"][metric])
    return [{"victim": seed, **row} for row in rows], predictions_table(rows), eta


# --- Gates, guard and output -----------------------------------------------------------------------------------------

def gate_rows(seed, accuracy, dead, measures):
    """The quality gates of one victim as a dict (values, and `passes`). measures: DataFrame of its measures."""
    value = measures.set_index("measure")["mean"]
    names = ["clean", "fgsm", "diffusion"]
    row = {"victim": seed, "accuracy": accuracy, "sae dead": dead,
           **{f"sae var {name}": value[f"sae variance explained, {name}"] for name in names},
           **{f"{name} success": value[f"{name} targeted success"] for name in names[1:]},
           "rmse ratio": value["fgsm RMSE"] / value["diffusion RMSE"]}
    row["passes"] = bool(accuracy >= 0.98 and dead <= 0.20 and min(row[f"sae var {name}"] for name in names) >= 0.85
                         and min(row["fgsm success"], row["diffusion success"]) >= 0.5 and abs(row["rmse ratio"] - 1) <= 0.02)
    return row


def final_test_problems(repo_root=REPO_ROOT):
    """Reasons the final test may not run (list of str, empty if it may)."""
    problems = []
    prereg = Path(repo_root) / "prereg_mnist.md"
    if not prereg.exists() or "DRAFT" in prereg.read_text():
        problems.append("prereg_mnist.md is missing or still a DRAFT")
    status = subprocess.run(["git", "status", "--porcelain", "--", *FROZEN_FILES], cwd=repo_root, capture_output=True,
                            text=True)
    if status.returncode != 0 or status.stdout.strip():
        problems.append("uncommitted changes in " + ", ".join(FROZEN_FILES))
    gates = Path(repo_root) / "results" / "mnist" / "dev" / "gates.csv"
    passed = {row["victim"] for _, row in pd.read_csv(gates).iterrows() if row["passes"]} if gates.exists() else set()
    if passed != set(range(5)):
        problems.append("the quality gates are not met for every victim on dev")
    if (Path(repo_root) / "results" / "mnist" / "test").exists():
        problems.append("results/mnist/test/ exists: the final test runs only once")
    return problems


def write_results(split, measures, decisions, gates):
    """Write the CSV files and a README for one split."""
    out = RESULTS / split
    out.mkdir(parents=True, exist_ok=True)
    measures.to_csv(out / "measures.csv", index=False)
    decisions.to_csv(out / "decisions.csv", index=False)
    gates.to_csv(out / "gates.csv", index=False)
    count = {name: int((decisions[name] == "supported").sum()) for name in PREDICTIONS}
    overall = pd.DataFrame([{"prediction": name, "victims supporting": f"{n} of {len(decisions)}",
                             "holds (at least 4)": "yes" if n >= 4 else "no"} for name, n in count.items()])
    mean = measures.groupby("measure", sort=False)["mean"].agg(["mean", "min", "max"]).reset_index()
    label = "FINAL TEST on unseen test images" if split == "test" else "EXPLORATORY: dev images, seen while choosing settings"
    (out / "README.md").write_text(f"""# MNIST study, {split} images

_Generated by `experiments/mnist_study.py --split {split}`. {label}._

{overall.to_markdown(index=False)}

## Decision per victim

{decisions.to_markdown(index=False)}

## Quality gates

{gates.round(3).to_markdown(index=False)}

## All measures, mean over the {len(decisions)} victims

{mean.round(3).to_markdown(index=False)}
""")
    print(overall.to_string(index=False), "\n", decisions.to_string(index=False), "\n", gates.round(3).to_string(index=False))


def main():
    """Run the sweep, the dev study or the final test."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--split", choices=["dev", "test"])
    args = parser.parse_args()
    if args.split == "test" and final_test_problems():
        sys.exit("Refusing to run the final MNIST test: " + "; ".join(final_test_problems()))
    config = yaml.safe_load((REPO_ROOT / "configs" / "mnist.yaml").read_text())
    features_config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    if args.split == "test":
        (RESULTS / "test").mkdir(parents=True)  # from here on the guard refuses a second run, even if this one stops early
    victims, saes, unet, judge = load_models(config)
    if args.sweep:
        sweep(config, victims, unet, judge)
        return

    x, y = choose_images(args.split, config["images"][args.split], victims, judge, config["images"]["seed"])
    x_train, y_train = mnist.load_images("train")
    x_part, y_part = mnist.load_images(args.split)
    rows, decisions, gates = [], [], []
    for i, seed in enumerate(config["victim_seeds"]):
        with torch.no_grad():
            codes_train = saes[i].encode(collect(victims[i], x_train, LAYER))
            accuracy = (victims[i](x_part).argmax(dim=1) == y_part).float().mean().item()
        # On dev, eta is matched to the diffusion RMSE; the test uses the etas fixed on dev.
        eta = config["attack"]["eta"][i] if args.split == "test" else None
        measured, decided, eta = study_victim(seed, victims[i], saes[i], x, y, unet, judge, codes_train, y_train, eta,
                                              config, features_config)
        rows += measured
        decisions.append({"victim": seed, "eta": eta, **decided})
        gates.append(gate_rows(seed, accuracy, sae_lib.dead_fraction(codes_train), pd.DataFrame(measured)))
        print(f"victim {seed} done (eta {eta})", flush=True)
    write_results(args.split, pd.DataFrame(rows), pd.DataFrame(decisions), pd.DataFrame(gates))


if __name__ == "__main__":
    main()

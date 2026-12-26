"""Pre-flight check for `make confirmatory`: is everything it needs in place? Reads files only.

It touches no images (dev or holdout), trains nothing and changes nothing. It lists:
  - what still blocks the holdout (prereg.md DRAFT, uncommitted, or disagreeing with configs/prereg_choices.yaml),
  - missing inputs: SAE checkpoints, the 30 H4 victims, their superposition measures, the frozen dev FGSM eta,
  - a mismatch between the frozen eta in configs/features.yaml and the one the dev run saved.
It exits with 1 if anything is wrong, so a long holdout run does not stop halfway on a missing file.

    uv run python experiments/preflight.py      (or: make preflight)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from experiments.train_victims import victim_settings  # noqa: E402
from src import sae as sae_lib  # noqa: E402
from src import victims  # noqa: E402
from src.prereg import load_choices, prereg_problems  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent


def input_problems(repo_root=REPO_ROOT):
    """Missing or inconsistent inputs of the confirmatory scripts (an empty list means none).

    Args:
        repo_root: the repository folder (Path).

    Returns:
        list of str.
    """
    root = Path(repo_root)
    features = yaml.safe_load((root / "configs" / "features.yaml").read_text())
    victim_config = yaml.safe_load((root / "configs" / "victims.yaml").read_text())
    problems = []

    # attack_features.py needs one SAE per layer.
    sae = features["sae"]
    for layer in features["layers"]:
        path = sae_lib.checkpoint_path(layer, sae["k"], sae["multiplier"], sae["seed"])
        if not path.exists():
            problems.append(f"missing SAE checkpoint {path.name} (run `make sae`)")

    # A holdout FGSM run reuses the eta saved by the dev run; it must be the frozen one.
    saved_path = root / "results" / "attack_features" / "fgsm" / "settings.json"
    if not saved_path.exists():
        problems.append("missing results/attack_features/fgsm/settings.json (run the dev FGSM run first)")
    else:
        saved = json.loads(saved_path.read_text())
        if saved.get("split", "dev") != "dev" or saved.get("placeholder_not_an_attack"):
            problems.append("results/attack_features/fgsm/settings.json is not a dev-batch FGSM run")
        elif abs(saved["strength"] - features["fgsm"]["eta"]) > 1e-9:
            problems.append(f"dev FGSM eta {saved['strength']} differs from configs/features.yaml eta "
                            f"{features['fgsm']['eta']}")

    # h4_robustness.py needs the 30 victims and their superposition measure.
    names = [victims.victim_name(width, seed, l1)
             for width, l1 in victim_settings(victim_config) for seed in victim_config["seeds"]]
    missing = [name for name in names if not (victims.CHECKPOINT_DIR / f"{name}.pt").exists()]
    if missing:
        problems.append(f"{len(missing)} of {len(names)} H4 victim checkpoints missing, e.g. {missing[0]} "
                        f"(run `make victims`)")
    measures_path = root / "results" / "victims" / "superposition.csv"
    measure = load_choices(root)["h4_measure"]
    if not measures_path.exists():
        problems.append("missing results/victims/superposition.csv")
    else:
        table = pd.read_csv(measures_path)
        if measure not in table.columns:
            problems.append(f"h4_measure '{measure}' is not a column of results/victims/superposition.csv")
        absent = sorted(set(names) - set(table["name"]))
        if absent:
            problems.append(f"{len(absent)} victims have no superposition measure, e.g. {absent[0]}")
    return problems


def main():
    """Print every problem and exit with 1 if there is any."""
    blocking = prereg_problems()
    missing = input_problems()
    for problem in blocking:
        print(f"PREREG  {problem}")
    for problem in missing:
        print(f"INPUT   {problem}")
    if blocking or missing:
        sys.exit(f"Not ready: {len(blocking)} prereg and {len(missing)} input problems.")
    print("Ready: `make confirmatory` has every input it needs, and prereg.md is final and committed.")


if __name__ == "__main__":
    main()

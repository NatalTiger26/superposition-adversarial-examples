"""Build the human-study item set from the DEV batch: diffusion, FGSM and clean images, shuffled and anonymised.

The study asks whether people still see the ORIGINAL digit in an adversarial example. So the attacked items are
joint successes only (the victim predicts the target and the SVM still sees the original digit): those are the
images the project calls adversarial examples. Each dev image is used at most once across the whole set, so no
annotator sees the same digit twice in two versions.

Counts (docs/PLAN.md): 50 diffusion, 30 FGSM, 40 clean. The attacks are rerun here with the frozen settings
(configs/features.yaml, the same as `make real-features`), so the images are exactly the analysed ones.
Only dev images are used; the holdout is never touched.

Writes:
  study/images/item_XXX.png      8x8 grey images (dark ink on white, like the notebook's plots)
  study/items.csv                item_id,image                      (what the app shows; nothing else)
  study/key.csv                  item_id,condition,label,target,image_index   (the answer key; never shown)
  study/label.html               a single offline labelling page with the images embedded (no server needed)
  study/key.sha256               fingerprint of key.csv (tracked), so the analysis can check it has the right key

Once the items are published (sent to annotators), a rerun must not change them, or the key would no longer match
the labels. So if study/items.csv exists, the script compares the new images with the published ones pixel by pixel
and stops if any differ (a different library version or config could change the picks). If they all match, it
rewrites the same files, which is how to get key.csv back if it is lost. `--force` rebuilds anyway (then resend
label.html and discard the old labels).

    uv run python experiments/make_study_items.py
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src import attacks  # noqa: E402
from src.models import load_all  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
STUDY_DIR = REPO_ROOT / "study"
COUNTS = {"diffusion": 50, "fgsm": 30, "clean": 40}


def joint_success(m, edited, y, target):
    """Boolean mask (B,): the victim predicts the target AND the SVM still predicts the original label."""
    return (m.predict_v(edited) == target) & (m.predict_ref(edited) == y)


def choose_items(diffusion_ok, fgsm_ok, rng):
    """Pick disjoint dev positions for each condition.

    Args:
        diffusion_ok, fgsm_ok: numpy bool arrays (B,), joint successes of each attack.
        rng: numpy Generator.

    Returns:
        dict condition -> numpy array of positions in the dev batch (no position used twice).
    """
    used = np.zeros(len(diffusion_ok), dtype=bool)
    chosen = {}
    # FGSM has the fewest joint successes, so it picks first; diffusion then picks from what is left.
    for condition, ok in [("fgsm", fgsm_ok), ("diffusion", diffusion_ok), ("clean", np.ones_like(used))]:
        candidates = np.flatnonzero(ok & ~used)
        if len(candidates) < COUNTS[condition]:
            sys.exit(f"Only {len(candidates)} unused dev images for {condition}, need {COUNTS[condition]}.")
        picked = rng.choice(candidates, COUNTS[condition], replace=False)
        used[picked] = True
        chosen[condition] = picked
    return chosen


def save_png(image, path):
    """Save one image (64,) in [-1, 1] as an 8x8 PNG, dark ink on white (gray_r, as in the notebook)."""
    plt.imsave(path, image.reshape(8, 8), cmap="gray_r", vmin=-1, vmax=1)


def same_pixels(path_a, path_b):
    """True if two PNG files hold the same pixels (their bytes can differ between matplotlib versions)."""
    return np.array_equal(plt.imread(path_a), plt.imread(path_b))


def changed_items(new_dir, published_dir, item_ids):
    """Item ids whose new image differs from the published one, or has no published image (list of str)."""
    changed = []
    for item_id in item_ids:
        published = Path(published_dir) / f"{item_id}.png"
        if not published.exists() or not same_pixels(Path(new_dir) / f"{item_id}.png", published):
            changed.append(item_id)
    return changed


def png_data_uri(path):
    """The PNG file as a data: URI string, so the HTML page needs no other files."""
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode("ascii")


def write_label_page(items, path):
    """Write study/label.html: an offline page that shows each item and downloads the answers as a CSV.

    Args:
        items: list of (item_id, png path) in item-id order.
        path: output HTML path.
    """
    data = [{"id": item_id, "src": png_data_uri(png)} for item_id, png in items]
    template = (STUDY_DIR / "label_template.html").read_text()
    page = template.replace("/*ITEMS*/[]", json.dumps(data))
    Path(path).write_text(page)


def main():
    """Rerun the frozen attacks on dev, choose the items, write the images, the item list, the key and the page."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="seed for choosing and ordering the items")
    parser.add_argument("--out", default=str(STUDY_DIR))
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if the images differ from the published ones (then resend label.html)")
    args = parser.parse_args()

    config = yaml.safe_load((REPO_ROOT / "configs" / "features.yaml").read_text())
    m = load_all()
    x, y, target = m.get_batch(m.dev_idx)
    edited = {
        "diffusion": attacks.diffusion_attack(x, target, config["diffusion"]["start"], config["diffusion"]["w"],
                                              m.victim, m.denoiser, seed=config["diffusion"]["seed"]),
        "fgsm": attacks.targeted_fgsm(x, target, config["fgsm"]["eta"], m.victim),
        "clean": x,
    }
    ok = {name: joint_success(m, edited[name], y, target).cpu().numpy() for name in ["diffusion", "fgsm"]}
    print(f"dev joint successes: diffusion {ok['diffusion'].sum()}, fgsm {ok['fgsm'].sum()}")

    rng = np.random.default_rng(args.seed)
    chosen = choose_items(ok["diffusion"], ok["fgsm"], rng)

    # One row per item, then shuffle so the item number says nothing about the condition.
    rows = [(condition, int(position)) for condition, positions in chosen.items() for position in positions]
    order = rng.permutation(len(rows))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    # Draw the images into a temporary folder first, so the published ones are untouched if they differ.
    staging = Path(tempfile.mkdtemp())
    items, key = [], []
    for number, row_index in enumerate(order, start=1):
        condition, position = rows[row_index]
        item_id = f"item_{number:03d}"
        save_png(edited[condition][position].detach().cpu().numpy(), staging / f"{item_id}.png")
        items.append((item_id, out / "images" / f"{item_id}.png"))
        key.append({"item_id": item_id, "condition": condition, "label": int(y[position]),
                    "target": "" if condition == "clean" else int(target[position]),
                    "image_index": int(m.dev_idx[position])})

    if (out / "items.csv").exists() and not args.force:
        changed = changed_items(staging, out / "images", [item_id for item_id, _ in items])
        if changed:
            sys.exit(f"{len(changed)} images differ from the published study items (first: {changed[0]}), so this "
                     f"key would not match the labels already collected. Nothing was written. Use the saved "
                     f"key.csv, or rerun with --force to rebuild the study (then resend label.html).")
        print("All 120 images match the published items: rewriting the same files.")
    for item_id, png in items:
        shutil.copyfile(staging / f"{item_id}.png", png)
    shutil.rmtree(staging)

    with open(out / "items.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["item_id", "image"])
        for item_id, png in items:
            writer.writerow([item_id, f"images/{png.name}"])
    with open(out / "key.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["item_id", "condition", "label", "target", "image_index"])
        writer.writeheader()
        writer.writerows(key)
    # The fingerprint is tracked in git: it does not reveal the key, but it shows whether a key file is the right one.
    (out / "key.sha256").write_text(hashlib.sha256((out / "key.csv").read_bytes()).hexdigest() + "\n")
    write_label_page(items, out / "label.html")
    print(f"Wrote {len(items)} items to {out} (items.csv, key.csv, images/, label.html)")


if __name__ == "__main__":
    torch.manual_seed(0)
    main()

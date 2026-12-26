"""Human study: do people still see the original digit? Agreement (Fleiss' kappa) and accuracy per condition.

Inputs:
  study/labels/<annotator>.csv   written by study/app.py (item_id, label, ...)
  study/key.csv                  the answer key, never shown to annotators:
                                 item_id, condition (clean / fgsm / diffusion), label, target
                                 (target is empty for clean images)

For each condition, over items: the fraction of answers that give the original label
(human accuracy), the fraction that give the attack's target, and the fraction "unclear",
each with a 95% bootstrap interval (resampling items). Fleiss' kappa over all 11 answer
categories (0 to 9 and unclear), overall and per condition. Items may have different
numbers of raters; kappa uses the usual extension for that (per-item agreement averaged
over items with at least two answers).

    uv run python experiments/human_study.py
Writes results/study/{per_item.csv, summary.csv, README.md}.
"""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
CATEGORIES = [str(d) for d in range(10)] + ["unclear"]


def load_labels(labels_dir):
    """Every annotator's answers in one table (columns annotator, item_id, label), all as strings."""
    files = sorted(Path(labels_dir).glob("*.csv"))
    if not files:
        sys.exit(f"No label files in {labels_dir}.")
    table = pd.concat([pd.read_csv(path, dtype=str) for path in files], ignore_index=True)
    # If someone labelled an item twice (for example after a crash), keep their last answer.
    return table.drop_duplicates(["annotator", "item_id"], keep="last")[["annotator", "item_id", "label"]]


def fleiss_kappa(counts):
    """Fleiss' kappa from a count table, allowing a different number of raters per item.

    Args:
        counts: array (items, categories): how many raters chose each category for each item.
            Items with fewer than two ratings are ignored.

    Returns:
        float (1 = perfect agreement, 0 = chance level), or nan if no item has two ratings.
    """
    counts = np.asarray(counts, dtype=float)
    n = counts.sum(axis=1)
    counts, n = counts[n >= 2], n[n >= 2]
    if len(counts) == 0:
        return float("nan")
    agreement = ((counts ** 2).sum(axis=1) - n) / (n * (n - 1))  # per item: share of rater pairs that agree
    p_category = counts.sum(axis=0) / counts.sum()
    expected = (p_category ** 2).sum()
    if expected == 1:
        return float("nan")  # everyone always gave the same answer: kappa is undefined
    return float((agreement.mean() - expected) / (1 - expected))


def per_item(labels, key):
    """One row per item: its answers counted per category, and the answer shares that matter.

    Returns:
        DataFrame with item_id, condition, n_answers, accuracy, target_rate, unclear_rate and one count column
        per category.
    """
    merged = labels.merge(key, on="item_id", suffixes=("", "_true"))
    rows = []
    for item_id, group in merged.groupby("item_id"):
        first = group.iloc[0]
        answers = group["label"]
        row = {"item_id": item_id, "condition": first["condition"], "n_answers": len(answers),
               "accuracy": (answers == first["label_true"]).mean(),
               "target_rate": (answers == first["target"]).mean() if isinstance(first["target"], str) else np.nan,
               "unclear_rate": (answers == "unclear").mean()}
        row.update({f"count_{c}": int((answers == c).sum()) for c in CATEGORIES})
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(items):
    """Per condition (and overall): mean rates with bootstrap intervals over items, and Fleiss' kappa."""
    count_columns = [f"count_{c}" for c in CATEGORIES]
    rows = []
    groups = list(items.groupby("condition")) + [("all", items)]
    for condition, group in groups:
        row = {"condition": condition, "n_items": len(group), "n_answers": int(group["n_answers"].sum()),
               "fleiss_kappa": fleiss_kappa(group[count_columns].to_numpy())}
        for rate in ["accuracy", "target_rate", "unclear_rate"]:
            values = group[rate].dropna().to_numpy()
            low, high = metrics.bootstrap_ci(values)
            row.update({rate: values.mean() if len(values) else np.nan, f"{rate}_low": low, f"{rate}_high": high})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    """Read the labels and the key, then write the per-item table, the summary and a README."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", default=str(REPO_ROOT / "study" / "labels"))
    parser.add_argument("--key", default=str(REPO_ROOT / "study" / "key.csv"))
    parser.add_argument("--out", default=str(REPO_ROOT / "results" / "study"))
    args = parser.parse_args()
    if not Path(args.key).exists():
        sys.exit(f"Missing the answer key {args.key} (item_id, condition, label, target).")
    fingerprint = Path(args.key).with_name("key.sha256")
    if fingerprint.exists():
        # The tracked fingerprint was written with the published items: a mismatch means a different key.
        if hashlib.sha256(Path(args.key).read_bytes()).hexdigest() != fingerprint.read_text().strip():
            sys.exit(f"{args.key} does not match {fingerprint.name}: it is not the key of the published items.")
    key = pd.read_csv(args.key, dtype=str)
    labels = load_labels(args.labels)
    items = per_item(labels, key)
    summary = summarise(items)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items.to_csv(out / "per_item.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "README.md").write_text(f"""# Human study

_Generated by `experiments/human_study.py` from {labels['annotator'].nunique()} annotators and {len(labels)} answers._

`accuracy` = share of answers giving the original digit, `target_rate` = share giving the attack's target,
`unclear_rate` = share answering "unclear" (means over items, 95% bootstrap intervals over items). Fleiss' kappa
over the 11 answer categories (items with at least two answers).

{summary.round(3).to_markdown(index=False)}
""")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""The labelling app's file logic (no gradio needed): loading, per-annotator order, resuming, appending."""

import csv

import numpy as np

import pytest

from study import app


def write_items(path, n):
    """Write an items.csv with n rows (images need not exist for these tests)."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["item_id", "image"])
        for i in range(n):
            writer.writerow([f"item_{i:03d}", f"images/item_{i:03d}.png"])


def test_empty_item_set_is_allowed(tmp_path):
    write_items(tmp_path / "items.csv", 0)
    assert app.load_items(tmp_path / "items.csv") == []


def test_tracked_item_set_has_120_items_with_images():
    items = app.load_items(app.ITEMS_PATH)
    assert len(items) == 120
    assert all(item["image"].exists() for item in items)


def test_study_items_are_disjoint_and_counted():
    import numpy as np
    from experiments import make_study_items
    rng = np.random.default_rng(0)
    diffusion_ok = rng.random(200) < 0.55
    fgsm_ok = rng.random(200) < 0.52
    chosen = make_study_items.choose_items(diffusion_ok, fgsm_ok, rng)
    assert {name: len(p) for name, p in chosen.items()} == make_study_items.COUNTS
    everything = np.concatenate(list(chosen.values()))
    assert len(set(everything)) == len(everything)  # no dev image used twice
    assert diffusion_ok[chosen["diffusion"]].all() and fgsm_ok[chosen["fgsm"]].all()


def test_queue_is_a_fixed_shuffle_per_annotator(tmp_path):
    write_items(tmp_path / "items.csv", 20)
    items = app.load_items(tmp_path / "items.csv")
    assert items[0]["image"] == tmp_path / "images" / "item_000.png"
    first = [item["item_id"] for item in app.annotator_queue(items, "ana", tmp_path / "labels")]
    again = [item["item_id"] for item in app.annotator_queue(items, "ana", tmp_path / "labels")]
    other = [item["item_id"] for item in app.annotator_queue(items, "ben", tmp_path / "labels")]
    assert first == again  # same name, same order (restarts are safe)
    assert sorted(first) == sorted(item["item_id"] for item in items)  # every item exactly once
    assert first != other  # different annotators see different orders


def test_labels_are_appended_and_skipped_on_resume(tmp_path):
    write_items(tmp_path / "items.csv", 5)
    items = app.load_items(tmp_path / "items.csv")
    labels = tmp_path / "labels"
    queue = app.annotator_queue(items, "ana", labels)
    app.append_label("ana", queue[0]["item_id"], "3", 1.234, labels)
    app.append_label("ana", queue[1]["item_id"], "unclear", 2.0, labels)
    with open(labels / "ana.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["label"] for row in rows] == ["3", "unclear"]
    assert list(rows[0].keys()) == app.LABEL_COLUMNS
    remaining = app.annotator_queue(items, "ana", labels)
    assert [item["item_id"] for item in remaining] == [item["item_id"] for item in queue[2:]]
    with pytest.raises(ValueError):
        app.append_label("ana", "item_000", "eleven", 1.0, labels)


def test_clean_name():
    assert app.clean_name("  Ana María-1 ") == "AnaMaría-1"
    assert app.clean_name("../../etc") == "etc"


def test_changed_study_images_are_detected(tmp_path):
    # A rebuild must notice if any image differs from the published one (the key would no longer match).
    from experiments import make_study_items
    image = np.linspace(-1, 1, 64)
    for folder in ["new", "published"]:
        (tmp_path / folder).mkdir()
        make_study_items.save_png(image, tmp_path / folder / "item_001.png")
        make_study_items.save_png(image, tmp_path / folder / "item_002.png")
    assert make_study_items.changed_items(tmp_path / "new", tmp_path / "published", ["item_001", "item_002"]) == []
    make_study_items.save_png(-image, tmp_path / "new" / "item_002.png")
    changed = make_study_items.changed_items(tmp_path / "new", tmp_path / "published", ["item_001", "item_002", "item_003"])
    assert changed == ["item_002", "item_003"]

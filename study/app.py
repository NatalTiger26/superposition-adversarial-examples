"""Stretch S3: a blind labelling app for the human study (skeleton).

Annotators see one 8x8 digit at a time, enlarged, and click the digit they see
(0 to 9) or "unclear". They are never told whether an image is clean, an FGSM
example or a diffusion example: `study/items.csv` holds only an item id and an
image path. The answer key (condition, original label, target) belongs in a
separate file that this app never reads.

Each annotator gets their own shuffled order (seeded by their name, so a
restart gives the same order) and skips items they have already labelled.
Every click is appended at once to `study/labels/<annotator>.csv`, so closing
the browser loses nothing. `study/labels/` is gitignored.

The item set is EMPTY until the real attacks exist. To fill it: save each image
as an 8x8 PNG under `study/images/` and add one row `item_id,image` per image to
`study/items.csv` (see study/README.md).

Run:  uv sync --group study, then  uv run --group study python study/app.py
"""

import csv
import os
import random
import sys
import time
import zlib
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
ITEMS_PATH = STUDY_DIR / "items.csv"
LABELS_DIR = STUDY_DIR / "labels"
CHOICES = [str(d) for d in range(10)] + ["unclear"]
LABEL_COLUMNS = ["time", "annotator", "item_id", "label", "seconds"]


def load_items(path=ITEMS_PATH):
    """Read the item list.

    Args:
        path: CSV with columns item_id and image (image path relative to the CSV's folder).

    Returns:
        list of dicts with keys item_id (str) and image (absolute Path). Empty if the file has no rows.
    """
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    return [{"item_id": row["item_id"], "image": Path(path).parent / row["image"]} for row in rows]


def labelled_ids(annotator, labels_dir=LABELS_DIR):
    """Item ids this annotator has already labelled (a set of str). Empty if they have no file yet."""
    path = Path(labels_dir) / f"{annotator}.csv"
    if not path.exists():
        return set()
    with open(path, newline="") as file:
        return {row["item_id"] for row in csv.DictReader(file)}


def annotator_queue(items, annotator, labels_dir=LABELS_DIR):
    """The items left for one annotator, in their own fixed shuffled order.

    The seed is a checksum of the name (Python's hash() of a string changes between
    runs, so it would not give the same order after a restart).

    Args:
        items: list from `load_items`. annotator: name (str).

    Returns:
        list of item dicts not yet labelled by this annotator.
    """
    order = list(items)
    random.Random(zlib.crc32(annotator.encode("utf-8"))).shuffle(order)
    done = labelled_ids(annotator, labels_dir)
    return [item for item in order if item["item_id"] not in done]


def append_label(annotator, item_id, label, seconds, labels_dir=LABELS_DIR):
    """Append one label to study/labels/<annotator>.csv, writing the header for a new file.

    Args:
        annotator: name (str). item_id: str. label: one of CHOICES. seconds: time spent on the item (float).
    """
    if label not in CHOICES:
        raise ValueError(f"label must be one of {CHOICES}, got {label!r}")
    Path(labels_dir).mkdir(parents=True, exist_ok=True)
    path = Path(labels_dir) / f"{annotator}.csv"
    is_new = not path.exists()
    with open(path, "a", newline="") as file:
        writer = csv.writer(file)
        if is_new:
            writer.writerow(LABEL_COLUMNS)
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), annotator, item_id, label, round(seconds, 2)])


def clean_name(text):
    """Annotator name safe for a file name: letters, digits, '-' and '_' only (str, may be empty)."""
    return "".join(ch for ch in text.strip() if ch.isalnum() or ch in "-_")


def enlarged_image(path, scale=28):
    """Load an 8x8 PNG and enlarge it with square pixels, so the digit is not blurred.

    Args:
        path: image file. scale: pixels per original pixel.

    Returns:
        uint8 numpy array (8 * scale, 8 * scale, channels).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    image = plt.imread(path)  # floats in [0, 1], shape (8, 8, channels)
    image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
    return (image * 255).astype(np.uint8)


def build_app(items_path=ITEMS_PATH, labels_dir=LABELS_DIR):
    """Build the Gradio interface (not launched).

    Args:
        items_path: the item CSV. labels_dir: folder for the label files.

    Returns:
        a gradio Blocks app.
    """
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")  # no usage data sent anywhere
    import gradio as gr

    items = load_items(items_path)

    def show(state):
        """Outputs for the current item in `state`: (image or None, progress text, state)."""
        if not state["queue"]:
            message = "No items yet." if not items else "All done, thank you!"
            return None, message, state
        state["shown_at"] = time.time()
        done = len(items) - len(state["queue"])
        return enlarged_image(state["queue"][0]["image"]), f"Item {done + 1} of {len(items)}", state

    def start(name, state):
        """Set the annotator and load their queue."""
        annotator = clean_name(name)
        if not annotator:
            return None, "Please type your name first (letters and digits).", state
        state = {"annotator": annotator, "queue": annotator_queue(items, annotator, labels_dir), "shown_at": 0.0}
        return show(state)

    def record(label, state):
        """Save the label for the current item, then show the next one."""
        if not state or not state.get("queue"):
            return show(state) if state else (None, "Please type your name and press Start.", state)
        item = state["queue"].pop(0)
        append_label(state["annotator"], item["item_id"], label, time.time() - state["shown_at"], labels_dir)
        return show(state)

    with gr.Blocks(title="Digit labelling") as app:
        gr.Markdown("## Which digit is this?\nType your name and press Start. Click the digit you see, "
                    "or **unclear** if you cannot tell. There are no right or wrong answers: go with your "
                    "first impression.")
        state = gr.State(None)
        with gr.Row():
            name = gr.Textbox(label="Your name", scale=3)
            start_button = gr.Button("Start", scale=1)
        progress = gr.Markdown("")
        image = gr.Image(label="Digit", show_label=False, interactive=False, height=240, width=240)
        with gr.Row():
            buttons = [gr.Button(choice, min_width=40) for choice in CHOICES]
        start_button.click(start, inputs=[name, state], outputs=[image, progress, state])
        for button, choice in zip(buttons, CHOICES):
            # choice=choice fixes each button's own label (a plain lambda would see only the last one).
            button.click(lambda s, choice=choice: record(choice, s), inputs=[state], outputs=[image, progress, state])
    return app


def main():
    """Launch the app on this computer only (http://127.0.0.1:7860)."""
    if not ITEMS_PATH.exists():
        sys.exit(f"Missing {ITEMS_PATH}. See study/README.md.")
    build_app().launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()

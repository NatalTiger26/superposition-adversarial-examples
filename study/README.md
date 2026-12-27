# Human study: blind labelling

Annotators see one 8×8 digit at a time and record the digit they see (0 to 9) or "unclear". The question: do
people still see the **original** digit in an adversarial example (where the victim sees the target)?

## The item set (built, dev images only)

`uv run python experiments/make_study_items.py` reruns the frozen attacks on the dev batch and picks
**50 diffusion and 30 FGSM joint successes and 40 clean images**, each from a different dev image, in a random order
with neutral ids (`item_001` ...). It never uses the holdout.

| File | What | Tracked? |
|---|---|---|
| `items.csv` | `item_id,image`: one row per image shown. Nothing else, so the app cannot leak the condition | yes |
| `images/` | the 8×8 PNGs named in `items.csv` | yes |
| `label.html` | **one offline page with all 120 images embedded**: send this file to annotators | yes |
| `label_template.html` | the page before the images are filled in | yes |
| `key.csv` | `item_id,condition,label,target,image_index`: the answer key. Never show it to an annotator | yes, since labelling closed (27 Dec). If lost, rerunning the script recreates it only if all images come out identical (`key.sha256`, tracked, checks it) |
| `labels/<annotator>.csv` | `time,annotator,item_id,label,seconds` | no (classmates' answers stay local) |

## Collecting labels: the easy way (no server)

Send `study/label.html` to each annotator (email, chat, USB). They open it in any browser, type their name, label,
and press **Download my answers**, which saves `<name>.csv`. Progress survives a reload (it is kept in their browser).
Put each returned file in `study/labels/`, then run `make study-analysis` (Fleiss' κ, accuracy, target rate per
condition, with bootstrap intervals over items).

## Running

```bash
uv sync --group study            # installs gradio (only needed for the study)
uv run --group study python study/app.py
```

The app listens on this computer only (127.0.0.1). To collect labels from other people, either run it on a
shared machine or temporarily use `launch(share=True)`, and tell annotators what is recorded (their name, their
answers and the time per item). Gradio's usage analytics are switched off in `build_app`.

Both ways write the same CSV columns, so `make study-analysis` reads either.

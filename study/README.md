# Human study: blind labelling (skeleton)

`study/app.py` shows annotators one 8×8 digit at a time and records the digit they see (0 to 9) or "unclear".
It is a skeleton. **The item set is empty until the real attacks exist.**

## Files

| File | What | Tracked? |
|---|---|---|
| `items.csv` | `item_id,image`: one row per image shown. Nothing else, so the app cannot leak the condition | yes |
| `images/` | the 8×8 PNGs named in `items.csv` | your choice |
| `key.csv` (to create) | `item_id,condition,original_label,target`: the answer key. The app never reads it. Do not show it to annotators | yes, after the study |
| `labels/<annotator>.csv` | `time,annotator,item_id,label,seconds`, appended on every click | no (gitignored: classmates' answers stay local) |

## Filling the item set (after the real attacks exist)

Plan in `docs/PLAN.md`: about 50 diffusion, 30 FGSM and 40 clean dev images. For each image, save it with
`plt.imsave(path, image.reshape(8, 8).numpy(), cmap="gray_r", vmin=-1, vmax=1)` and give it a neutral id such as
`item_017`, so the id does not reveal the condition. Write `items.csv` and `key.csv` from the same loop.
Draw the item ids in a random order so that the condition cannot be guessed from the number.

## Running

```bash
uv sync --group study            # installs gradio (only needed for the study)
uv run --group study python study/app.py
```

The app listens on this computer only (127.0.0.1). To collect labels from other people, either run it on a
shared machine or temporarily use `launch(share=True)`, and tell annotators what is recorded (their name, their
answers and the time per item). Gradio's usage analytics are switched off in `build_app`.

Agreement (Fleiss' κ) and the accuracy of annotators against the original labels are computed after the study
from `labels/` and `key.csv`. That analysis is not written yet.

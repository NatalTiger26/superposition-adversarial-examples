# Review checklist for the first overnight run

How Ajay (and Sarthak) check the work Claude Code did on the night of 22 to 23 Dec, before relying on it.
Tick each box. If anything fails, note it in `docs/MORNING_REPORT.md` and fix it before the holdout run.

## 1. Set up and run the tests (5 min)

```bash
git switch main && git pull
uv sync
uv run pytest -q
```

- [ ] Expected (27 Dec): about 104 passed and 3 skipped. On a fresh clone about 10 are skipped, because they need checkpoints
      from `make sae`, `make victims` and `make cnn`.

## 2. Check the hard rules (5 min)

| Check | Command | Expected |
|---|---|---|
| Notebook exercises implemented and disclosed | `grep -n "raise NotImplementedError" src/attacks.py` | no lines; `docs/AI_USE.md` lists them as AI-written |
| Notebook exercises filled in | open `notebook/project_notebook.ipynb`, cells 13, 20, 32 | implemented by Claude Code on 24 Dec, same logic as `src/attacks.py` |
| Every commit is by one of you | `git log --format='%an <%ae>' \| sort \| uniq -c` | only Ajay and Sarthak |
| No AI trailers | `git log --format=%B \| grep -ciE 'co-authored\|claude'` | `0` |
| `reference/` not committed | `git ls-files reference \| wc -l` | `0` |
| Holdout guarded | `grep -rn require_final_prereg experiments` | called in `attack_features.py`, `h4_robustness.py` and `h5_fresh.py` before any holdout or fresh-seed work |

- [ ] All six pass.

## 3. Reproduce the numbers (10 min, optional but recommended)

```bash
make reproduce     # uv sync --all-groups, every experiment, then the tests
git status         # expected: nothing changed
```

- [ ] Every committed file in `results/` comes out identical (an empty `git status`).

## 4. Look at the results (20 min)

Compare each with the headline numbers in the Summary of `docs/MORNING_REPORT.md`.

- [ ] `results/toy/README.md` and `figures/vulnerability_vs_superposition.png`: vulnerability rises about 24x with sparsity (0.012 to 0.297), Spearman 0.98.
- [ ] `results/sae/README.md`, `figures/sae_sweep.png`, `figures/feature_contact_sheet_h2.png`: default h2 SAE explains 0.954 of the variance, 13% dead features, accuracy drop 0.3 points when spliced in.
- [ ] `results/victims/README.md` and `figures/superposition_vs_width.png`: the raw score falls with width but rises against a random baseline. This is the H4 decision in section 6.
- [ ] `results/cnn/README.md`: CNN dev accuracy 0.995 to 1.000, conv SAE explains 0.909 of the dev variance.
- [ ] `results/attack_features/placeholder/`: **placeholder only, not findings.** It just proves the pipeline runs.
- [ ] Real dev results (24 to 26 Dec): `docs/DEV_RESULTS.md` (H1 to H5 on dev, with caveats), `results/figures/dev/`,
      `results/cnn/attack_features/README.md` (CNN), `results/robustness/README.md` (seeds), `results/manifold/README.md`.

## 5. Read the code you will be asked about (1 to 2 hours)

- [ ] `docs/CODE_WALKTHROUGH.md`, especially `src/sae.py`, `src/metrics.py` and `experiments/attack_features.py`. Each function has likely examiner questions.
- [ ] Open the source next to it. You should be able to explain every line.
- [ ] Fill in the "Reviewed by" column in `docs/AI_USE.md` for each file you have read.

## 6. Try the two stretch tools (10 min)

- [ ] `make site`, then open `site/index.html`: the SAE feature browser, with an "attack explorer" view (dev images).
- [ ] Open `study/label.html` in a browser and label a few items: this single file is what annotators get
      (see `study/README.md`). `make study` is the Gradio version.

## 7. Decisions only you can make

These are in `prereg.md` under "Choices" (7 items, all settled by Ajay on 27 Dec). The most
important one is the **superposition measure for H4**, now reported as exploratory. Read the "What was seen before this file was final" section,
change anything you disagree with, remove the DRAFT lines and commit before any holdout run. Also confirm the frozen
attack and defense settings (`docs/FROZEN_SETTINGS.md`).

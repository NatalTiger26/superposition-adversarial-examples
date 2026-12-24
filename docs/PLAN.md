# Plan (re-baselined Thu 24 Dec 2026, midday)

The original plan in `docs/project-guide.html` started on Mon 21. The first re-baseline (Wed 23) started from the first overnight run. This version starts from Thu 24 midday: the overnight branch is merged, but Wednesday's notebook work has not started. The holdout day (Sat 26), feature freeze (Sun 27) and submission (Tue 29) stay fixed. The slack comes from the prereg deadline, which moves from Thu 24 to **Fri 25 noon**.

**Live status:** `status/index.html` (built from `status/status.yaml` with `make status`). This file explains the plan; the status page shows where things stand right now.

Owners: **A** = Ajay, **S** = Sarthak, **CC** = Claude Code. Everything CC writes must be read and understood by A and S before the presentation.

## Done (first overnight run, 22 to 23 Dec)

Every core task T0.1 to T6.6 and stretch tasks S1 to S3 in `docs/OVERNIGHT_TASKS.md`:
- Notebook models reproduced exactly, the toy model (Layer 1), SAEs on h1 and h2, 30 retrained victims with superposition measures, and the attack-features pipeline (tested with a placeholder only).
- CNN victim with conv SAE, feature browser, labelling-app skeleton.
- Tests, `CODE_WALKTHROUGH.md`, `AI_USE.md`, the morning report.

How to check it: `docs/REVIEW_CHECKLIST.md`.

## Thu 24 Dec (today)

- **A** (this is Wednesday's list, moved; in this order)
  1. Work through `docs/REVIEW_CHECKLIST.md` sections 1 to 4 (about 40 min).
  2. **Write the three graded notebook functions yourself:** `targeted_fgsm` (cell 13), `attack_predictor` (cell 20), `defense_predictor` (cell 32).
  3. Run notebook Tasks 1 to 5 on the dev batch and write the answers (cells 18, 23, 28, and the Task 5 cells). Choose the frozen attack settings (cell 29) and defense settings (cell 36). **Stop before section 6 (cell 38): it runs on the holdout.**
  4. Copy the three functions into `src/attacks.py` (keep the extra network argument in each signature). Then run `uv run pytest -q`: the stub tests become the notebook's own sanity checks.
  5. Put the frozen settings into `configs/features.yaml` (`fgsm.eta`, `diffusion.start`, `diffusion.w`). Then run `make real-features`.
  6. **Evening checkpoint:** SAE fidelity on attacked activations (`results/attack_features/*/`), with a bar of 0.85 variance explained. If it fails, switch to raw-neuron metrics.
- **S**
  1. Clone, `uv sync`, then `make reproduce` (about 10 min, 61 tests should pass), `make cnn`, `make site`.
  2. Write the three TODO functions yourself and compare them with Ajay's.
  3. **Recruit 3 to 5 annotators for 25 to 27 Dec (urgent).**
  4. Labelling app: plan the hosting and the item set (about 50 diffusion, 30 FGSM, 40 clean). See `study/README.md`.

## Fri 25 Dec

- **Noon: prereg final.** A settles the seven open choices in `prereg.md` (the H4 superposition measure first), commits the final version and pushes. Nothing touches the holdout before this commit.
- **Noon checkpoint:** MNIST upgrade go/no-go. (It is likely a no-go given the slip: the CNN on digits is the scale-up.)
- **A**
  - L2 dev metrics with the real attacks (breadth, selectivity, interference at matched RMSE). H3 causal ablation on dev.
  - H4: run both attacks on all 30 victims (dev). H5: adversarial training with your own FGSM (`make adv-train`).
- **S**
  - After the prereg commit: generate the notebook's 24-image audit (cell 40, holdout) without looking at the results, and label it blind.
  - Build the labelling item set from the frozen attacks and send the link to the annotators.
  - Run both attacks on the CNN (dev).
- **CC (optional):** H4 regression script, paired FGSM-vs-diffusion analysis, Fleiss' κ script, attack results in the feature browser. All of these need A's functions first.

## Sat 26 Dec

- **A:** confirmatory holdout runs for H1 to H5, exactly as pre-registered. H4 interaction test.
- **S:** CNN replication of H1 to H3 (dev, then holdout). Feature page.

## Sun 27 Dec (feature freeze at noon)

- **A:** bootstrap CIs, final figures, report draft.
- **S:** close the human study (Fleiss' κ), README, `make reproduce` from a fresh clone, assemble the submission notebook.

## Mon 28 Dec

Report, slides, and a joint line-by-line code walkthrough with mock questions. Make the repo public only after the presentation.

## Tue 29 Dec

Final `make reproduce`. Submit the notebook and repo link on Moodle or GitHub.

## Checkpoints and fallbacks

| When | Check | If it fails |
|---|---|---|
| Thu 24, evening | SAE quality on attacked activations (at least 0.85 variance explained) | Raw-neuron metrics |
| Fri 25, noon | Prereg committed | No holdout run until it is. Push the holdout to Sat evening at the latest |
| Fri 25, noon | MNIST UNet trained and core on schedule | Skip MNIST. CNN on digits is the scale-up |
| Sat 26 | At least 3 annotators active | 24-image audit plus partial labels, reported honestly |
| Sun 27, noon | Feature freeze | Unfinished items go to "future work" |

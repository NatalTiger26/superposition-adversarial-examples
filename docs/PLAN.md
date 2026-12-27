# Plan (re-baselined Sun 27 Dec 2026, morning)

## Sun 27 to Tue 29 (current)

**Update, Sun afternoon:** the prereg is on GitHub, the holdout has been run once, and its numbers are in the report draft. Still open: the
notebook (cells 38 to 45 and the written answers), the blind check, rewriting the report, and reading the code. No new experiments.

- **Sun 27, A (in order):** read and commit `prereg.md` as final; `make confirmatory`, then
  `uv run python experiments/report_figures.py --split holdout`; run notebook cells 38 to 44; start the written answers.
- **Sun 27, S:** the 24-image blind check (notebook cells 40 to 42) once the prereg is final, without opening
  `results/confirmatory/*/per_image.csv` first; rewrite report section 3.5.
- **Mon 28:** finish the written answers; rewrite the report; add the notebook's holdout numbers to slide 3;
  rehearse with `docs/REHEARSAL.md`.
- **Tue 29:** `docs/SUBMISSION_CHECKLIST.md`, then submit.

---

# Earlier plan (re-baselined Sat 26 Dec 2026, morning)

## Sat 26 to Tue 29 (superseded)

The prereg slipped past Fri noon, so the holdout moves to Sat afternoon. Feature freeze (Sun 27 noon) and submission
(Tue 29) stay fixed. **MNIST: no-go** (it would need a network download, CLAUDE.md rule 10, and the CNN on digits
already serves as the scale-up). Overnight 25 to 26 Dec, CC did the study items, CNN replication, figures, drafts
and a proposed prereg (`docs/MORNING_REPORT.md`).

- **Sat 26, A (in order):**
  1. Read `docs/MORNING_REPORT.md` (10 min).
  2. Review `prereg.md`: every choice has a **Proposed** answer and there is a "What was seen before this file was
     final" section. Change what you disagree with, delete the DRAFT lines, commit and push.
  3. `make confirmatory` (H1-H3 and H4 on the holdout, H5 on fresh seeds; a few minutes), then
     `uv run python experiments/report_figures.py --split holdout`. Commit the results.
  4. Notebook: confirm the frozen settings (cells 30, 37), run cells 38 to 44 (holdout), write the answers
     (`docs/NOTEBOOK_ANSWER_NOTES.md` has the facts).
- **Sat 26, S:** send `study/label.html` to 3 to 5 annotators today; read `experiments/cnn_attack_features.py`
  and `src/attacks.py`; after the prereg commit, the 24-image blind audit (notebook cell 40).
- **Sun 27 (freeze at noon):** A fills the `[HOLDOUT]` slots in `docs/REPORT_DRAFT.md` and rewrites it in his own
  words; S closes the human study (`make study-analysis`) and runs `make reproduce` from a fresh clone.
- **Mon 28:** slides from `docs/PRESENTATION.md`, joint line-by-line walkthrough with the mock questions there.
- **Tue 29:** final `make reproduce`, submit.

---

# Earlier plan (re-baselined Thu 24 Dec 2026, midday)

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
  2. ~~Write the three notebook functions~~ **Done by CC (24 Dec, at A's request, disclosed in `docs/AI_USE.md`).** Read them: `src/attacks.py` and notebook cells 13, 20, 32.
  3. Run notebook Tasks 1 to 5 on the dev batch and write the answers (cells 18, 23, 28, and the Task 5 cells). Choose the frozen attack settings (cell 29) and defense settings (cell 36). **Stop before section 6 (cell 38): it runs on the holdout.**
  4. ~~Copy the functions into `src/attacks.py`~~ Done by CC. The tests now run the notebook's own sanity checks.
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

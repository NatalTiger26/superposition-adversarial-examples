# Plan (re-baselined Wed 23 Dec 2026)

The original plan in `docs/project-guide.html` started on Mon 21. This version starts from the first overnight run (night of Tue 22 to Wed 23), which builds the infrastructure that Mon to Wed had scheduled.

Owners: **A** = Ajay, **S** = Sarthak, **CC** = Claude Code (unattended runs). Everything CC writes must be read and understood by A and S before the presentation.

## Wed 23 Dec

- **A (morning)**
  - Read `docs/MORNING_REPORT.md`, then review and merge the overnight branch.
  - **Write the three graded notebook functions yourself:** `targeted_fgsm`, `attack_predictor`, `defense_predictor`. Run the notebook Tasks 1 to 5 on the dev batch.
  - Copy your three functions into `src/attacks.py`, replacing the stubs. Run `experiments/attack_features.py --attack fgsm` and `--attack diffusion` on the dev batch.
- **A (afternoon)**
  - Read `docs/CODE_WALKTHROUGH.md` for `src/sae.py` and `src/metrics.py`.
  - **Evening checkpoint:** is the SAE good enough? If not, switch to raw-neuron metrics.
- **S**
  - Clone the repo. Blind-label the notebook's 24-image audit before seeing any results.
  - Read the notebook and write the three TODO functions yourself, then compare with Ajay's.
  - CNN victim on the 8×8 digits (if CC's stretch task S1 didn't finish it).
  - **Recruit 3 to 5 annotators for 25 to 27 Dec.**
- **CC (optional second overnight run):** tasks A sets after reviewing the first run.

## Thu 24 Dec

- **A**
  - Finalise and commit `prereg.md` **before** any holdout run.
  - L2 dev metrics with the real attacks: breadth, selectivity, interference at matched RMSE.
  - Feature visualisations.
- **S**
  - Gradio labelling app and annotation set (about 50 diffusion, 30 FGSM, 40 clean).
  - Conv SAE on the CNN victim.

## Fri 25 Dec

- **Noon checkpoint:** MNIST upgrade go/no-go.
- **A**
  - H3 causal ablation.
  - H4 victims (width sweep, L1). H5 adversarial training, using your own FGSM.
- **S**
  - Send the labelling link in the morning.
  - Run both attacks against every victim. CNN dev analysis.

## Sat 26 Dec

- **A:** confirmatory holdout runs for H1 to H5 exactly as pre-registered. H4 interaction test.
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
| Wed 23, evening | SAE quality | Raw-neuron metrics |
| Fri 25, noon | MNIST UNet trained and core on schedule | Skip MNIST. CNN on digits is the scale-up |
| Sat 26 | At least 3 annotators active | 24-image audit plus partial labels, reported honestly |
| Sun 27, noon | Feature freeze | Unfinished items go to "future work" |

# Morning report

Written by Claude Code during unattended runs. Newest run at the top.

## Why H1 reverses on MNIST: 27 Dec 2026, from 17:12

_Written by Claude Code. Local branch `feature/h1-reversal-2026-12-27`, not pushed. Dev images only; the digits holdout and the MNIST test images were not used._

- **Question.** MNIST uses much stronger diffusion guidance than the digits (w = 64 against 8). Is that why FGSM switches fewer features there?
- **Answer: partly.** Only w was changed, with FGSM's pixel change matched each time (`experiments/guidance_strength.py`, `make guidance`, 10 min). The reading rule was written before the run.

| H1 difference (FGSM − diffusion) | w = 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 8×8 digits, 10 victims | +1.42 | +1.47 | +1.35 | +1.15 | +0.90 |
| MNIST, 5 victims | not run | −0.05 | −0.05 | −0.28 | −1.03 |

- H1 on the digits does not depend on our guidance setting. On MNIST something other than guidance removes it; we have not separated the data, network, denoiser and start step.
- Counting all images instead of those both attacks hit, MNIST at w = 8 gives +0.99, so there the sign does follow the guidance.
- The w = 64 values equal the committed M1 values, so the new script measures the same thing.
- **Also changed:** the report has an abstract; stale lines in the README and the checklist are fixed; the MNIST slide says this.

## MNIST study and H5 check: 27 Dec 2026, from 16:11

_Written by Claude Code. Branch `feature/mnist-2026-12-27`, pushed once at `03ea62a`. Later commits are local._

**Short version.** On MNIST, H3 and the shared features carry over to 5 new CNNs, but H1 does not. These are dev results. **The final MNIST test was not run**, because one quality
gate failed. H5 also holds when both groups' SAEs pass the quality gates.

| Step | Status |
|---|---|
| 1 Setup | done; the GPU laptop did not answer, so this Mac's GPU was used |
| 2 Models | done: 5 CNNs (98.6% to 98.9% on dev), U-Net (15 min), SAEs |
| 3 Settings on dev | done: start 40, w 64. **Departure from the plan:** the best point of the planned grid was its corner, so the grid was extended once |
| 4 Gates and predictions | done, but **victim 1 fails a gate**: FGSM success 48.0%, limit 50% |
| 5 Reviews and push | done |
| 6 Final MNIST test | **skipped**: the plan allows only SAE changes to pass a gate, and those cannot raise FGSM's success |
| 7 H5 check | done |
| 8 Documents and slides | done |
| 9 Number check | done |

**M1 to M5 on dev** (mean difference per victim, exploratory). Bold = supported.

| | Victim 0 | 1 | 2 | 3 | 4 | Supported |
|---|---|---|---|---|---|---|
| M1 FGSM switches more | −0.41 | −1.51 | −1.46 | −0.49 | −1.30 | 0 of 5, contradicted for 4 |
| M2 mostly size of push | +0.78 | −0.96 | −0.69 | −1.30 | −0.59 | 0 of 5 (needs M1) |
| M3 top 2 − random, FGSM / diffusion | **+0.33 / +0.56** | **+0.39 / +0.54** | **+0.46 / +0.60** | **+0.35 / +0.54** | **+0.39 / +0.48** | 5 of 5 |
| M4 top 2 − straight back, FGSM / diffusion | −0.12 / −0.00 | −0.10 / −0.05 | **−0.06 / −0.02** | −0.06 / −0.02 | −0.10 / −0.07 | 1 of 5 |
| M5 same image − other image, FGSM / diffusion | **+0.44 / +0.34** | **+0.38 / +0.27** | **+0.44 / +0.40** | **+0.39 / +0.35** | **+0.42 / +0.30** | 5 of 5 |

**H5 with equal-quality SAEs** (FGSM-trained − standard, 10 victims per group, exploratory).

| Dictionary size | Score difference | Dead features (standard / FGSM-trained) |
|---|---|---|
| 1× | −0.0145 [−0.0161, −0.0131] | 0% / 0% |
| **2× (main)** | **−0.0167 [−0.0184, −0.0152]** | 12% / 2% |
| 4× (original) | −0.0182 [−0.0198, −0.0164] | 37% / 20%, fails the gate |

**Reviews.** Every finding was checked first.
- *Codex, code:* no bug that explains the M1 reversal. Fixed: a gates file with missing victims would have passed the guard; two imported scripts were not frozen; an interrupted
  final run left no marker. Added: RMSE on the images both attacks hit (FGSM's is larger, 0.30 against 0.28). It noted that H5's groups are paired by seed; pairing barely changes the interval
  ([−0.0184, −0.0151]), so we only say so. Not fixed: the guard cannot tell if checkpoints changed after the gates were computed.
- *Antigravity, predictions:* the numbers and rules match the code. Fixed: unclear reason for the SAE choice, undefined words ("contradicted", "same progress"), and the H5 rule was not written out.
- *Codex, report numbers:* one rounding error (+0.54 is +0.55), and several sentences that claimed too much. Both fixed.

No dev number changed after the fixes, and rerunning the dev study and the H5 check gave identical values.

**Ajay and Sarthak still have to:** see `docs/SUBMISSION_CHECKLIST.md`. The new files to be able to explain are `src/mnist.py`, `experiments/mnist_study.py`, `experiments/train_mnist.py`,
`experiments/mnist_sae_choice.py`, `experiments/mnist_figure.py` and `experiments/h5_sae_quality.py`. `docs/REHEARSAL.md` has line notes and 8 new questions.

## Holdout run and final documents: 27 Dec 2026, from 15:12

_Written by Claude Code. The prereg and earlier work are on GitHub `main` (PR #5). Everything from the holdout run onwards is only on the
local branch `local/2026-12-27-holdout`, for Ajay to review._

**Results.** `make confirmatory` ran once, after the final `prereg.md` was on GitHub. No step failed and no setting changed.

| | Holdout | Decision |
|---|---|---|
| H1 | +1.19 features [0.84, 1.53] | supported |
| H2 | selectivity +0.020 [−0.045, 0.085], interference +0.000 [−0.009, 0.010] | inconclusive |
| H3 | FGSM +0.47 [0.39, 0.54], diffusion +0.53 [0.46, 0.61] | supported |
| H4 (exploratory) | −1.24 [−1.97, −0.66] on the participation ratio, +4.44 [1.39, 6.04] on the score | "supported" by the written rule, but the measures disagree: no conclusion |
| H5 (seeds 20 to 24) | score −0.019 [−0.021, −0.017] | supported, for the score only |

**Where the holdout and dev differ.** No H1, H2, H3 or H5 decision changed. H3 is smaller for both attacks and H1 is larger. H4 went from
"contradicted" to "supported" because the primary measure changed, not because the images did: each measure gives the same sign on both.

**Commits on the local branch**
- `97c0a52` holdout results, exactly as the scripts wrote them.
- `ca116a1` report, README, slide plan, rehearsal notes, checklist and status.
- `1d17896` wording fixes after an independent review.
- The last commit: this report, the corrected label on the old H5 page, and the reproduction text.

**Independent review.** A separate agent reran `cnn_generality.py` on dev for all 5 CNNs. All 180 values matched, and it found no bug that
changes a number. It checked about 200 numbers in the report. The tables were right, but several sentences were not, and are now fixed:
- H3's control makes the same *progress* towards clean, not the same distance. At the same edit length, moving straight back does better than the 2 features.
- H1's difference does not fully disappear: a regression leaves +0.21 [0.14, 0.28] on the 10 victims.
- The two H5 groups' SAEs differ in dead features (38% and 20%), which could explain part of H5. This is now a stated limit.

The defense numbers (70%, 41%, 80%) are recorded only in `docs/FROZEN_SETTINGS.md`, not in a results file. The agent did not check the cited papers.

**Fresh clone.** `make reproduce-dev` took 19 min 42 s in a new clone of `97c0a52`. Every number and figure matched, with 113 tests passed and 5 skipped.
One label differed: the old H5 page lost its "EXPLORATORY" note once the prereg was final. Those seeds were seen earlier, so the script now always
prints the note. The command does not rerun the reliability studies, the toy measure check or the human-study analyses.

**Slides.** The online deck has the holdout numbers and a new slide on what H1 and H3 mean. It is still private. Slide 3 still needs the
notebook's own holdout numbers.

**Ajay still has to**
1. Review this branch, then push and merge it.
2. Write the notebook answers (cells 11, 18, 23, 28, 35, 45).
3. After Sarthak's labels, run the notebook to the end and save it with outputs. Then update slide 3.
4. Rewrite the report in your own words. Read the code and fill in "Reviewed by".
5. Ask whether the course notebook may be public. Make the repo public on 29 Dec, after the last push, and submit.

**Sarthak still has to**
1. Label the 24 images (cell 42) **before** opening `results/confirmatory/`, `results/figures/holdout/fig1_examples.png` or cell 44.
2. Run the tests on Windows, and read `docs/REHEARSAL.md` and the code.
3. Say whether it is fine that a personal email address is visible in the commit history.
4. Rewrite report section 3.5.

## Run: afternoon of 27 Dec 2026 (nothing committed, dev images only)

**What was added**
- `experiments/generality.py`: H1 to H3 on 20 SAE seeds and 10 new victims, PGD, stricter controls, and whether both attacks use the
  same features. Results and limits: `results/generality/README.md`. Figure: `results/figures/dev/fig5_generality.png`.
- `experiments/cnn_generality.py`: the main checks again on 5 CNNs, with the same outcome.
- `experiments/effective_features.py`: a third superposition measure. It missed the bar set in advance, so the victims were not
  measured (`results/effective_features/README.md`).

**What it changes**
- H1 and H3 hold in all 50 cases, and H2 averages about zero.
- H1 disappears when both attacks change the hidden layer equally much, so it is about size, not kind.
- H3 shows that the attack sits in a few features. It does not show that those features are special beyond that.
- Both attacks mostly use the same features. The project proposal asked this, and nothing had measured it directly.

**What went wrong on the way.** My first reading of H3 was too strong. A separate review of the code found that its control moved the
activation less far. The fair control was added and the text corrected. The review also found that one SAE seed was too few for the toy check.

**Not done.** No holdout run, no push, no commit. The pre-registered tests are unchanged, and the holdout will still judge H1 and H3 by
their original rules, so report these limits next to those decisions.

## Run: morning of 27 Dec 2026

_Written by Claude Code. Branch `local/2026-12-27`, local only: nothing was pushed. Dev batch only: no holdout script or
notebook cell 38 onwards was run. `prereg.md` was not changed or committed in this run; your edits are still uncommitted._

### Two findings to read first

1. **H5's "fresh" seeds are not all fresh.** `prereg.md` and `h5_fresh.py` say seeds 5 to 9 were never used. The reliability
   study on 26 Dec trained and measured *standard* width-64 victims with seeds 0 to 19, so half of the H5 comparison has been
   seen. The FGSM-trained half has not. Fix: seeds 20 to 24. It is ready on `local/h5-new-seeds` (one commit), because it changes
   a confirmatory test and is your decision.
2. **H2 depends on which SAE was trained.** On the Linux laptop the attacks hit the same number of images and H1, H3, H4 and H5
   keep their decisions. H2 changes in 4 of 7 variants (2 partly supported, 2 contradicted). Rounding gives a different SAE for the same seed; the Mac
   reproduces the Linux table when given the Linux SAEs. The documents said the features were "equally" specific, which was too
   strong, and now say H2 is unsettled (`results/platform_check/`). Keep the Mac SAEs of 23 Dec for the holdout run.

### Tasks

| Task | Status |
|---|---|
| 1 Baseline | done |
| 2 Final results into the documents | **skipped**: needs your prereg commit and the holdout run |
| 3 Consistency pass | done |
| 4 Number check | done, below |
| 5 Human labels vs features | done: no clear difference (all 8 intervals contain 0; small groups, post hoc) |
| 6 Windows and Linux | Windows test fix written, **not tested on Windows**; Linux run done |
| 7 Code review | done, below |
| 8 Rehearsal guide | done: `docs/REHEARSAL.md` |
| 9 Submission check | done: `docs/SUBMISSION_CHECKLIST.md` |
| 10 Wrap up | done |

### Commits to review (`git log main..local/2026-12-27`; undo one with `git revert <hash>`)

| Commit | What to look at |
|---|---|
| `f394ee9` | H4 labelled exploratory in the scripts and status page |
| `f5d20e0` | `tests/test_sae.py`: allows float rounding (Sarthak's Windows failure) |
| `bbaf9f1` | New analysis `experiments/human_vs_features.py` |
| `befc6f6` | Wording in the report, slides plan and README; related work |
| `8343d37` | Missing docstrings only |
| `7c0a423` | Rehearsal guide, submission checklist, "20 DDIM steps" corrected to 15 |
| latest | Platform check, H2 wording, this report |

### Number check

Recomputed from result files or by rerunning the function, and compared with the report, slide plan and README:
matched RMSE, hit and joint rates; attack sweeps and defense table; H1 to H3 with recovery rates; H4 slopes and victim-type means;
H5 scores, participation ratio and robustness; dead-feature counts; toy check; reliability retest; manifold and CNN tables;
human study. One mismatch, fixed: the number of DDIM steps. The prereg says "mean RMSE" where the code matches the *pooled* RMSE.

### Code review: found, not changed

- The prereg guard checks that `prereg.md` is committed, but not `configs/prereg_choices.yaml`. Commit both if you change it.
- The holdout README written by `attack_features.py` will say "every dev image". Cosmetic.
- `docs/AI_USE.md` says you have both read and understood all the code. Every "Reviewed by" cell is still empty.

On Linux 101 tests passed and 1 failed: the status page shows two SAE quality numbers, which differ there in the third decimal.

### Decided later on 27 Dec, at Ajay's request

- H5 uses seeds 20 to 24 (`local/h5-new-seeds` is merged into `local/2026-12-27`).
- `prereg.md` is final and committed locally. The two SAE files it fixes are now tracked in `checkpoints/`.
- `study/key.csv` is published, because labelling is closed.
- The repo becomes public on 29 Dec so that the instructors can open it.

This replaces decisions 1 to 3 and steps 1 to 3 below, except for the push.

### Decisions for you

1. H5 seeds 20 to 24 (recommended) or 5 to 9 with the overlap disclosed.
2. Whether to publish `study/key.csv` now that labelling is closed. Without it nobody else can rerun the human analyses.
3. How the instructors get access: the repo is private and only you and Sarthak can open it.
4. Which local commits to push.

### Next steps: Ajay

1. If you accept the new seeds: `git merge local/h5-new-seeds`, and in `prereg.md` change "fresh training seeds 5 to 9" to
   "fresh training seeds 20 to 24".
2. Add to "What was seen before this file was final" in `prereg.md`:
   > **27 Dec:** a rerun of the dev analysis on a second computer (`results/platform_check/`): H1, H3, H4 and H5 decisions unchanged;
   > H2 changed in 4 of 7 variants because the retrained SAE differs. The confirmatory run uses the Mac SAEs trained on 23 Dec
   > (SHA-256 in that folder's README). The reliability study of 26 Dec had already measured standard width-64 victims with seeds
   > 0 to 19, so H5 uses seeds 20 to 24.
3. Read `prereg.md`, remove the DRAFT lines and the word DRAFT in the title, commit, and push it before the holdout run.
4. `make confirmatory`, then `uv run python experiments/report_figures.py --split holdout`. Do not run `make sae` first.
5. Notebook cells 38 to 44, and the written answers in cells 11, 18, 23, 28, 35 and 45 (all blank).
6. Tell me when the holdout results are in, and I will fill the `[HOLDOUT]` slots.
7. ~~Chase the professor's reply about the extension.~~ Approved on 25 Dec.

### Next steps: Sarthak

1. Label the 24 blind images (cell 42) **before** opening `results/confirmatory/*/per_image.csv` or cell 44.
2. Run `uv run pytest -q` on Windows to confirm the test fix.
3. Read `docs/REHEARSAL.md`, starting with the three exercises in `src/attacks.py`.

The online draft slide deck was not updated and may still have the old H2 and H4 wording.

## Run: night of 25 to 26 Dec 2026

### Summary

_Written by Claude Code on Sat 26 Dec. Branch `prep/2026-12-24` (pushed, not merged). Everything below uses the
200-image dev batch, training images or new training seeds. **The 240 holdout images were never used**, notebook
cells 38 onward were never run, and the notebook's written answers were not touched._

**Your next steps, in order (about 2 hours of your time, then one command):**
1. **Review and commit `prereg.md`.** Start with choice 7, the H4 measure: read the "Reliability study" part
   below and `docs/PREREG_DECISIONS.md` choice 7, because it has a caveat only you can weigh. Every open choice now has a **Proposed** answer with its reason, and a new
   section, "What was seen before this file was final", lists honestly what the dev runs showed and when. Change
   what you disagree with. If you change the H1 metric, the H4 measure or the H4 secondary analysis, change
   `configs/prereg_choices.yaml` to match: the holdout scripts refuse to run if the two disagree. Then delete the
   two DRAFT lines and the word DRAFT in the title, commit and push. (`docs/PREREG_DECISIONS.md` has the long
   reasoning.)
2. **Confirm the frozen settings** (`docs/FROZEN_SETTINGS.md`: attack start 15, w 8; FGSM eta 0.28; defense t 30,
   w 4), already in notebook cells 30 and 37.
3. **`make preflight`** (read-only; it should say only that the prereg is DRAFT until you commit it), then
   **`make confirmatory`** (it runs the pre-flight check first; a few minutes: H1 to H3 and H4 on the holdout, H5 on fresh seeds 5 to 9), then
   `uv run python experiments/report_figures.py --split holdout`. Its last step writes
   `results/summary/holdout.md`, one page with every decision (the dev version is `results/summary/dev.md`).
   Commit `results/confirmatory/`, `results/h4/confirmatory/`, `results/summary/` and `results/figures/holdout/`.
4. **Notebook:** run cells 38 to 44 (holdout) and write the answers in cells 11, 18, 23, 28, 35 and 45.
   `docs/NOTEBOOK_ANSWER_NOTES.md` has the dev numbers and points each answer needs, but not the answers.
5. **Sarthak:** send `study/label.html` to 3 to 5 annotators today with the message drafted in `study/INVITE.md`
   (one file, works offline, see `study/README.md`),
   and do the 24-image blind audit (cell 40) after the prereg commit. **Keep a private copy of `study/key.csv`**
   (gitignored until the study closes).
6. Fill "Reviewed by" in `docs/AI_USE.md` as you read each file, and decide when to merge `prep/2026-12-24`.
7. **GitHub Actions is not running:** every CI run since 24 Dec stops after 5 s with "recent account payments have
   failed or your spending limit needs to be increased" (Settings, Billing and plans). The tests themselves pass
   locally (102 passed, 3 skipped). Fix billing, or make the repo's CI optional, before relying on the badge.

The re-baselined plan is at the top of `docs/PLAN.md`, and the status page (`status/index.html`) matches it.

**What was done overnight (25 commits; all tests pass: 96 passed, 3 skipped, also in a fresh clone after
`make reproduce-dev`):**

| Area | What | Where |
|---|---|---|
| Human study | 120 items from dev (50 diffusion and 30 FGSM joint successes, 40 clean, each from a different image), shuffled, anonymised; a single offline labelling page with resume and CSV download. Rerunning the script cannot silently change published items (it compares pixels), and a tracked fingerprint checks the key. | `study/label.html`, `experiments/make_study_items.py` |
| CNN replication | Both attacks and H1 to H3 on the CNN with a conv SAE (dev). Same pattern as the MLP. | `results/cnn/attack_features/` |
| Robustness | The dev H1 to H3 readout rerun with SAE seeds 1, 2 and diffusion noise seeds 101 to 104: **every decision identical in all 7 variants**. | `results/robustness/` |
| On-manifold check | At matched RMSE, diffusion images are closer to real digits than FGSM images. | `results/manifold/` |
| Prereg | Proposed answers to all 7 choices; frozen values written in; H1 primary = `switched` (proposed); H4 standard-only slope as a labelled secondary analysis; H5 marked "already observed" with a fresh-seed confirmatory version. | `prereg.md`, `configs/prereg_choices.yaml` |
| H5 on fresh seeds | Guarded script that trains 5 + 5 new width-64 victims (seeds 5 to 9) after the prereg commit. Part of `make confirmatory`. | `experiments/h5_fresh.py` |
| Figures | 4 summary figures for dev; `--split holdout` for the confirmatory version. | `results/figures/dev/` |
| Report and talk | Report draft with `[HOLDOUT]` slots (AI-drafted, rewrite in your words); 9-slide plan with likely examiner questions and answers. | `docs/REPORT_DRAFT.md`, `docs/PRESENTATION.md` |
| Notebook help | The facts each written answer needs (numbers, not answers). | `docs/NOTEBOOK_ANSWER_NOTES.md` |
| Feature browser | New "attack explorer" view: for each both-hit dev image, the 6 h2 features each attack changed most, linked to the feature cards. | `make site` |
| Review | A code review of the overnight commits found 3 real problems, all fixed (below). | commit 05f63b0 |
| Reliability study | 120 victims, done on the Mac; decides choice 7 by the committed rule (below). | `results/measure_reliability/` |
| Pre-flight check | `make preflight`: read-only check that every input of `make confirmatory` exists and agrees; `make confirmatory` runs it first. H4 now also reports the prereg's secondary measure. | `experiments/preflight.py` |
| Fresh-clone reproduction (Sarthak's task) | New `make reproduce-dev` rebuilds every dev result from a clean clone (no holdout) in about 15 minutes on the Mac. Every number matched the committed results; 4 committed files were stale in wording or columns only and were refreshed, so a fresh clone now shows no changed files. Tests 96 passed, 3 skipped. | `make reproduce-dev` |
| Draft slides | A 10-slide deck (plus one backup slide on why neither superposition measure is validated) following `docs/PRESENTATION.md`, built from the dev figures, with speaker notes saying who presents each slide and dashed HOLDOUT tags where the confirmatory numbers go. Private to your Claude account; exports to PowerPoint, PDF or Google Slides (Share › Export). AI-drafted: rewrite it in your own words. I checked the layout by measuring, not by viewing it, so look through it once. | https://claude.ai/artifact/VX6fbTnCbExE9KEFuKqCms |
| Annotator invitation (Sarthak's task) | A ready-to-send message explaining what to do and what is recorded, without revealing the conditions. | `study/INVITE.md` |
| Notebook check | Executed notebook cells 0 to 37 (dev part only, plots off, nothing saved): every cell runs, frozen values 15 / 8 / 0.28 / 30 / 4. | |
| Docs | README results section, review checklist, code walkthrough, AI_USE rows for every new file. | |

**Headline dev numbers (exploratory, 95% bootstrap intervals):**

| | MLP (140 both-hit images) | CNN (140 both-hit images) |
|---|---|---|
| H1 `switched`, FGSM − diffusion | +0.96 [0.57, 1.33] supported | +6.56 [5.11, 8.02] supported |
| H1 L0 | +0.56 [0.31, 0.80] supported | +4.26 [3.21, 5.29] supported |
| H2 selectivity (went up) | −0.004 [−0.071, 0.063] inconclusive | +0.025 [−0.038, 0.088] inconclusive |
| H2 interference (went up) | +0.005 [−0.004, 0.014] inconclusive | +0.002 [−0.015, 0.018] inconclusive |
| H3 FGSM, top-2 − random | +0.58 [0.50, 0.65] supported | +0.10 [0.06, 0.15] supported |
| H3 diffusion, top-2 − random | +0.60 [0.53, 0.68] supported | +0.16 [0.10, 0.22] supported |

- **H4 (30 victims):** slope of D on `superposition_score` +3.81 [0.55, 5.50], **contradicted**. It is driven by the
  5 L1 victims. Over the 25 standard victims only, −3.09 [−3.59, −2.45], in the predicted direction but tied to width.
  The standard-only slope is now a **labelled secondary analysis** in the prereg, marked as suggested by the dev
  data. The holdout primary may well say "contradicted" again, and that is a fine result to report.
- **H5:** FGSM training lowers `superposition_score` (−0.018 [−0.022, −0.014]) but raises the participation ratio
  per width. Seen on 24 Dec, so the fresh-seed rerun is the proposed confirmatory test.
- **On-manifold:** RMSE to the nearest training digit is 0.326 for diffusion images vs 0.350 for FGSM (clean
  0.266); per-image difference +0.024 [0.020, 0.028].

**Code review findings (fixed in 05f63b0):**
1. The H1 primary metric and the H4 measure were hard-coded in the scripts. If you changed the prereg, the holdout
   run would have used the old choice. Now they come from `configs/prereg_choices.yaml`, and the guard checks that
   file against `prereg.md`.
2. With `--split holdout`, the H5 figure would have shown the old seeds 0 to 4. It now reads the fresh-seed run.
3. Losing `study/key.csv` and rerunning the script could have silently replaced the published images. Now it stops
   if any image would change.

**Not done, and why:**
- **A dry run of `make confirmatory` with dev images in place of the holdout** (in a scratch copy with the guard
  switched off) was blocked by the auto-mode safety check, and I did not work around it. Instead, I read the
  holdout code paths and fixed what the review found. The first real run is yours. If a script fails, the
  error names the problem, and each step writes its files only after it has finished computing. A failed step can
be rerun after a fix: the prereg commit stays the evidence, so record the fix under "Deviations".
- **Kaggle GPUs: assessed, not used.** No job here benefits from a GPU: every model is a tiny MLP or CNN on 8×8
  images, the slowest job (the 120-victim reliability study) took about 40 minutes on the Mac's CPU, and on the
  laptop the GPU sat idle while its CPU was the bottleneck. The only GPU-sized idea, an MNIST scale-up, needs a
  network data download (CLAUDE.md rule 10) and new code to explain three days before submission, and running on
  Kaggle would mean uploading the private repo to an outside service. So: no-go, for those reasons.
- **MNIST:** no-go (above). The CNN replication on digits already serves as the "second architecture" check.
- **HPC:** still unreachable over SSH since 24 Dec 14:50 ("Error reading SSH protocol banner"). Its 20
  reliability shards cannot be downloaded, so the study was rerun on the GPU laptop and the Mac.

**Reliability study, and the one decision that needs real thought (prereg choice 7, the H4 measure):**
- Finished at about 08:20 on the Mac: 120 victims (20 seeds of each H4 victim type), SAE k = 8 and 16, two SAE
  seeds each. The GPU laptop ran too but was about 4× slower and its job ended part-way. All 120 rows are from the Mac.
- `superposition_score` within-type retest: **0.458 at k = 8** (0.232 at k = 16). Because that is close to 0.5,
  I repeated it with two new SAE seeds: **0.448**. Stable. The rule you committed on 24 Dec
  says: keep the score if ≥ 0.5, otherwise use `pr_per_width`. So the proposal is now **`pr_per_width` primary,
  score secondary**. `configs/prereg_choices.yaml`, `make confirmatory` and the prereg text all follow this.
- **Second, independent reason:** the prereg's quality gate (> ~20% dead SAE features flags a victim's score) fails
  for **20 of the 30 H4 victims** (38% dead at width 64, rising to 88% at width 512).
- **Caveat, please read:** the prereg never said which way `pr_per_width` points. I proposed "higher = more
  superposition", which is what the code applies to every measure and agrees with the score on width. But it was
  written after the dev H4 readout, and from the dev type means the dev slope on `pr_per_width` is very likely
  negative, the predicted direction. Also, for standard victims `pr_per_width` is close to 1/width. Your options:
  accept it with that caveat stated (as drafted), flip the direction, or keep the rule's measure but call H4
  exploratory in the report. All of this is in `docs/PREREG_DECISIONS.md` choice 7.
- **New evidence (09:30), and my recommendation:** I checked the direction question in the toy model, where
  superposition is known and no robustness number is involved (`results/toy_measure_check/`). `pr_per_width` stays at
  0.97 to 1.00 while true superposition rises from 1.0 to 4.8 features per dimension, and the SAE score stays at
  0.14 to 0.17. Only the score on the toy's true feature directions tracks it (Spearman 0.97). So neither practical
  candidate is validated as an H4 measure. **I recommend running H4 as planned (the rule's measure)
  but reporting it as exploratory, stating both problems.** That is the honest framing, and it is also an easy
  answer to an examiner's question.
- The same gate flags the width-64 victims in **H5** (score primary there). The participation ratio moves the other
  way under adversarial training. Proposed: keep H5 as written and report both with the flag.
- Choice 2 (SAE k): **keep 8** (k = 16 has better SAE quality but makes the score less reliable). Choice 5 (L1
  weight): **keep 0.03** (changing it after seeing the L1 victims drive the dev H4 slope would be outcome-driven).

## Run: night of 22 to 23 Dec 2026

### Summary

_Written at 00:52 IST on 23 Dec. Branch `overnight/2026-12-23`. Not merged into `main`._

**Status.** Every core task, T0.1 to T6.6, is done. None is blocked. Stretch tasks: see the end of this section. Everything that needs the three graded functions has **not** been run. That means the real FGSM and diffusion feature analysis (H1 to H3), the H4 robustness runs and adversarial training (H5). Those scripts exist and stop with a one-line message naming the missing function. The three graded functions (plus an optional `targeted_pgd`) are stubs in `src/attacks.py`. An independent read-only audit found no hard-rule-1 or holdout violations. All numbers below use training images or the 200-image dev batch. The 240 holdout images were never used.

**Headline numbers**
- **Notebook reproduced exactly** (`src/models.py`, checked against the notebook's own cells): victim 0.9778, noisy classifier (t = 0) 0.9756, SVM judge 0.9911; 440 eligible images = 200 dev + 240 holdout.
- **Layer 1 toy model** (`make toy`, 33 s): an attack that cannot touch the target feature moves its output by 0.012 [0.006, 0.019] with dense features (S = 0) and by 0.297 [0.264, 0.329] at S = 0.99 (eps = 0.1, 5 seeds). That is 24 times larger. Across 25 models, Spearman rho = 0.98 between features per dimension and vulnerability. Superposition makes this interference attack possible, as the premise needs.
- **SAE quality** (TopK, k = 8, dictionary 4x, 3 seeds, dev batch): h2 variance explained **0.954**, dead features **13%** (7% on training images), spliced-accuracy drop **0.3 points**. h1: 0.891, 18% (10%), 1.2 points. All of the guide's bars are met. Most frequent features are clearly digit-specific (`results/sae/figures/feature_contact_sheet_h2.png`).
- **Retrained victims** (30 MLPs: widths 32 to 512 plus an L1 variant, 5 seeds each): 100% train accuracy and 99 to 100% dev accuracy. The L1 penalty cuts the h2 superposition score from 0.080 to 0.038 and raises the participation ratio from 4.8 to 8.1. **Width is ambiguous:** the measures disagree on its direction (next list, item 1).
- **Placeholder pipeline**: `experiments/attack_features.py --attack placeholder` runs end to end on the dev batch in about 2 s. Its outputs are labelled PLACEHOLDER and are not findings.
- **Tests and reproducibility**: `uv run pytest -q` passes (61 tests). A fresh clone of the branch gives 60 passed and 1 skipped: the placeholder-pipeline test needs the SAE checkpoints, which `make sae` creates. The full `make reproduce` takes 10.5 min and regenerates every committed result bit for bit.

**Decisions for Ajay to check** (details in the task log entry named in brackets)
1. **The superposition measure for H4** (T5.2, prereg open choice 7). From width 32 to 512 the raw score falls (0.087 to 0.061), but relative to the random baseline 1/d it rises (2.8 to 31), and frequent features per dimension fall (3.5 to 0.3). The L1 variant is lower on the score but higher on features per dimension (2.6 vs 2.0). Choose one primary measure before seeing robustness numbers, or restrict H4's confirmatory test to width 64 (standard vs L1).
2. **Graded-function interface** (T1.3): the networks are arguments, e.g. `targeted_fgsm(x, target, eta, victim)` and `attack_predictor(target, w, victim, denoiser)`. Your notebook bodies paste in unchanged. I added a `targeted_pgd` stub for the H5 PGD variant, because PGD on the victim falls under hard rule 1.
3. **SAE choices** (T3.1, T3.4): a ReLU after TopK; resampling plus learning-rate decay, tuned on dev to reduce dead features; k = 8 kept as planned, although k = 16 scores better on every quality number.
4. **Metric design for TopK codes** (T4.1, T4.2): L0 is capped at 2k = 16, so I added `switched`; the Gini over the whole dictionary saturates near 0.97; the most-changed features are mostly turned *down*, so I added `selectivity_up` and `interference_up`; and the `random_active` control is only informative at small k (1 or 2). These are prereg open choices 1 to 4.
5. **Victim recipe** (T5.1): our own training recipe, an L1 weight of 0.03 (chosen on dev), and accuracy reported on training images and the dev batch only.
6. **Toy attack** (T2.2): two ascents (up and down) instead of a random start, inputs clipped to [0, 1], and vulnerability averaged over all 20 features.
7. **Tests now follow your code** (audit entry): once you paste in your functions, the stub tests become the notebook's own sanity checks, and the "fails cleanly" tests skip themselves.
8. `src/models.py` reads the weights out of `notebook/project_notebook.ipynb`. Keep the `WEIGHTS` cell in that notebook unchanged.

**Not done or not possible tonight**
- Needs the graded functions: `make real-features` (H1 to H3 on the dev batch), `make adv-train` (H5), and running both attacks against the 30 victims (H4).
- Not written yet, because it can only be checked with real attacks: the H4 regression script (robustness difference against superposition), and a paired FGSM-vs-diffusion comparison script for H1 to H3. The pieces exist: `bootstrap_ci` on per-image differences, `bootstrap_diff_ci`, and `per_image.csv` from each attack run.
- No numbers from the guided defense (Task 5) exist, because `defense_predictor` is a stub.

**Next steps**

Ajay (Wed 23, see `docs/PLAN.md`):
1. Read this report, `docs/AI_USE.md` and `docs/CODE_WALKTHROUGH.md` (start with `src/sae.py` and `src/metrics.py`). Review and merge the branch. Fill in the "Reviewed by" column of `docs/AI_USE.md`.
2. Write `targeted_fgsm`, `attack_predictor` and `defense_predictor` in the notebook yourself, and run Tasks 1 to 5.
3. Paste the bodies into `src/attacks.py` (the signatures take the networks as arguments), then run `uv run pytest -q`.
4. Run `make real-features`. Check SAE fidelity on attacked activations in `results/attack_features/*/summary.csv` for the evening SAE checkpoint.
5. Settle prereg open choices 1 to 7 and commit the final `prereg.md` before any holdout run (Thu 24).
6. Fri 25: `make adv-train` (H5). Write or ask for the H4 script that runs both attacks on every victim and fits the regression.

Sarthak:
1. Clone, run `uv sync`, then `make reproduce` (10.5 min: everything that runs without the graded functions, plus the tests). Then `make cnn` and `make site`.
2. Blind-label the notebook's 24-image audit before seeing any results. Write the three TODO functions yourself and compare them with Ajay's.
3. CNN (S1 done): read `results/cnn/README.md`. Next: attack the CNN with the real attacks once Ajay's functions are in, and adapt the feature analysis to the 16 position vectors per image.
4. Labelling app (S3 skeleton done): build the item set from the real attacks (about 50 diffusion, 30 FGSM, 40 clean; see `study/README.md`), decide where to host it, and write the Fleiss' kappa analysis. Recruit 3 to 5 annotators for 25 to 27 Dec.
5. Feature page (S2 done): extend `site/build.py` with the attack results (for example, which features each attack changes) once they exist.

**Stretch tasks** (all three done, details in the task log)
- **S1 CNN victim:** `make cnn`. 5 seeds, dev accuracy 0.995 to 1.000. Conv SAE on 32-channel position vectors: variance explained 0.91, no dead features, spliced drop 0.5 points or less. Notes for Sarthak are in `results/cnn/README.md`.
- **S2 Feature browser:** `make site` writes a self-contained `site/index.html` (gitignored) for 584 live features.
- **S3 Labelling app:** `make study`, with the item set empty. Gradio is in the optional `study` group.

### Task log

- **T0.1 Branch and first commit** (00:14 IST). Checked that `git config user.name` is `Ajay Sharma` and `.claude/settings.json` exists. Created branch `overnight/2026-12-23`. Committed the project files as `8eea54d Add project context, plan and docs`. Author and committer are both Ajay Sharma, with no trailer. Nothing from `reference/` was committed (it is gitignored).
- **T0.2 Environment** (00:17 IST). `uv sync` installed Python 3.12.13, torch 2.16.0, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2, pandas 3.1.2, scipy 1.18.1, plus pyyaml, pytest, nbformat and IPython (IPython comes from the `dev` group through ipykernel and is needed to run the notebook cells in the tests). Added `src/__init__.py` and `tests/__init__.py`. `uv run pytest -q` ran and collected 0 tests (exit code 5, which means "no tests", as expected at this point). Committed `uv.lock` so the environment can be rebuilt exactly.
- **T1.1 `src/models.py`** (00:20 IST). Reproduces cells 2, 4, 6 and 8: data scaling, 75/25 split, the three MLPs, the SVM judge, `eligible`, `dev_idx`, `holdout_idx`, `get_batch` and the targets. The weights are decoded from the `WEIGHTS` string in `notebook/project_notebook.ipynb` (found by content, not by cell number), so the 540 KB string is not copied into source. `load_all()` returns a `NotebookSetup` dataclass. `tests/conftest.py` executes the notebook's own given cells (from `reference/` when it exists, otherwise the tracked working copy) with the Agg backend and `plt.show`/`display` stubbed. `tests/test_models.py` checks identical data, split, weights, accuracies, indices and targets. All identical. Numbers: **victim clean accuracy 0.9778, noisy classifier at t=0 0.9756, SVM judge 0.9911** (on the 450 test images, as the notebook prints them). Eligible images 440: **dev 200, holdout 240**. The victim is 100% accurate on the training images. Note: the notebook calls `torch.set_num_threads(2)`. `src/models.py` does not change global thread settings. The tests still match exactly.
- **T1.2 `src/diffusion.py`** (00:20 IST). The schedule (`T`, `a`, `b`), `gaussian_like`, `time_features`, `time_input`, `forward_noise`, `extract` and `ddim` are copied unchanged from the notebook (written together with T1.1 because the models need `time_input`). `ddim_differentiable` is the same loop without `@torch.no_grad()`. The sampler only takes a `predict_eps` callable, so no guidance code lives here. `tests/test_diffusion.py`: the schedule and time features are bit-identical; `ddim` with the plain denoiser on the dev batch (start 20, seed 100) matches both the notebook's `reconstructed` and the notebook's `ddim` function under `assert_close`; `ddim_differentiable` gives bit-identical output and passes finite gradients back to its input.
- **T1.3 `src/attacks.py`** (00:21 IST). `targeted_fgsm`, `attack_predictor` and `defense_predictor` are stubs that raise `NotImplementedError("Ajay implements this from the notebook")`, with docstrings giving signatures and shapes. I also added a `targeted_pgd` stub (optional, for the PGD variant of H5), because PGD on the victim is iterated FGSM and falls under hard rule 1. **Interface decision to check:** the networks are function arguments with the notebook's global names (`victim`, `denoiser`, `noisy_classifier`), e.g. `targeted_fgsm(x, target, eta, victim)` and `attack_predictor(target, w, victim, denoiser)`. So the body of your notebook function pastes in unchanged, and the same code can attack the retrained victims. `a`, `b`, `extract` and `F` are imported at the top for the pasted code. The given wrappers `diffusion_attack`, `defense_init`, `purify`, `evaluate_defense` and `attack_metrics` are copied from the notebook with the networks passed in (`evaluate_defense` takes the `NotebookSetup` as `m`). `random_sign_perturbation(x, eta, seed)` is labelled in its name, docstring and module docstring as a pipeline-testing placeholder, not an attack. `tests/test_attacks.py`: the stubs and the wrappers that call them raise; the placeholder keeps the shape, stays in [-1, 1], moves each pixel by at most eta and is seeded; `attack_metrics` and `defense_init` give identical results to the notebook's own definitions (executed from the notebook cells).
- **T2.1 `src/toy.py`** (00:26 IST). The Elhage et al. toy model (`x_hat = ReLU(W^T W x + b)`, n = 20, m = 5, I_i = 0.9^i, importance-weighted squared error, Adam on fresh samples). Metrics: `gram` (W^T W), `feature_norms`, `feature_dimensionality` (D_i, with D_i = 0 for dropped features) and `features_per_dimension` (||W||_F^2 / m). Observation: the mean of D_i over all 20 features is always about m/n = 0.25, because the D_i add up to about m (Elhage et al. note this). So the informative summary is the mean D over *represented* features (||W_i|| > 0.5), which falls from 0.97 (S = 0) to 0.27 (S = 0.99).
- **T2.2 Toy attack** (00:26 IST). `attack_feature`: PGD in an L-inf ball with `delta_i = 0`. **Decisions to check:** (1) |change| has zero gradient at delta = 0, so I run two ascents (push x_hat_i up, push it down) and keep the larger change, instead of a random start. (2) x + delta is clipped to [0, 1], the range of real features, so inactive features can only be pushed up. (3) Inputs come from the model's own training distribution, with x_i forced active (uniform on (0, 1]), 200 inputs per target feature. (4) Vulnerability = mean |change| over all 20 target features. The mean over represented features only is also saved. 50 steps per direction, step size 2.5 eps / steps. This attack is on the toy model only.
- **T2.3 `experiments/toy_superposition.py` + `make toy`** (00:27 IST). Config in `configs/toy.yaml`. `make toy` trains 5 sparsities x 5 seeds (5,000 Adam steps each), attacks every feature at eps 0.05, 0.1 and 0.2, and writes CSVs, three figures and an auto-generated `results/toy/README.md` in **33 s** on the CPU. **Result: vulnerability rises steadily with sparsity.** At eps = 0.1 the mean |change in x_hat_i| is 0.012 [0.006, 0.019] at S = 0 (5 features kept, one per neuron), 0.044 at S = 0.7, 0.102 at S = 0.9, 0.217 at S = 0.97 and 0.297 [0.264, 0.329] at S = 0.99 (4.8 features per neuron), 24 times the dense value. Across the 25 models, Spearman rho = 0.98 between features per dimension and vulnerability. The W^T W heatmaps show the expected structure (antipodal pairs at S = 0.7, dense interference at S = 0.99). Intervals are mean +/- 1.96 SE over 5 seeds. The tests in `tests/test_toy.py` check D_i on three hand-built W (dedicated/dropped, antipodal pair = 1/2, three features at 120 degrees = 2/3), and that the attack gives exactly 0 for orthogonal features and exactly eps through a shared direction. Added `tabulate` (used by pandas to write markdown tables).
- **T3.1 `src/sae.py`** (00:28 IST). `TopKSAE`: `z = ReLU(TopK(W_enc (a - b_dec) + b_enc))`, `a_hat = W_dec z + b_dec`, unit-norm decoder columns renormalised after every step, encoder initialised as the decoder's transpose, `b_dec` initialised at the mean activation (as in Gao et al.). **Decision to check:** the ReLU after TopK (as in Gao et al.'s code) keeps activations non-negative, which the selectivity ratio needs. Training: Adam, MSE summed over dimensions, batch 256. A first try (5,000 steps, constant learning rate) left about 22% of h2 features dead on the training set (25% on dev), because rarely used features flicker on and off. Final schedule: 10,000 steps, simple dead-feature resampling every 250 steps (dead features are pointed at the residual of a high-error input), then a linear learning-rate decay to 0 over the last 30% with no resampling. This lowered dead features to about 9% (train) / 15% (dev) on h2 at the same variance explained. It is written down here because it is a tuning choice made on the dev batch.
- **T3.2 Activation capture** (00:28 IST). `src/activations.py`: `get_activations(victim, x, layer)` slices the `nn.Sequential` (h1 = after the first ReLU, width 96; h2 = after the second ReLU, width 64), with shape asserts. `run_from_layer` runs the rest of the network. The test checks that the two halves give back the victim's own logits.
- **T3.3 Quality checks** (00:28 IST). `variance_explained` (1 - FVU), `feature_frequency`, `dead_fraction`, `spliced_accuracy` (original, with `a_hat`, and with `a_hat + (a - a_hat)`). Tests: hand-checked values, a synthetic sparse dataset the SAE must reconstruct (variance explained above 0.95), and the error-term sanity check equals the original accuracy exactly. **Decision to check:** quality is measured on the training images and on the **dev batch** (held out from SAE training). Holdout images are never used, so SAE choices cannot leak holdout information. With only 200 dev images, a feature that fires on fewer than about 1 in 200 inputs can look dead there, so the dev dead fraction is an overestimate.
- **T3.4 `experiments/train_sae.py` + `make sae`** (00:32 IST). Config `configs/sae.yaml`. Sweep of k in {4, 8, 16} x dictionary multiplier in {2, 4, 8} on both layers (seed 0), plus seeds 1 and 2 for the default, trained on the 1,347 training-image activations. Takes about 2 min 15 s. **The default (k = 8, 4x) meets all three bars on both layers in all 3 seeds.** h2 (the main analysis layer): variance explained on dev **0.954** (range 0.953 to 0.955), dead fraction **13.3%** on dev (7.4% on training images), spliced-accuracy drop **0.3 points**. h1: 0.891, 17.8% dead on dev (9.9% train), 1.2 points. Trends: smaller k explains less variance (k = 4 fails the variance bar on h1, and the dead bar everywhere), and larger dictionaries leave more features dead (8x fails at k = 8), because there are only 1,347 training activations. **Decision to check:** k = 16 is better on every quality number (h2: 0.971 variance explained, 2% dead), but codes with 16 active features are less sparse, which changes what the breadth L0 means. I kept the guide's pre-planned k = 8 because it passes. Default checkpoints are in `checkpoints/` (gitignored, recreated by `make sae`). The `a_hat + (a - a_hat)` sanity check is asserted in every run and gives exactly the original accuracy.
- **T3.5 Feature visualisation** (00:32 IST). `experiments/sae_features.py` (also run by `make sae`) writes `features_<layer>.csv` (firing rate, mean activation, per-class mean activation, top class) and a contact sheet of the 32 most frequent features per layer (6 top training digits plus the input gradient of the feature's pre-activation, averaged over those digits). Most frequent features are clearly digit-specific (h2 examples: f227 is 3s, f162 is 1s, f56 is 9s, f12 is 4s, f176 and f17 are 0s). Some are not: f97 fires on both 0s and 4s (mean activation 6.7 and 4.9). _(Corrected later in the run: this entry first said f97 is 6s, which was a misreading of the contact sheet.)_ 237 of 256 h2 features fire on at least one training image (347 of 384 on h1). The input gradients look noisy, which is normal for pixel saliency of an MLP. The top digits are the more useful view.
- **T4.1 `src/metrics.py`** (00:32 IST). `breadth` (L0 above a threshold and the Gini of |dz|), `selectivity` (safe 0 for all-zero features), `top_changed`, `interference`, `causal_recovery`, `sae_fidelity`, `superposition_score`, `participation_ratio` and `bootstrap_ci`. Each has a hand-checkable test in `tests/test_metrics.py` (10 tests). For example: Gini of (3, 0, 1, 0) = 0.625; selectivity (1, -1, 0, 0) for a built example; interference against two known 2-D directions; causal recovery on an identity "victim" and identity SAE where resetting the one changed feature recovers 100% and the random control about 50%; participation ratio 4 for isotropic 4-D data and 1 for a line; superposition score 0.25 for two directions 60 degrees apart. **Decisions to check:** (1) `interference` uses the signed cosine, and does not compare a feature with itself (otherwise a target-selective changed feature would score 1 automatically). `target_feats` is the selectivity vector for the target class, and the function picks the top 10 itself. (2) `causal_recovery` takes `control="random"` (k features from the whole dictionary, as specified; most are zero in both images, so this control is weak) or `"random_active"` (k features from those active in the clean or attacked code, a stricter control). I suggest `random_active` as the primary control in `prereg.md`. "Original label" means the victim's clean prediction, which equals the true label on eligible images. (3) `bootstrap_ci` is a percentile interval of the mean, NaNs dropped. For paired comparisons (FGSM vs diffusion on the same images), pass per-image differences.
- **T4.2 `experiments/attack_features.py`** (00:36 IST). Config `configs/features.yaml`. Dev batch only. `--attack placeholder|fgsm|diffusion`. Pipeline: attack -> victim activations (h1 and h2) -> default SAE codes -> per-image breadth (L0 at tau = 0.1, Gini, features switched on/off), mean target selectivity and interference of the top-8 changed features, causal recovery (k = 1, 2, 4, 8; both controls; on the `hit` and `flipped` subsets), SAE fidelity on clean vs attacked activations, bootstrap intervals, plus a metric-vs-RMSE sweep. Matched RMSE: `--match-rmse X`, or for FGSM `--match-diffusion`, which reads the RMSE saved by a previous diffusion run and picks eta on a 0.005 grid. `fgsm` and `diffusion` exit with code 1 and a one-line message naming the missing function in `src/attacks.py` (tested). `uv run python experiments/attack_features.py --attack placeholder` runs end to end in about 2 s and writes `settings.json`, `per_image.csv`, `summary.csv`, `causal.csv`, `sweep.csv`, two figures and a README with a **PLACEHOLDER RESULTS, NOT FINDINGS** banner (the figures are titled the same way). Placeholder at RMSE 0.298 (eta 0.365): targeted success 0.02, SAE fidelity on h2 0.9551 clean vs 0.873 noisy. These are pipeline checks, not findings. `tests/test_experiments.py` runs the placeholder pipeline and the two clean failures. **Design points found while building this (decisions for Ajay):** (1) With TopK, at most 2k = 16 features can change per image, so L0 lies in [0, 16]. Even tiny perturbations score about 8, because all active features change value a little. I added `switched` (features active in exactly one code), which is cleaner for TopK. (2) The Gini of |dz| over all 256 features is about 0.97 for every image (most entries are zero), so it mostly measures sparsity. Consider computing it over the union of the two supports instead. (3) The top-|dz| features are mostly original-class features being turned **down** (placeholder: mean target selectivity -0.41). For H2 the features turned **up** matter, so I added `selectivity_up` and `interference_up` (top changed features with dz > 0). (4) With k = 8, `random_active` picks 8 of about 10 active features, so it nearly matches the top-k reset. The causal comparison is only informative at small k (1 or 2).
- **T5.1 `src/victims.py`** (00:38 IST). `make_victim(width)` builds 64 -> 96 -> width -> 10 (the notebook layout). `train_victim` uses Adam (lr 1e-3, batch 64, 100 epochs) on cross-entropy, with an optional L1 penalty `l1 * mean(|h2|)` and an optional `make_adversarial(images, targets, model)` hook (half clean, half adversarial loss; targets = the model's current top wrong class). `experiments/train_victims.py` trained widths 32, 64, 128, 256 and 512 plus the L1 variant at width 64, 5 seeds each (30 victims, about 30 s in total). Checkpoints are in `checkpoints/victims/` (gitignored). Clean accuracies are in `results/victims/accuracies.csv`: every victim reaches 100% on the training images and 99 to 100% on the dev batch. **Decisions to check:** (1) The notebook victim's training recipe is not given, so these victims use our own recipe. They should be compared with each other, not with the notebook victim. (2) L1 weight 0.03, chosen on the dev batch: zero h2 activations rise from 24% to 61% with no loss of accuracy (0.1 gives 79% zeros and also keeps accuracy, so it is a stronger alternative). (3) Accuracy is reported on training images and the dev batch only, never the full test split, to keep the holdout untouched. Dev images are "easy" (the notebook victim got them right), so dev accuracy is optimistic. `experiments/adv_train.py --method fgsm|pgd` imports `targeted_fgsm` / `targeted_pgd` from `src/attacks.py`, checks them on two images, and exits with a clear message while they are stubs (tested). It was **not run**, and no self-written FGSM exists anywhere. `tests/test_victims.py` covers the architecture, training, the L1 effect, seeding, the adversarial hook (driven by the placeholder perturbation, not an attack), save/load, and the clean failure of `adv_train.py`.
- **T6.2 `prereg.md`** (00:40 IST). Rewritten so each of H1 to H5 names its metric (the exact `src/metrics.py` call), comparison, test and decision rule. The DRAFT banner is kept. Added: the setup with real numbers (440 eligible, 200 dev, 240 holdout, SAE quality), RMSE matching through `--match-diffusion`, a pairing rule (paired on images both attacks hit, and unpaired if fewer than 30), shared decision language (supported / contradicted / inconclusive), an exploratory list, and **six open choices for Ajay** (breadth metric, SAE k, H2 on features that went up, H3 primary k = 2 with `random_active`, L1 weight, the minimum of 30 both-hit images). H4 is now a concrete interaction test: the per-victim robustness difference (FGSM minus diffusion) regressed on the superposition score, with an interval from resampling victims. That analysis code is not written yet, because it needs the real attacks. I added `bootstrap_diff_ci` (two independent groups, for H5 and the unpaired fallback) to `src/metrics.py`, with a test.
- **T6.1 `Makefile`** (00:42 IST). Targets: `sync`, `test`, `toy`, `sae`, `victims`, `features` (placeholder), `all` (toy, sae, victims, features: everything that runs without the graded functions), `reproduce` (sync, all, test). Two more targets that need the graded functions and stop with a clear message until then: `real-features` (diffusion, then FGSM matched to its RMSE) and `adv-train`. `make toy` was run through make. The scripts behind `sae`, `victims` and `features` were run directly. A full `make reproduce` run is logged at the end of this report.
- **T6.3 `docs/CODE_WALKTHROUGH.md`** (00:42 IST). Covers every file in `src/` and `experiments/`: what it does, a table of each function's inputs and outputs with shapes, and the 2 or 3 questions an examiner is most likely to ask, with short answers (for example: why keep the SAE error term in causal recovery, why TopK instead of L1, why the toy attack can only work through interference, why matched RMSE). It also has short sections on `tests/`, `configs/` and the Makefile.
- **T6.4 `docs/AI_USE.md`** (00:43 IST). Lists every file and function written tonight. It separates code copied from the notebook (moved into modules, with the networks as arguments) from AI-written code. It states that the graded functions are stubs to be filled by the authors. The "Reviewed by" column is left empty for Ajay and Sarthak to fill in after reading.
- **T5.2 Superposition per victim** (00:45 IST). `experiments/victim_superposition.py` trains one TopK SAE per victim on h2 (dictionary 4x width, k = 8) and computes `superposition_score` (features firing on at least 1% of training images) and `participation_ratio`. It also saves per-victim SAE quality (dev variance explained 0.975 to 0.985 for every victim). It took 7.5 min, mostly the 2,048-feature SAEs for width 512. Results in `results/victims/` (`superposition.csv`, `summary.csv`, `README.md`, `figures/superposition_vs_width.png`). **Numbers (mean over 5 seeds [95% interval]):** superposition score 0.087 [0.082, 0.093] at width 32, 0.080 at 64, 0.075 at 128, 0.069 at 256, 0.061 [0.059, 0.063] at 512, and **0.038 [0.036, 0.039] for the L1 variant** (width 64). The participation ratio barely moves with width (4.70 at 32 to 5.32 at 512), but the L1 penalty raises it to 8.09 [7.94, 8.24]. So the L1 variant is the strongest manipulation of superposition, and width changes the SAE score only modestly. **Caveat for Ajay:** random unit directions in d dimensions have a mean squared cosine of 1/d (0.031 at d = 32, 0.002 at d = 512). Part of the score's fall with width may therefore be geometric rather than learned. Consider reporting the score relative to 1/d before using it in H4.
- **Independent audit and fixes** (00:52 IST). A separate read-only review agent checked the whole branch. **Hard rule 1: no violations.** It grepped for every gradient call and inspected each hit. No code anywhere takes the gradient of the victim's or the noisy classifier's loss with respect to an image. The only PGD is on the toy model, and the only input gradient is the SAE-feature saliency map. **Rule 5: no violations.** `holdout_idx` appears only where the split is built and in the reproduction test. Fixed from its findings: (1) `experiments/victim_superposition.py` and the Makefile had not been committed yet, so a fresh clone failed one test. They are committed, and a fresh local clone of the branch now passes. (2) The `a_hat + (a - a_hat)` sanity check in `train_sae.py` used an exact-equality assert. Float error is about 1e-7, so a tie in the logits could have crashed a run. It now prints a warning instead. (3) `feature_metrics` now leaves out top-k features with dz = 0 (possible when fewer than k features changed). (4) "RMSE" is now described everywhere as pooled over all pixels, matching the notebook's `attack_metrics`. (5) `--start 0` was silently ignored. (6) The toy attack now restores the model's previous `requires_grad` state. (7) Seed and model counts and the README wording in the toy experiment are built from the config and results. (8) Docstrings with shapes were added to the inner functions, the table functions and every `main()`, and one dense line was split. (9) The `time_features` docstring now lists the frequencies 1, 2, 4, 8, 16. Not changed, but documented in the walkthrough: resampled SAE features keep their old Adam state. The rerun toy CSVs were bit-identical. I also changed `tests/test_attacks.py` so that each graded-function test checks the stub while it is a stub, and runs the notebook's own sanity checks (cells 15 and 22) once Ajay's code is pasted in. These tests only call the functions. **Follow-up on T5.2:** the superposition measures disagree about the direction of the width effect (see prereg open choice 7 and the Summary).
- **S1 CNN victim and conv SAE** (00:56 IST, stretch). _The code was drafted while T5.2 ran in the background, and committed once the core tasks were done._ `src/victims.py`: `make_cnn()` builds Conv(1→16, 3×3) → ReLU → MaxPool(2) → Conv(16→32, 3×3) → ReLU → Linear(512→10). It takes flat (B, 64) images, so all attack code works on it unchanged. `train_cnn` uses Adam for 60 epochs. `src/activations.py`: `cnn_channel_vectors` turns the last conv layer's maps into one 32-channel vector per position (16 per image), and `cnn_run_from_channel_vectors` puts them back. A test checks that the round trip gives the CNN's own logits and that the position vectors stay with their image. `experiments/cnn_victim.py` (`make cnn`, about 10 s): **5 seeds, train accuracy 0.999 to 1.000, dev accuracy 0.995 to 1.000** (target ≥ 0.95). Dev images are easy, so this is not a test accuracy. Conv SAE (k = 4, 128 features, so k / width = 1/8 as for the MLP SAE, seed-0 CNN): variance explained 0.914 on training images and 0.909 on dev, no dead features, spliced accuracy 0.994 on train (drop 0.5 points) and 1.000 on dev. Results and **notes for Sarthak** are in `results/cnn/README.md`: no new attack code is needed; targets are the CNN's own top wrong class; aggregate per-image metrics over the 16 positions. **Decision to check:** k = 4 for the 32-channel SAE keeps the MLP's k / width ratio. k = 8 gives variance explained 0.95 (tested once on dev, not saved).
- **S2 Feature browser** (00:56 IST, stretch). `site/build.py` (`make site`, about 2 s, needs `make sae`) writes `site/features.json` and a self-contained `site/index.html` (1.8 MB, gitignored, opens from disk). For each live feature of both default SAEs (347 on h1, 237 on h2) it shows the firing rate, top class, a 10-bar selectivity chart (hover for values) and the 8 training digits on which the feature fires most strongly. You can sort by firing rate, selectivity or feature number, and filter by top class. It has light and dark themes and a responsive grid. I checked headless-Chrome screenshots at 1200 px (both themes) and 500 px. Training images only. The page shows things the CSV hides. For example, h2 feature f97 has the highest mean activation on 0s, but its strongest images are 4s. `.gitignore` had a leftover `/site` rule from the template; it now ignores only the generated files.
- **S3 Labelling app skeleton** (01:03 IST, stretch). `study/app.py` (`make study`) is a Gradio app. It shows one 8×8 digit at a time, enlarged with square pixels, with 11 buttons (0 to 9 and "unclear"). Every click is appended at once to `study/labels/<name>.csv` (gitignored) with the time spent on the item. Each annotator gets a fixed shuffled order (seeded by a CRC32 checksum of their name, so a restart gives the same order) and resumes where they stopped. It is blind: `study/items.csv` holds only `item_id,image`, and the answer key is a separate file the app never reads (`study/README.md` describes both, and how to fill them once real attacks exist). `items.csv` has a header and **no items**, as the task asked. Gradio 6.34 is in an optional `study` dependency group (`uv add --group study gradio`), so the default `uv sync` does not install it. Usage analytics are switched off, and the app listens only on 127.0.0.1. The plain file logic is tested without gradio (`tests/test_study.py`, 4 tests). I also launched the app on localhost with 3 dummy images in the scratch folder: the page is served, the handlers record the right label for each button, the third click says "All done", a restart resumes, and an empty item set shows "No items yet". **For Sarthak:** to collect labels from other people the app must run somewhere they can reach (`launch(share=True)` or a shared machine). Tell annotators what is recorded. The agreement analysis (Fleiss' kappa) is not written.
- **Full `make reproduce`** (01:03 IST). Ran from 00:51 to 01:02: **10 min 29 s**, exit code 0, ending with `61 passed`. Every committed file in `results/` came out **bit-identical** (empty `git diff results/`), so the toy model, the SAEs, the victims and the placeholder pipeline are deterministic on this machine.
- **T6.6 Push** (01:04 IST). `uv run pytest -q`: **61 passed in 8.0 s**, exit code 0. A fresh local clone of the branch: 60 passed, 1 skipped (it has no checkpoints yet). The four graded stubs still raise `NotImplementedError`. All commits are authored and committed by Ajay Sharma with no trailers. Pushed with `git push -u origin overnight/2026-12-23`. Not merged into `main`.

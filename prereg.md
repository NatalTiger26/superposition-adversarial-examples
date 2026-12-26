# Pre-registration (DRAFT)

> **DRAFT.** Ajay finalises and commits this file before any confirmatory run on the holdout (planned Fri 25 Dec 12:00; slipped). The commit timestamp is the evidence that predictions came before results. Changes after that commit go in the "Deviations" section with a reason.
>
> Tidied by Claude Code on 23 Dec 2026 so every hypothesis names its metric, comparison, test and decision rule in terms of the functions in `src/metrics.py`. On 26 Dec Claude Code filled in the proposed answers to the open choices (marked **Proposed**) and the section "What was seen before this file was final". **To finalise:** Ajay reads it, changes any proposal he disagrees with, deletes these two DRAFT lines and the word DRAFT in the title, and commits. If he changes the H1 primary metric, the H4 measure or the H4 secondary analysis, he also changes `configs/prereg_choices.yaml`: the holdout scripts refuse to run if the two disagree.

## Setup

- **Data.** scikit-learn digits (8×8), the notebook's exact split (`src/models.py`, checked against the notebook by `tests/test_models.py`). Eligible images: test images that both the victim and the SVM classify correctly (440). **Dev batch:** the 200 `dev_idx` images (seeded, `default_rng(71)`). Used for every exploration and setting. **Holdout:** the other 240 eligible images. Used only for the confirmatory tests below, once, after this file is final.
- **Victim and layer.** The notebook MLP (64→96→64→10). Primary layer: **h2** (after the second ReLU, 64 units). Layer h1 is reported as exploratory only: on dev, the h1 SAE explains only 0.75 (diffusion) and 0.70 (FGSM) of the variance of attacked activations, below the 0.85 bar (h2: 0.89 and 0.86).
- **Attacks.** `targeted_fgsm` and the guided diffusion attack (`diffusion_attack` with `attack_predictor`), with `start` and `w` frozen from notebook Task 4 on the dev batch: **start = 15, w = 8** (`docs/FROZEN_SETTINGS.md`). Same images, same targets (`get_batch`: the victim's top wrong class) and the same diffusion noise seed (100) for both attacks.
- **Matched RMSE.** FGSM's eta is chosen on the dev batch so that its mean RMSE is closest to the diffusion attack's (`experiments/attack_features.py --attack fgsm --match-diffusion`, grid step 0.005). That eta is then frozen for the holdout: **eta = 0.28** (dev RMSE 0.238 vs 0.237). Every metric is also reported across the full RMSE sweep (`sweep.csv`) so the comparison does not rest on one point.
- **SAE.** TopK SAE (`src/sae.py`), k = 8, dictionary 4× the layer width (256 for h2), trained on the victim's h2 activations for the 1,347 training images, seed 0 (`configs/sae.yaml`). Dev-batch quality: variance explained 0.954, dead features 13.3%, spliced-accuracy drop 0.3 points (bars met). SAE seeds 1 and 2 are used for a robustness check only.
- **Successful attack.** Targeted hit: the victim predicts the target. Joint success (hit and the SVM still sees the original digit) is reported as a secondary subset.
- **Pairing.** H1 to H3 compare the two attacks **on the same images**: the primary analysis uses images that both attacks hit (paired per-image differences, `bootstrap_ci`). If fewer than 30 holdout images are hit by both attacks, the primary analysis instead uses each attack's own hit set (unpaired, `bootstrap_diff_ci`), and this is reported.
- **Uncertainty.** 95% percentile bootstrap intervals, 1,000 resamples, seed 0: `bootstrap_ci` for one sample or paired differences, `bootstrap_diff_ci` for two independent groups (images or trained victims).
- **Code.** The confirmatory readout is `make confirmatory`: `experiments/attack_features.py --split holdout` for both attacks, then `experiments/hypotheses.py --split holdout` (H1 to H3), `experiments/h4_robustness.py --split holdout` (H4) and `experiments/h5_fresh.py` (H5 on fresh seeds). Each refuses to touch the holdout until this file is final and committed (`src/prereg.py`).
- **Decision language.** For a predicted positive difference: *supported* if the interval lies above 0, *contradicted* if it lies below 0, *inconclusive* otherwise (and the reverse for predicted negative differences). Every hypothesis is reported whatever the outcome.

## Hypotheses

### H1. Breadth: FGSM changes more SAE features than the diffusion attack
- **Metric (primary, Proposed):** features switched on or off at h2 (`switched` in `per_image.csv`: features active in exactly one of z(x_clean) and z(x_adv)). **Secondary:** `breadth(dz, thresh=0.1)["l0"]`, with `dz = z(x_adv) - z(x_clean)`. Reason (written before the dev analysis, `docs/PREREG_DECISIONS.md` choice 1): under TopK, L0 has a floor, because every active feature's value shifts a little even for a barely visible change.
- **Comparison:** per-image difference, FGSM minus diffusion, at matched RMSE.
- **Test:** `bootstrap_ci` of the paired differences.
- **Decision:** supported if the interval for the mean `switched` difference lies above 0.
- **Note:** with TopK, at most 2k = 16 features can change, so L0 lies in [0, 16]. The Gini of |dz| over the whole dictionary is close to 1 for every image, so it is reported but not used for a decision.

### H2. Semantic vs interference: FGSM's changed features are less target-selective and interfere more
- **Metrics:** for the top-8 changed features (largest |dz|) that **went up** (dz > 0): mean target selectivity (`selectivity`, computed from the training images' SAE codes; `selectivity_up`) and mean interference (`interference` with the 10 most target-selective features, a feature never compared with itself; `interference_up`).
- **Comparison:** per-image differences, FGSM minus diffusion, at matched RMSE.
- **Test:** `bootstrap_ci` of the paired differences, one interval per metric.
- **Decision:** supported if the selectivity interval lies below 0 **and** the interference interval lies above 0. Partly supported if exactly one does. Contradicted if either interval lies on the opposite side of 0.

### H3. Causal role: resetting the most-changed features undoes the attack better than resetting random ones
- **Metric:** `causal_recovery(V, sae, "h2", x_adv, x_clean, k=2, control="random_active", seed=0)` on each attack's hit set: the per-image recovery with the top-2 changed features reset (SAE error term kept), minus the recovery with 2 random features from those active in the clean or attacked code. k ∈ {1, 4, 8} and `control="random"` are reported as secondary.
- **Test:** `bootstrap_ci` of the per-image (top − control) differences, separately for each attack. Effect size between attacks: `bootstrap_ci` of the paired per-image difference of (top − control) between FGSM and diffusion, on images both attacks hit.
- **Decision:** supported if the (top − control) interval lies above 0 for **both** attacks. The between-attack difference is reported with its interval. Its direction was not predicted.
- **Note:** at k = 8, `random_active` covers most of the ~10 active features, so the comparison is only informative at small k. That is why k = 2 is primary.

### H4. Controlling superposition: less superposition helps against FGSM, not against the diffusion attack
- **Victims:** h2 width ∈ {32, 64, 128, 256, 512} and the L1 variant (weight 0.03, width 64), 5 seeds each (`experiments/train_victims.py`, 30 victims).
- **Superposition (per victim):** `participation_ratio` of the h2 activations divided by the width (`participation_ratio_per_width`, SAE-free; higher = the activations spread over a larger share of the layer's directions, read as more superposition) (primary), and `superposition_score(W_dec, freq, min_freq=0.01)` of a TopK SAE on its h2 (dictionary 4× width, k = 8) (secondary). **Proposed**, chosen by the rule committed on 24 Dec (`docs/PREREG_DECISIONS.md` choice 7): the score's within-type retest reliability was 0.46, below 0.5. The direction of the measure was written down on 26 Dec, after the dev H4 readout (see choice 7).
- **Robustness (per victim and attack):** 1 − targeted success on the holdout images that this victim and the SVM both classify correctly, with that victim's own top-wrong-class targets and the frozen attack settings (same eta, start, w).
- **Test:** for each victim v, D_v = robustness_FGSM − robustness_diffusion. OLS slope of D_v on the primary superposition measure across the 30 victims, with a 95% bootstrap interval from resampling victims (1,000 resamples, seed 0). This is the attack × superposition interaction.
- **Decision:** supported if the slope's interval lies below 0 (more superposition means relatively less FGSM robustness). Also reported: the slope of each attack's robustness on its own.
- **Secondary (Proposed, suggested by the dev data, labelled as such):** the same slope (on the primary measure) over the 25 standard victims only (no L1 victims). On dev, the full-sample slope on `superposition_score` was positive only because of the 5 L1 victims, while the standard victims alone gave a negative slope (`docs/DEV_RESULTS.md`). This analysis was added after seeing that, so it cannot confirm H4; it is reported to show whether the holdout repeats the pattern. Width and superposition move together in the standard victims, so it is not a clean test of superposition either.

### H5. Adversarial training lowers superposition
- **Victims:** width-64 victims trained with `targeted_fgsm` at the frozen eta (`experiments/adv_train.py --method fgsm`, 5 seeds), against the 5 standard width-64 victims. PGD training (`--method pgd`) is secondary.
- **Metrics:** `superposition_score` (primary) and `participation_ratio` per width (secondary) at h2.
- **Test:** `bootstrap_diff_ci(adversarial, standard)` over seeds. All 10 values are also listed.
- **Decision:** supported if the interval for the superposition-score difference lies below 0. With 5 seeds per group the interval is rough, and the result is described as such.
- **Status (Proposed): already observed, so not confirmatory.** H5 uses no holdout images (its test is over training seeds), and it was run on 24 Dec, before this file was final: superposition score 0.080 (standard) vs 0.062 (FGSM-trained), difference −0.018 [−0.022, −0.014]; PGD −0.015 [−0.019, −0.011] (`results/victims/h5/`). It is reported as an exploratory result with that date. **Quality-gate flag (found 26 Dec):** the standard width-64 victims' SAEs have about 38% dead features (`results/victims/superposition.csv`; not recorded for the adversarially trained ones), above the ~20% gate, so by the gate their superposition score is flagged. The participation ratio per width moves the other way under adversarial training (dev: +0.023 [0.021, 0.025]). Proposed: keep H5 as written (score primary) and report both measures with this flag; Ajay decides. **Confirmatory version (Proposed):** the same test on fresh training seeds 5 to 9 for both groups (`experiments/h5_fresh.py`, part of `make confirmatory`, refuses to run before this file is final). Decision as above.

## Quality gates (checked on the dev batch before confirmatory runs)

- SAE variance explained ≥ about 85%, dead features ≤ about 20%, spliced-accuracy drop of a few points at most (3 points used in `results/sae/README.md`). Met by the default SAE on both layers (`results/sae/README.md`). If not met for a retrained victim, its superposition score is flagged and the participation ratio is used for that victim.
- SAE fidelity (`sae_fidelity`) is reported separately on clean, FGSM and diffusion activations. If attacked activations are reconstructed much worse than clean ones, dz for that attack is interpreted with caution, and this is reported.

## Exploratory (not confirmatory)

Layer h1; the Gini of |dz|; selectivity and interference over all top-|dz| features (not only those that went up); joint-success subsets; SAE seeds 1 and 2; the full metric-vs-RMSE curves; the CNN victim (`experiments/cnn_attack_features.py`); H5 (see above); the human study (descriptive: accuracy, target rate and Fleiss' κ per condition, on dev images).

## What was seen before this file was final

Stated so that readers can judge which results were predicted. All of it is on the dev batch or on training data; the holdout has not been used.

- **24 Dec, before the dev analysis:** the frozen attack and defense settings (notebook Tasks 4 and 5 on dev) and the draft recommendations for choices 1, 3, 4 and 6 (`docs/PREREG_DECISIONS.md`).
- **24 Dec, 14:30:** the dev H1 to H3 readout (`results/attack_features/hypotheses.md`): H1 supported with both L0 and `switched`, H2 inconclusive, H3 supported for both attacks. The dev H4 readout (`results/h4/dev/`): slope +3.8 [0.55, 5.50], contradicted. The full H5 result (above).
- **24 Dec, 14:31:** the rule for choosing the H4 measure from the reliability study was committed before that study's results were seen (commit 7c7d8d0).
- **26 Dec:** the CNN replication on dev (H1 and H3 as predicted, H2 inconclusive); seed robustness of the dev H1 to H3 readout (all decisions unchanged); the on-manifold check (`results/manifold/`).
- **26 Dec, about 08:20:** the reliability study of the superposition measures (`results/measure_reliability/`, no robustness numbers): `superposition_score` within-type retest 0.46 at k = 8 (0.23 at k = 16), so by the committed rule `pr_per_width` is H4's primary measure. Also noticed: 20 of the 30 H4 victims fail the dead-feature quality gate below, which flags their superposition score.
- **26 Dec, about 10:00:** a replication of the reliability study with new SAE seeds 2 and 3 (`results/measure_reliability_replicate/`): the score's within-type retest is 0.448, again below 0.5.
- **26 Dec, about 09:30:** a toy-model check of the direction of `pr_per_width` (`results/toy_measure_check/`, no robustness numbers): neither `pr_per_width` nor the SAE score tracks known superposition in the toy; the true-direction score does.

Choices made after 14:30 on 24 Dec (proposals 2, 5 and 7, and the H4 secondary analysis) were made with the dev readout known.

## Choices (Proposed answers in bold; Ajay confirms or changes them)

1. Primary breadth metric: L0 at tau = 0.1 (as specified in the guide) or `switched` (cleaner for TopK). **Proposed: `switched` primary, L0 secondary** (recommended before the dev analysis; both are supported on dev, so the choice does not change the dev conclusion).
2. SAE k: 8 (pre-planned, passes the bars) or 16 (better quality, less sparse codes). **Proposed: keep 8** (all dev analyses use it; k = 16 makes the superposition score less reliable, 0.23 vs 0.46 within-type retest, so it would not change choice 7).
3. H2 on features that went up (as written) or on all top-|dz| features. **Proposed: went up, as written.**
4. H3 primary k = 2 with `random_active` (as written), or another k. **Proposed: k = 2, as written.**
5. L1 weight 0.03 for the H4 variant, or 0.1 (stronger). **Proposed: keep 0.03** (chosen on 23 Dec from accuracy and sparsity, before any attack; changing it after the dev H4 readout, where the L1 victims set the slope's sign, would be outcome-driven).
6. The minimum of 30 both-hit images for the paired analysis. **Proposed: keep 30** (on dev, 140 of 200 images were hit by both, so about 170 of 240 holdout images are expected).
7. **The superposition measure for H4 (important).** On the dev-batch measurements (`results/victims/superposition.csv`) the candidate measures disagree on the direction of the width effect. From width 32 to 512: the raw `superposition_score` falls (0.087 to 0.061); the score relative to the random-direction baseline 1/d (score × width) rises (2.8 to 31); frequent SAE features per dimension fall (3.5 to 0.3); the participation ratio rises slightly (4.7 to 5.3). The L1 variant is lower than the standard width-64 victims on the raw score and on score × width (0.038 vs 0.080; 2.4 vs 5.1), but higher on frequent features per dimension (2.6 vs 2.0). Pick one primary measure, with a reason, before looking at any robustness numbers. One option: run the H4 regression within width 64 only (standard vs L1, where all measures share the same d), and treat the width sweep as exploratory. **Proposed: `pr_per_width` primary, `superposition_score` secondary**, by the selection rule committed on 24 Dec before the reliability results (score `retest_within` 0.46 < 0.5); the dead-feature gate points the same way (20 of 30 victims fail it). Direction: higher = more superposition. **Caveat:** that direction was written down after the dev H4 readout, from which the dev slope on `pr_per_width` is very likely negative; for standard victims `pr_per_width` is close to 1/width. An honest alternative is to report H4 as exploratory. **Added after a toy-model check (26 Dec, `results/toy_measure_check/`, no robustness numbers):** in the toy model, where superposition is known (1 to 4.8 features per dimension), `pr_per_width` stays near 1 and the SAE score stays at 0.14 to 0.17; only the score on the toy's true feature directions tracks it (Spearman 0.97). Neither practical measure is validated, which argues for reporting H4 as exploratory. Details: `docs/PREREG_DECISIONS.md` choice 7.

## Deviations

_None yet._

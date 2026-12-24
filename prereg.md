# Pre-registration (DRAFT)

> **DRAFT.** Ajay finalises and commits this file on Thu 24 Dec 2026, before any confirmatory run on the holdout. The commit timestamp is the evidence that predictions came before results. Changes after that commit go in the "Deviations" section with a reason.
>
> Tidied by Claude Code on 23 Dec 2026 so every hypothesis names its metric, comparison, test and decision rule in terms of the functions in `src/metrics.py`. The choices still open are listed at the end. Ajay settles them before committing.

## Setup

- **Data.** scikit-learn digits (8×8), the notebook's exact split (`src/models.py`, checked against the notebook by `tests/test_models.py`). Eligible images: test images that both the victim and the SVM classify correctly (440). **Dev batch:** the 200 `dev_idx` images (seeded, `default_rng(71)`). Used for every exploration and setting. **Holdout:** the other 240 eligible images. Used only for the confirmatory tests below, once, after this file is final.
- **Victim and layer.** The notebook MLP (64→96→64→10). Primary layer: **h2** (after the second ReLU, 64 units). Layer h1 is reported as exploratory.
- **Attacks.** Ajay's `targeted_fgsm` and the guided diffusion attack (`diffusion_attack` with Ajay's `attack_predictor`), with `start` and `w` frozen from notebook Task 4 on the dev batch. Same images, same targets (`get_batch`: the victim's top wrong class) and the same diffusion noise seed (100) for both attacks.
- **Matched RMSE.** FGSM's eta is chosen on the dev batch so that its mean RMSE is closest to the diffusion attack's (`experiments/attack_features.py --attack fgsm --match-diffusion`, grid step 0.005). That eta is then frozen for the holdout. Every metric is also reported across the full RMSE sweep (`sweep.csv`) so the comparison does not rest on one point.
- **SAE.** TopK SAE (`src/sae.py`), k = 8, dictionary 4× the layer width (256 for h2), trained on the victim's h2 activations for the 1,347 training images, seed 0 (`configs/sae.yaml`). Dev-batch quality: variance explained 0.954, dead features 13.3%, spliced-accuracy drop 0.3 points (bars met). SAE seeds 1 and 2 are used for a robustness check only.
- **Successful attack.** Targeted hit: the victim predicts the target. Joint success (hit and the SVM still sees the original digit) is reported as a secondary subset.
- **Pairing.** H1 to H3 compare the two attacks **on the same images**: the primary analysis uses images that both attacks hit (paired per-image differences, `bootstrap_ci`). If fewer than 30 holdout images are hit by both attacks, the primary analysis instead uses each attack's own hit set (unpaired, `bootstrap_diff_ci`), and this is reported.
- **Uncertainty.** 95% percentile bootstrap intervals, 1,000 resamples, seed 0: `bootstrap_ci` for one sample or paired differences, `bootstrap_diff_ci` for two independent groups (images or trained victims).
- **Code.** The confirmatory readout is `make confirmatory`: `experiments/attack_features.py --split holdout` for both attacks, then `experiments/hypotheses.py --split holdout` (H1 to H3) and `experiments/h4_robustness.py --split holdout` (H4). Each refuses to touch the holdout until this file is final and committed (`src/prereg.py`).
- **Decision language.** For a predicted positive difference: *supported* if the interval lies above 0, *contradicted* if it lies below 0, *inconclusive* otherwise (and the reverse for predicted negative differences). Every hypothesis is reported whatever the outcome.

## Hypotheses

### H1. Breadth: FGSM changes more SAE features than the diffusion attack
- **Metric (primary):** `breadth(dz, thresh=0.1)["l0"]` at h2, per image, with `dz = z(x_adv) - z(x_clean)`. **Secondary:** features switched on or off (`switched` in `per_image.csv`).
- **Comparison:** per-image difference, FGSM minus diffusion, at matched RMSE.
- **Test:** `bootstrap_ci` of the paired differences.
- **Decision:** supported if the interval for the mean L0 difference lies above 0.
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
- **Superposition (per victim):** `superposition_score(W_dec, freq, min_freq=0.01)` of a TopK SAE on its h2 (dictionary 4× width, k = 8) (primary), and `participation_ratio` of the h2 activations divided by the width (SAE-free, secondary).
- **Robustness (per victim and attack):** 1 − targeted success on the holdout images that this victim and the SVM both classify correctly, with that victim's own top-wrong-class targets and the frozen attack settings (same eta, start, w).
- **Test:** for each victim v, D_v = robustness_FGSM − robustness_diffusion. OLS slope of D_v on the superposition score across the 30 victims, with a 95% bootstrap interval from resampling victims (1,000 resamples, seed 0). This is the attack × superposition interaction.
- **Decision:** supported if the slope's interval lies below 0 (more superposition means relatively less FGSM robustness). Also reported: the slope of each attack's robustness on its own.

### H5. Adversarial training lowers superposition
- **Victims:** width-64 victims trained with Ajay's `targeted_fgsm` at the frozen eta (`experiments/adv_train.py --method fgsm`, 5 seeds), against the 5 standard width-64 victims. PGD training (`--method pgd`, needs `targeted_pgd`) is secondary.
- **Metrics:** `superposition_score` (primary) and `participation_ratio` per width (secondary) at h2.
- **Test:** `bootstrap_diff_ci(adversarial, standard)` over seeds. All 10 values are also listed.
- **Decision:** supported if the interval for the superposition-score difference lies below 0. With 5 seeds per group the interval is rough, and the result is described as such.

## Quality gates (checked on the dev batch before confirmatory runs)

- SAE variance explained ≥ about 85%, dead features ≤ about 20%, spliced-accuracy drop of a few points at most (3 points used in `results/sae/README.md`). Met by the default SAE on both layers (`results/sae/README.md`). If not met for a retrained victim, its superposition score is flagged and the participation ratio is used for that victim.
- SAE fidelity (`sae_fidelity`) is reported separately on clean, FGSM and diffusion activations. If attacked activations are reconstructed much worse than clean ones, dz for that attack is interpreted with caution, and this is reported.

## Exploratory (not confirmatory)

Layer h1; the Gini of |dz|; selectivity and interference over all top-|dz| features (not only those that went up); joint-success subsets; SAE seeds 1 and 2; the full metric-vs-RMSE curves; the CNN victim (Sarthak).

## Open choices for Ajay (settle before committing)

1. Primary breadth metric: L0 at tau = 0.1 (as specified in the guide) or `switched` (cleaner for TopK).
2. SAE k: 8 (pre-planned, passes the bars) or 16 (better quality, less sparse codes).
3. H2 on features that went up (as written) or on all top-|dz| features.
4. H3 primary k = 2 with `random_active` (as written), or another k.
5. L1 weight 0.03 for the H4 variant, or 0.1 (stronger).
6. The minimum of 30 both-hit images for the paired analysis.
7. **The superposition measure for H4 (important).** On the dev-batch measurements (`results/victims/superposition.csv`) the candidate measures disagree on the direction of the width effect. From width 32 to 512: the raw `superposition_score` falls (0.087 to 0.061); the score relative to the random-direction baseline 1/d (score × width) rises (2.8 to 31); frequent SAE features per dimension fall (3.5 to 0.3); the participation ratio rises slightly (4.7 to 5.3). The L1 variant is lower than the standard width-64 victims on the raw score and on score × width (0.038 vs 0.080; 2.4 vs 5.1), but higher on frequent features per dimension (2.6 vs 2.0). Pick one primary measure, with a reason, before looking at any robustness numbers. One option: run the H4 regression within width 64 only (standard vs L1, where all measures share the same d), and treat the width sweep as exploratory.

## Deviations

_None yet._

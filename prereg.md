# Pre-registration (DRAFT)

> **DRAFT.** Ajay finalises and commits this file on Thu 24 Dec 2026, before any confirmatory run on the holdout. The commit timestamp is the evidence that predictions came before results. Changes after that commit go in the "Deviations" section with a reason.

## Setup

- Data: scikit-learn digits (8×8), the notebook's split. Dev batch: 200 eligible test images. Holdout: the remaining eligible test images.
- Victim: the notebook's MLP (64→96→64→10). Attacks: targeted FGSM and the guided diffusion attack, with the settings frozen in the notebook.
- SAE: TopK, trained on the victim's hidden activations for the training images. Default dictionary 4× layer width, k = 8 (final values fixed from the dev batch before this file is committed).
- Attacks are compared at **matched RMSE**: FGSM's step size is tuned on the dev batch to match the diffusion attack's mean RMSE. We also report every metric across the full RMSE range.
- Uncertainty: bootstrap 95% intervals over images (1,000 resamples), and across 5 seeds where victims are retrained.

## Hypotheses

### H1. Breadth
- **Prediction:** FGSM changes more SAE features than the diffusion attack.
- **Metric:** number of features with |Δz| above threshold τ, and the Gini coefficient of |Δz|, per image, on successful attacks.
- **Test:** difference in means (FGSM minus diffusion) with a bootstrap 95% interval.
- **Supported if:** the interval for the L0 difference lies above 0.

### H2. Semantic vs interference
- **Prediction:** features changed by FGSM are less target-selective and show more interference than those changed by the diffusion attack.
- **Metrics:** mean selectivity of the top-k changed features, and interference (largest cosine between each changed feature's decoder direction and the 10 most target-selective features).
- **Test:** bootstrap intervals on both differences.
- **Supported if:** selectivity is lower and interference higher for FGSM, with intervals excluding 0.

### H3. Causal role
- **Prediction:** resetting the top-k changed features to their clean values restores the victim's original prediction more often than resetting k random features. The size of the effect differs between attacks.
- **Metric:** causal recovery rate (with the SAE error term kept), against the random-feature control.
- **Supported if:** recovery exceeds the random control for both attacks, with intervals excluding 0.

### H4. Controlling superposition
- **Prediction:** victims with less superposition are more robust to FGSM but not to the diffusion attack.
- **Metrics:** superposition score (SAE-based) and participation ratio (SAE-free) per victim. Robustness = 1 − targeted success at the frozen settings.
- **Victims:** layer-2 width ∈ {32, 64, 128, 256, 512} and an L1-penalty variant, 5 seeds each.
- **Test:** regression of robustness on superposition × attack type. The interaction term is the test.
- **Supported if:** the interaction is in the predicted direction with an interval excluding 0.

### H5. Adversarial training
- **Prediction:** adversarially trained victims (FGSM and PGD) have lower superposition than standard victims.
- **Test:** difference in superposition score and participation ratio across 5 seeds, bootstrap interval.

## Quality gates (checked on the dev batch before confirmatory runs)

- SAE variance explained ≥ about 85%, dead features ≤ about 20%, spliced-accuracy drop of a few points at most. If not met, all metrics use raw neuron directions instead, and this is reported.
- SAE fidelity is reported separately on clean, FGSM and diffusion activations.

## Deviations

_None yet._

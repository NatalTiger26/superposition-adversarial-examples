# MNIST study: predictions before the final test

> **Status, 27 Dec 2026: the final test has NOT been run.** One quality gate fails for victim 1 (FGSM succeeds on 48.0% of dev images, the gate is 50%). The plan
> for this run says to skip the final test in that case, and the script refuses to run it.

Written by Claude Code for Ajay on 27 Dec 2026, before any image of the MNIST test file was attacked. It is separate from `prereg.md`, which it does not
change. The digits results suggested the predictions; this study tests them on a new dataset, a new victim and a new denoiser.

## Question

On the 8 x 8 digits, H1 and H3 were confirmed on the holdout, but their explanations were tested on dev images only: FGSM pushes the hidden layer further, the
attack sits in a few features that are not special beyond that, and both attacks share features. Do H1, H3 and these explanations hold on unseen 28 x 28 images?

## Setup (fixed, `configs/mnist.yaml`)

- **Images.** The networks and SAEs were trained on the first 50,000 training images. Dev images: 500 from the other 10,000. **Final test: 1,000 images
  from the separate MNIST test file**, seed 0. Only images that all 5 victims and the SVM judge classify correctly are used.
- **Victims.** 5 CNNs (seeds 0 to 4). Features are read from the last hidden layer (128 units).
- **Denoiser.** The course's `TinyUNet`, 12,000 steps, with the project's noise schedule (T = 100).
- **SAE.** TopK, 256 features, k = 16, one per victim, seed 0. The first try (512 features, k = 8) had 54% to 59% dead features. Of the three
  alternatives allowed by the plan (256 features with k = 8, 512 with k = 16, 256 with k = 16), this was the only one with at most 20% dead features on all 5 victims. No attack had been run by
  then (`results/mnist/sae_choice.csv`).
- **Attacks.** Target: the victim's top wrong class. Diffusion attack: start 40, w 64, chosen on 200 dev images with victim 0 by the notebook's rule (label
  preservation at least 0.75, then the highest joint success, `results/mnist/dev/sweep.csv`). The first grid (start 10 to 40, w 2 to 16) had its best setting in the corner, so it was extended once
  (start 40 to 60, w 16 to 64). That was decided on attack success, before any feature result. FGSM: eta matched to the diffusion RMSE for each victim on dev and then
  fixed: 0.41, 0.405, 0.40, 0.40, 0.405.

## Predictions

All intervals are 95% percentile bootstrap intervals over images (1,000 resamples, seed 0). M1, M2 and M5 use the images both attacks hit; M3 and M4 use the
images each attack hit. "Undone" means the victim's prediction returns to the original digit. k = 2 features are reset.

| | Prediction | Supported for one victim if |
|---|---|---|
| M1 | FGSM switches more features on or off than the diffusion attack, at equal pixel change | the interval of the paired difference is above 0 |
| M2 | Most of that is the size of the push | the interval of (difference at equal pixel change − 2 × difference after shrinking FGSM's hidden change to the diffusion attack's length) is above 0, and M1 is supported |
| M3 | The attack sits in a few features | the interval of (undone by the top 2 − undone by 2 random active features) is above 0, for both attacks |
| M4 | Those features are not special | the whole interval of (undone by the top 2 − undone by moving straight back to clean by the same progress) lies within ±0.10, for both attacks |
| M5 | The attacks share features | the interval of (undone by the other attack's top 2 from the same image − from another image with the same target) is above 0, both ways |

"Equal pixel change" means the RMSE over all images agrees within 2%. "The same progress" is the length of the top-2 reset's part that points straight back to
clean. "Another image" is one random image from the same set, drawn with seed 0. A result is **contradicted** if an interval lies fully on the wrong side (for M4,
fully outside the margin), and **inconclusive** otherwise. M2 only has a meaning if M1 is supported; without that it cannot be supported.

**A prediction holds if at least 4 of the 5 victims support it.** Every victim is reported. Reported without a prediction: the two H2 measures (target selectivity and interference of the features that went up), and M5 against another
image with the same original and target digit.

## Quality gates (dev)

For every victim: accuracy at least 98% on all 10,000 dev images; SAE variance explained at least 0.85 on the 500 dev images, clean and attacked; at most 20%
dead features on the training images; targeted success at least 50% for both
attacks; FGSM and diffusion RMSE within 2%. Dev result: **4 of 5 victims pass. Victim 1 fails: FGSM success 0.480.** The other values are in `results/mnist/dev/gates.csv`.

## What was seen before writing this

- All digits results, dev and holdout.
- The same measures on the 500 MNIST dev images (`results/mnist/dev/README.md`): **M1 and M2 are not supported by any victim, and are contradicted for 4 of 5: on MNIST dev, FGSM
  switches about 1 feature fewer than the diffusion attack.** M3 and M5 are supported for 5 of 5 victims, M4 for 1 of 5.
- The five predictions, the 0.10 margin of M4, the "less than half" rule of M2 and the 4-of-5 rule were written in the plan for this run before any MNIST model was trained. They
  were not changed after the dev results, although M1, M2 and M4 now look unlikely to hold.
- Not seen: any attack, activation or prediction on the MNIST test file.

## Rules for the final test

It runs once: `uv run python experiments/mnist_study.py --split test`. The script refuses to run if this file, the settings or the code have uncommitted changes, if a dev gate
fails, or if results already exist. The result is reported whatever it is.

## Deviations

None so far.

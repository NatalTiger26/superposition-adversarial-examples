# Other SAEs, other victims, and stricter controls (exploratory, dev batch)

> Written on 27 Dec 2026, after `prereg.md` was final and before the holdout run. Nothing here changes a pre-registered test.
> The measures were fixed before the run, except the controls marked † that were added after a first
> look, one of them suggested by a separate code review (another Claude agent).
> Script: `experiments/generality.py`. Figure: `results/figures/dev/fig5_generality.png`. Every number: `summary.csv`
> (spread over SAEs or victims) and `cases.csv` (each case, with intervals over images).

Two studies at layer h2: the notebook victim with 20 SAE seeds, and 10 newly trained width-64 victims (seeds 40 to 49) with
3 SAE seeds each. FGSM and PGD are matched to each victim's diffusion RMSE.

## 1. Do H1 to H3 depend on the SAE or on the victim?

| FGSM − diffusion | Main run | 20 SAE seeds: mean (range) | supported | 10 victims: mean (range) | supported |
|---|---|---|---|---|---|
| H1 features switched | +0.96 | +1.18 (0.86 to 1.66) | 20 / 20 | +1.45 (1.27 to 1.61) | 30 / 30 |
| H2 selectivity (predicted −) | −0.004 | −0.006 (−0.054 to 0.057) | 0 / 20 | −0.024 (−0.057 to 0.015) | 7 / 30 |
| H2 interference (predicted +) | +0.005 | −0.002 (−0.014 to 0.012) | 1 / 20 | +0.001 (−0.004 to 0.007) | 1 / 30 |
| H3 FGSM, top 2 − random active | +0.58 | +0.49 (0.39 to 0.59) | 20 / 20 | +0.53 (0.49 to 0.58) | 30 / 30 |
| H3 diffusion, top 2 − random active | +0.60 | +0.56 (0.45 to 0.62) | 20 / 20 | +0.58 (0.55 to 0.62) | 30 / 30 |

H1 and H3 hold everywhere. H2 is close to zero on average, so the changed H2 decisions on the Linux computer
(`results/platform_check/`) come from single SAEs. The main run's FGSM value for H3 (+0.58) is at the top of the SAE range:
+0.49 is the more typical size.

## 2. H1 is about the size of the push †

At equal pixel change FGSM moves the h2 activation 27% further than the diffusion attack (32% on the other victims; averages of
the per-image ratio).
Rescaling FGSM's activation change to the diffusion attack's length removes the H1 difference: −0.10 over the 20 SAEs (supported
in 0 of 20) and +0.02 over the 10 victims (0 of 30). A regression on the size difference leaves little: +0.09 on the main victim
(supported in 2 of 20) and +0.21 [0.14, 0.28] over the 10 victims (3 of 30), so a small remainder is possible there. So H1 holds as it was pre-registered, but it does not show that FGSM is a *broader kind* of attack.

## 3. PGD behaves like FGSM

PGD, a stronger multi-step gradient attack, gives the same H1 (+1.20) at the same pixel change, and the same null at equal
hidden change. H1 is therefore not caused by FGSM's single step.

## 4. What resetting two features shows (H3)

Share of attacks undone, 10 victims (FGSM / diffusion):

| Edit of the attacked activation | FGSM | Diffusion |
|---|---|---|
| Reset the top 2 changed features | 75% | 94% |
| Move straight back by the part of that edit that points to clean † | 71% | 94% |
| Move straight back until equally far from the clean activation † | 50% | 80% |
| Move straight back by the same edit length | 85% | 99% |
| Move in a random direction by the same length | 6% | 10% |
| Reset the top 2 neurons (of 64) | 19% | 37% |
| Reset the top 8 neurons | 65% | 93% |

The first two rows are the fair comparison: both edits make the same progress towards the clean activation. The top 2 features
undo only 2 to 3 points more on average for FGSM and 0 to 2 for diffusion, and most single cases are inconclusive (supported in
5 of 20 and 8 of 30 for FGSM, 3 of 20 and 3 of 30 for diffusion). So the 2 features matter because they hold about half of the
attack's change, not because they are special beyond that. The pre-registered control (2 random active features) moves the
activation less, so H3 shows that the attack is *concentrated* in a few features. It does not show more than that.

## 5. The two attacks mostly use the same features

On images that both attacks hit, their top-2 sets share 1.25 features on the main victim and 1.37 on the others.

| Reset in the attacked activation (10 victims) | FGSM undone | Diffusion undone |
|---|---|---|
| The attack's own top 2 | 74% | 93% |
| The other attack's top 2, same image | 68% | 90% |
| The other attack's top 2, another image with the same original and target digit † | 63% | 84% |
| The other attack's top 2, another image with the same target | 24% | 37% |

The paired gain of "same image" over "same original and target" is only 7 points on the 10 victims (supported in 15 and 19 of 30
cases) and 14 to 16 points on the main victim. So both attacks fool the victim largely through the same few features, and those depend mainly on which digit is turned into
which, and only a little on the individual image.

## 6. The same checks on 5 CNNs

`experiments/cnn_generality.py`, `cnn_summary.csv`. The questions were fixed before this run. A value is one feature at one of 16
positions (2,048 per image).

| Mean over 5 CNNs (range) | |
|---|---|
| H1 switched, equal pixel change | +4.9 (3.3 to 6.6), supported in 5 / 5 |
| H1 switched, equal hidden change | +0.4 (−0.2 to 0.8), supported in 0 / 5 |
| Top 8 values shared by the two attacks | 4.0 of 8; 2.1 more than for another image with the same digits (5 / 5) |
| Attacks undone by resetting the attack's own top 8 | FGSM 36%, diffusion 66% |
| ... moving straight back by the same progress towards clean | 38%, 69% |
| ... resetting the other attack's top 8, same image | 31%, 55% |
| ... the other attack's top 8, another image with the same digits | 20%, 29% |

The own, straight-back and other-attack rows use the images both attacks hit (133 to 155 per CNN). The last row uses only those that have a partner
(117 to 142). After rescaling, H1 is still slightly positive in 4 of 5 CNNs.

The pattern is similar: H1 is mostly about size, the chosen values are no better than equal progress straight back, and the attacks
share many of their most-changed values. On the CNN the sharing is more specific to the image, and the attack is spread over more
values: resetting only 2 undoes 13% (FGSM) and 11% (diffusion).

## Limits

One dataset and small networks. The straight-back edit is chosen knowing the clean activation, as the feature reset is. Width-64 victims' SAEs have about 37% dead features, above the 20% gate. Intervals in `cases.csv`
cover images only, and those of the 20-SAE study in `summary.csv` cover the choice of SAE only. Counts out of 30 are cases (3 SAEs
for each of 10 victims), not 30 independent victims. The "other image" is one random partner per image. Sharing features was measured only on images both
attacks hit.

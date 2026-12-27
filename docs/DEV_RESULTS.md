# Dev-batch results (exploratory), Thu 24 Dec 2026

Run by Claude Code on the 200-image dev batch with the frozen settings (`docs/FROZEN_SETTINGS.md`).
**None of this is confirmatory.** No holdout result is used here; the holdout run of 27 Dec is in `results/summary/holdout.md` and
`docs/REPORT_DRAFT.md`. All intervals are 95% percentile bootstrap
(1,000 resamples, seed 0). Sources: `results/attack_features/hypotheses.md`, `results/h4/dev/`, `results/victims/h5/`.

**A caution about order.** `docs/PREREG_DECISIONS.md` asked for choices 1, 3 and 4 to be settled before the dev
analysis was seen. The dev analysis has now been run, so those choices can no longer be made blind to it. Ajay can
still keep the recommendations as they were drafted before the run. They were written before the run, but first
committed a minute after it (commit 7c7d8d0, 14:31), so git cannot prove the order; the text of choices 1, 3 and 4
was not changed after the run. For choice 1 the dev result is the same under both metrics, so the choice does not
change the dev conclusion.

## Attacks at matched size

| | RMSE | targeted success | joint success |
|---|---|---|---|
| Diffusion (start 15, w 8) | 0.237 | 0.770 | 0.550 |
| FGSM (eta 0.28) | 0.238 | 0.785 | 0.520 |

140 of 200 dev images were hit by both, so the paired analysis applies (minimum 30). At this rate about 170 of
the 240 holdout images would be both-hit.

## Is the diffusion attack really "on-manifold"? (`results/manifold/`)

| | clean | FGSM | diffusion | FGSM − diffusion (per image) |
|---|---|---|---|---|
| RMSE to nearest training digit | 0.266 | 0.350 | 0.326 | +0.024 [0.020, 0.028] |
| Denoiser noise-prediction error | 0.352 | 0.403 | 0.355 | +0.048 [0.045, 0.051] |

At the same pixel change, diffusion images stay closer to real digits on both proxies. The denoiser proxy favours
the diffusion attack by construction (it uses the same denoiser); the nearest-neighbour proxy does not.

## SAE checkpoint (bar 0.85)

| layer | clean | diffusion | FGSM |
|---|---|---|---|
| h2 | 0.955 | 0.892 | 0.863 |
| h1 | 0.892 | 0.751 | 0.697 |

h2 passes, so the H1 to H3 tests at h2 stand. **h1 fails** on attacked images, so any h1 results should be at most
secondary, flagged as unreliable.

## H1 to H3 (h2, 140 both-hit images)

| | FGSM − diffusion, mean [95% CI] | dev reading |
|---|---|---|
| H1 L0 (drafted primary) | +0.56 [0.31, 0.80] | supported |
| H1 switched | +0.96 [0.57, 1.33] | supported |
| H2 selectivity (went up) | −0.004 [−0.071, 0.063] | inconclusive |
| H2 interference (went up) | +0.005 [−0.004, 0.014] | inconclusive |
| H3 FGSM: top-2 − random_active | +0.58 [0.50, 0.65] | supported |
| H3 diffusion: top-2 − random_active | +0.60 [0.53, 0.68] | supported |
| H3 FGSM − diffusion | −0.04 [−0.14, 0.06] | no difference |

Robustness (`results/robustness/`): every H1 to H3 decision above is unchanged with SAE seeds 1 and 2 and with
diffusion noise seeds 101 to 104. On a second computer (Linux) the H1 and H3 decisions also hold in all 7 variants, but H2
changes in 4 of 7, because the retrained SAE differs (`results/platform_check/`). Treat H2 as unsettled.

Reading: FGSM changes about one more feature than the diffusion attack does at the same pixel budget (H1).
There is no sign that the features each attack pushes up differ in how class-selective they are, or in how much
they interfere with others (H2). Resetting just the top 2 changed features undoes the attack far better than
resetting 2 random active features, for both attacks equally (H3).

**Added 27 Dec (`results/generality/`):** H1 and H3 hold for 20 SAE seeds and 10 further victims. H1 mostly disappears once both attacks
change the hidden activation equally much. H3 is nearly matched by moving the whole activation back by the same progress towards
clean. The two attacks share 1.25 of their top 2 features. The patterns are similar on 5 CNNs.

## H4: superposition vs relative robustness (30 victims, dev images)

D = robustness to FGSM − robustness to the diffusion attack, regressed on `superposition_score`.

| outcome | slope [95% CI] |
|---|---|
| D | +3.81 [0.55, 5.50]: **contradicted** (predicted negative) |
| robustness to FGSM | −1.63 [−2.35, −0.82] |
| robustness to diffusion | −5.44 [−7.57, −1.54] |

Means by victim type:

| type | superposition_score | robust FGSM | robust diffusion | D |
|---|---|---|---|---|
| w32 | 0.087 | 0.266 | 0.145 | 0.120 |
| w64 | 0.080 | 0.259 | 0.110 | 0.148 |
| w128 | 0.075 | 0.266 | 0.091 | 0.175 |
| w256 | 0.069 | 0.261 | 0.080 | 0.181 |
| w512 | 0.061 | 0.272 | 0.061 | 0.211 |
| L1, w64 | 0.038 | 0.344 | 0.423 | −0.079 |

**Important caveat.** The positive slope comes entirely from the 5 L1 victims. They have the lowest score and are
the only type more robust to diffusion than to FGSM. Across the 25 standard victims alone, the slope of D on the
score is −3.1, which is the predicted direction. But that trend runs together with width: wider victims have
lower scores and are easier to fool with diffusion. This was found after looking. It is not a pre-planned
analysis and must not replace the prereg test. If Ajay wants a standard-victims-only analysis, it has to go into
the prereg **as a secondary analysis**, stated now and labelled as suggested by the dev data. The other choice is
to leave H4 as it is. The holdout readout may well say "contradicted" again.

**Which measure H4 will use (26 Dec).** The reliability study (`results/measure_reliability/`, 120 victims, no
robustness numbers) gave the score a within-type retest of 0.46 at k = 8, below the 0.5 bar of the rule committed
on 24 Dec, so the H4 primary is `participation_ratio_per_width`, with the score secondary (settled by Ajay on 27 Dec, with H4
reported as exploratory). 20 of the 30
victims also fail the prereg's dead-feature gate (> 20% dead SAE features), which flags their score. The dev table
above uses the score; the dev slope on `pr_per_width` was only computed after the holdout run (−1.31 for all victims, −0.59 for the standard ones). See `docs/PREREG_DECISIONS.md` choice 7 for
the direction convention and its caveat.

## H5: adversarial training (width 64, 5 seeds per group)

| | standard | FGSM-trained | difference [95% CI] |
|---|---|---|---|
| superposition_score | 0.080 | 0.062 | −0.018 [−0.022, −0.014]: **supported** |
| participation ratio per width | 0.075 | 0.098 | +0.023 [0.021, 0.025] |
| robustness to FGSM (dev) | 0.26 | 0.78 | +0.52 |
| robustness to diffusion (dev) | 0.11 | 0.76 | +0.65 |

PGD training gives the same picture (score −0.015 [−0.019, −0.011]). Adversarial training worked. It also made
the victims robust to the diffusion attack, which they never saw during training. H5 uses no holdout images. Its
test is over seeds, so this run is effectively its final result, seen before the prereg was final. The README
says EXPLORATORY, and the report should say plainly that H5 was run on 24 Dec, before the prereg commit.

One question to think about for the presentation: `superposition_score` goes down, but the participation ratio per
width goes up, meaning the activations spread over more directions. The two measures do not move together, so
"less superposition" depends on which measure you use.

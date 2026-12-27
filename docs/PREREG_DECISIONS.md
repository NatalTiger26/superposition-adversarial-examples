# Prereg open choices: evidence and recommendations

> **Settled on 27 Dec 2026.** Ajay accepted every recommendation in the table, chose to report H4 as exploratory, and kept H5
> with fresh seeds as its confirmatory run. The text below is the record of the reasoning, unchanged.

For Ajay, to settle the seven open choices in `prereg.md` before committing it (due Fri 25 Dec, 12:00).
Written by Claude Code on Thu 24 Dec. **These are recommendations. Ajay decides.** All evidence is from the
training images and the dev batch. None of it uses the real attacks' effect on features, or any robustness number,
so choosing from it does not bias the hypothesis tests.

Settle choices 1, 3 and 4 **before** looking at `make dev-analysis` output, so the H1 to H3 metrics are fixed before
the FGSM vs diffusion comparison is seen, even on dev.

| # | Choice | Recommendation | Main reason |
|---|---|---|---|
| 1 | H1 breadth metric | `switched` primary, L0 secondary | L0 has a floor under TopK (below) |
| 2 | SAE k | keep 8 | pre-planned, passes every bar, all dev analyses use it; k = 16 does not rescue the score's reliability (below) |
| 3 | H2 features | keep "went up" (as written) | it targets the features pushed toward the target |
| 4 | H3 k and control | keep k = 2 with `random_active` | larger k leaves `random_active` too few features to choose from |
| 5 | L1 weight | keep 0.03 | chosen on 23 Dec from accuracy and sparsity only; changing it now would be informed by the dev H4 result |
| 6 | Minimum both-hit images | keep 30, with the unpaired fallback | it is already a sensible floor; check the hit rates on dev |
| 7 | H4 superposition measure | `pr_per_width` primary, `superposition_score` secondary | the committed rule: the score's `retest_within` is 0.46 at k = 8 (< 0.5); 20 of 30 H4 victims also fail the prereg's dead-feature gate |

## 1. Breadth metric: L0 or `switched`

With TopK (k = 8) at most 16 features can change. L0 counts features whose value moved by more than 0.1; `switched`
counts features that turned on or off. On the placeholder (random noise, so this shows only how the measures
behave, not any attack effect), across the dev sweep:

| RMSE | 0.04 | 0.09 | 0.17 | 0.25 | 0.33 | 0.40 |
|---|---|---|---|---|---|---|
| L0 (h2) | 5.6 | 7.6 | 9.2 | 10.1 | 11.1 | 12.0 |
| switched (h2) | 1.1 | 2.0 | 3.6 | 5.1 | 6.7 | 8.3 |

A barely visible change (RMSE 0.04) already gives L0 = 5.6, because every active feature's value shifts a little.
`switched` starts near 0 and grows in proportion, so it measures "the attack used different features" more directly.
Source: `results/attack_features/placeholder/sweep.csv`.

## 2. SAE k: 8 or 16

Keep k = 8. Evidence (26 Dec): on the notebook victim, k = 8 passes every quality bar (variance explained 0.954,
13% dead, 0.3-point spliced drop), and every dev analysis (H1 to H3, robustness checks, CNN) used it. k = 16 gives
better SAE quality on the 120 reliability victims (dev variance explained 0.991 vs 0.980; dead 29% vs 49%), but it
makes the superposition score *less* reliable, not more (`retest_within` 0.23 vs 0.46, below). So k = 16 would
not change choice 7, and switching after the dev readout would only add a choice made with results in view.

## 3 and 4. Keep as written

H2 on features that went up: the biggest |dz| are often the original class's features turning down, which says
nothing about what the attack pushes toward. H3 at k = 2 with `random_active`: about 10 features are active in either
code, so at k = 8 the random control would reset most of the same features, and the comparison would mean little.

## 5. L1 weight

Keep 0.03. It was chosen on 23 Dec (T5.1), before any attack existed, from clean accuracy and sparsity alone:
zero h2 activations rise from 24% to 61% with no loss of accuracy. 0.1 also keeps accuracy and gives 79% zeros, so
it is a legitimate stronger variant. But the dev H4 readout (24 Dec) showed that the 5 L1 victims decide the sign of
the H4 slope. Changing the L1 weight after seeing that would be a choice made with the outcome in view, which is
exactly what the prereg is meant to prevent. Added 26 Dec.

## 6. Minimum both-hit images

Keep 30. On dev, 140 of 200 images were hit by both attacks (targeted success 0.77 diffusion, 0.785 FGSM), so about
170 of the 240 holdout images should be both-hit, far above 30. The unpaired fallback is very unlikely to be needed.

## 7. H4 superposition measure

**Selection rule, committed before the reliability results were seen (Thu 24 Dec, 14:31 IST, see this commit's timestamp).** The dev-batch
H4 robustness numbers were computed earlier the same afternoon (`results/h4/dev/`), so a measure chosen by looking
at them could be fitted to the outcome. To avoid that, the choice follows this rule, applied to
`results/measure_reliability/summary.csv` at the chosen SAE k:

1. Keep the drafted primary, `superposition_score`, if its `retest_within` is at least 0.5 (two SAEs trained on the
   same victim rank victims of the same type similarly).
2. Otherwise use `pr_per_width` (participation ratio divided by width, no SAE, so no SAE noise) as primary.
3. Whichever is not primary is reported as secondary.

**Result (26 Dec, `results/measure_reliability/`, 120 victims: 20 seeds of each H4 victim type, SAE k = 8 and 16,
two SAE seeds; run on the Mac because the HPC was unreachable).**

| measure (k = 8) | retest | retest_within | width_rho | L1 − standard w64 [95% CI] |
|---|---|---|---|---|
| `superposition_score` | 0.955 | **0.458** | −0.945 | −0.041 [−0.043, −0.039] |
| score × width | 0.983 | 0.458 | +0.980 | −2.62 [−2.75, −2.47] |
| frequent features per width | 0.973 | 0.017 | −0.980 | +0.47 [0.43, 0.50] |
| `pr_per_width` (no SAE) | 1 | 1 | −0.980 | +0.050 [0.048, 0.051] |

At k = 16 the score's `retest_within` is 0.232. **Applying the rule: 0.458 < 0.5, so `pr_per_width` is primary and
`superposition_score` secondary.** Because 0.458 is close to the bar, the study was repeated at k = 8 with two new SAE
seeds (2 and 3) on the same 120 victims (`results/measure_reliability_replicate/`): `retest_within` 0.448. The
outcome of the rule is stable. The two SAEs agree across victim types (`retest` 0.955) mostly because width
dominates, but within a type they rank victims only weakly alike.

**An independent check points the same way.** The prereg's quality gate says that if a retrained victim's SAE has
more than about 20% dead features, "its superposition score is flagged and the participation ratio is used for that
victim". In `results/victims/superposition.csv`, **20 of the 30 H4 victims fail it** (mean dead fraction: width 32
4%, L1 16%, width 64 38%, 128 65%, 256 80%, 512 88%). A 4× dictionary on a wide layer of a 10-class problem leaves
most features unused.

**Direction (must be stated, and it was not before 26 Dec).** H4's decision ("supported if the slope lies below 0:
more superposition means relatively less FGSM robustness") needs to know which way the measure points. Proposed:
higher `pr_per_width` = the activations spread over a larger share of the layer's directions = more superposition.
This is the orientation the code already applies to every candidate (one decision rule for any column), and it
agrees with the score that wider layers have less superposition. **Caveats Ajay should weigh:**
1. This orientation was written down after the dev H4 readout. From the dev type means in `docs/DEV_RESULTS.md`,
   the widest victims have the lowest `pr_per_width` (0.010 at width 512) and the highest D (0.21), and the L1
   victims have a high `pr_per_width` (0.126; only width 32 is higher, 0.147) and the lowest D (−0.08), so the dev
   slope on `pr_per_width` is very likely negative (the predicted direction). The slope itself was not computed.
2. The participation ratio barely changes with width (about 4.7 to 5.3), so for the standard victims
   `pr_per_width` is close to 1/width. Under this measure H4 largely asks whether narrower layers and the L1 victims
   are relatively less robust to FGSM.
3. The two measures disagree on the L1 victims and on adversarial training (H5): both lower the score but raise
   `pr_per_width`.
4. **Toy-model check (26 Dec, `results/toy_measure_check/`, no robustness numbers): neither practical measure tracks
   known superposition.** In the 25 toy models, true superposition rises from 1.0 to 4.8 features per dimension with
   sparsity. The mean squared cosine of the toy's *real* feature directions tracks it (Spearman +0.97). But
   `pr_per_width` of the hidden layer stays at 0.97 to 1.00 (Spearman −0.58, over a tiny range), and the SAE
   superposition score (TopK, dictionary 4× width, k = 2) stays at 0.14 to 0.17 (Spearman −0.39): with 20 dictionary
   directions in 5 dimensions they overlap about as much as random directions would (expected 0.2), whatever the true
   structure. Once a layer has more features than dimensions, its activations fill every dimension
   whether or not features share them. In the victims the participation ratio is about 5 at every width, so
   `pr_per_width` there mostly measures how wide the layer is relative to what the task needs, not superposition.
   Caveat: the toy hidden layer is linear and the task differs.

**Recommendation after the toy check.** The committed rule still selects `pr_per_width`, and the proposal keeps it so
the rule is followed as written. But the evidence now says neither candidate is a good H4 measure: the score is
unreliable within victim types and flagged by the dead-feature gate, and in the one setting where superposition is
known, neither the score nor `pr_per_width` tracks it. **The most honest option is to run H4 as planned with the rule's measure and
report it as exploratory (not confirmatory), stating both problems.** Ajay decides.

A defensible alternative is to keep the rule's choice but label H4 exploratory in the report, because of caveat 1.
That is Ajay's call.

## SAE checkpoint (result)

At the frozen settings (RMSE 0.237), h2 fidelity on attacked images is 0.892 (diffusion) and 0.863 (FGSM): above the
0.85 bar. h1 fails (0.751 and 0.697), so the prereg should name h2 as the only primary layer and treat h1 as
secondary or drop it. Dev results for all hypotheses: `docs/DEV_RESULTS.md`.

# Prereg open choices: evidence and recommendations

For Ajay, to settle the seven open choices in `prereg.md` before committing it (due Fri 25 Dec, 12:00).
Written by Claude Code on Thu 24 Dec. **These are recommendations. Ajay decides.** All evidence is from the
training images and the dev batch. None of it uses the real attacks' effect on features, or any robustness number,
so choosing from it does not bias the hypothesis tests.

Settle choices 1, 3 and 4 **before** looking at `make dev-analysis` output, so the H1 to H3 metrics are fixed before
the FGSM vs diffusion comparison is seen, even on dev.

| # | Choice | Recommendation | Main reason |
|---|---|---|---|
| 1 | H1 breadth metric | `switched` primary, L0 secondary | L0 has a floor under TopK (below) |
| 2 | SAE k | __K_REC__ | __K_REASON__ |
| 3 | H2 features | keep "went up" (as written) | it targets the features pushed toward the target |
| 4 | H3 k and control | keep k = 2 with `random_active` | larger k leaves `random_active` too few features to choose from |
| 5 | L1 weight | keep 0.03 | chosen on 23 Dec from accuracy and sparsity only; changing it now would be informed by the dev H4 result |
| 6 | Minimum both-hit images | keep 30, with the unpaired fallback | it is already a sensible floor; check the hit rates on dev |
| 7 | H4 superposition measure | __M_REC__ | __M_REASON__ |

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

__K_SECTION__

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

__M_SECTION__

## SAE checkpoint (result)

At the frozen settings (RMSE 0.237), h2 fidelity on attacked images is 0.892 (diffusion) and 0.863 (FGSM): above the
0.85 bar. h1 fails (0.751 and 0.697), so the prereg should name h2 as the only primary layer and treat h1 as
secondary or drop it. Dev results for all hypotheses: `docs/DEV_RESULTS.md`.

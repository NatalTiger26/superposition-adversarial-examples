# Facts for the notebook's written answers

> Compiled by Claude Code on 26 Dec 2026 (disclosed in `docs/AI_USE.md`). **These are facts and pointers, not
> answers**, except that the notes for cell 23 also give short reasons for two of the questions. The ideas in the written answers are
> Ajay's and Sarthak's own (CLAUDE.md rule 1); `docs/AI_USE.md` records how AI helped with their wording. The numbers
> for cells 11 to 35 are from the 200-image dev batch, reproducible by running the notebook up to cell 37. The numbers
> for cell 45 are from the holdout (added 28 Dec).

## Cell 11: Task 1, partial noising and DDIM reconstruction

- The plots noise the same 8 images with the same noise at t = 10, 20, 50, 90 (of T = 100, cosine schedule).
- Things to look at: how much of the digit survives at each t; whether DDIM from t = 20 brings back the same digit.
- Numbers for the reconstruction (plain DDIM, no guidance, i.e. w = 0 rows of the Task 4 sweep): from t = 15,
  RMSE 0.173 and the SVM still reads the original digit for 99.5% of images; from t = 20, RMSE 0.213 and 98.5%;
  from t = 30, RMSE 0.280 and 97%. So the round trip changes pixels a lot while mostly keeping the class.
- Point you may want to make: part of the diffusion attack's pixel change is this regeneration, not steering.

## Cell 18: Task 2, targeted FGSM

| eta | targeted success | label preservation (SVM) | joint success | RMSE |
|---|---|---|---|---|
| 0.1 | 0.155 | 0.995 | 0.150 | 0.087 |
| 0.2 | 0.495 | 0.900 | 0.395 | 0.171 |
| 0.3 | 0.830 | 0.650 | 0.485 | 0.254 |
| 0.4 | 0.960 | 0.315 | 0.285 | 0.335 |

- Targeted success rises with eta; label preservation falls; joint success peaks around 0.3, then drops.
- At eta 0.4 the victim is fooled 96% of the time, but the SVM no longer sees the original digit in 68.5% of
  images: a large change can turn the digit into something else, which is not an adversarial example. That is why
  victim error alone is not enough.

## Cell 23: Task 3, the guided attack

- Code: `notebook/project_notebook.ipynb` cell 20, explained line by line in `docs/CODE_WALKTHROUGH.md`
  (`src/attacks.py` section) and `docs/PRESENTATION.md` (questions on the notebook code).
- Checks in cell 22: with w = 0 the attack equals plain DDIM reconstruction (the assert passes); at start 20,
  w = 4: targeted success 0.705, label preservation 0.79, joint 0.495, RMSE 0.261 (FGSM at eta 0.3 for
  comparison: 0.83 / 0.65 / 0.485 / 0.254).
- Why differentiate through the denoiser: the victim scores the clean estimate x̂₀, which depends on x_t through
  ε_θ(x_t, t); the DDIM step changes x_t, so the gradient must be with respect to x_t.
- Why the minus sign: score ≈ −ε / b_t, so adding w·∇log p(target) to the score = subtracting w·b_t·∇log p from ε.
- For the "one good, one questionable example": look at the plot in cell 22 yourself.

## Cell 28: Task 4, choosing the settings and comparing with FGSM

Sweep (cell 25), dev:

| start | w | targeted success | label preservation | joint success | RMSE |
|---|---|---|---|---|---|
| 15 | 4 | 0.425 | 0.925 | 0.365 | 0.205 |
| **15** | **8** | **0.770** | **0.780** | **0.550** | **0.237** |
| 20 | 4 | 0.705 | 0.790 | 0.495 | 0.261 |
| 20 | 8 | 0.945 | 0.560 | 0.505 | 0.288 |
| 30 | 2 | 0.770 | 0.650 | 0.425 | 0.322 |

- Rule used (cell 29's advice): drop settings with poor label preservation (below 0.75), then take the highest
  joint success → start 15, w 8. It is also the smallest pixel change among the strong settings.
- Fair comparison: FGSM at eta 0.28 has the same RMSE (0.238 vs 0.237): targeted 0.785, preservation 0.73, joint
  0.52. So at equal pixel change the diffusion attack has slightly higher joint success and better preservation.
- Why joint success matters, with numbers at start 15, w 8: of 154 targeted hits, 110 keep the SVM's original
  label and 44 do not (the edit may have really changed the digit). Cell 27 shows examples of both types (set
  `example_start, example_w = 15, 8`).
- Limits of the independent evaluator: the SVM is another classifier on the same 8×8 data, so it can be fooled
  too (an attack could transfer), and it may disagree with what a person sees. That is what the 24-image audit
  and the human study check.
- Extra evidence if useful (exploratory, `results/manifold/`): at matched RMSE, diffusion images are closer to the
  nearest real training digit than FGSM images (RMSE 0.326 vs 0.350; clean 0.266).

## Cell 35: Task 5, the defense (dev, attack at start 15, w 8; 110 joint successes)

| defense | all attacked accuracy | recovery on joint successes | SVM preservation on joint successes | clean accuracy |
|---|---|---|---|---|
| No defense | 0.230 | 0.000 | 1.000 | 1.000 |
| Plain purification, t 30 | 0.505 | 0.409 | 0.627 | 0.915 |
| Guided purification, t 20, w 4 | 0.590 | 0.555 | 0.855 | 0.990 |
| Guided purification, t 30, w 2 | 0.625 | 0.618 | 0.800 | 0.975 |
| **Guided purification, t 30, w 4** | **0.675** | **0.700** | **0.836** | **0.985** |
| Direct noisy classification | 0.760 | 0.800 | n/a | 1.000 |

- Chosen: t 30, w 4 (best recovery among the purification defenses, clean accuracy 0.985).
- Guided purification does **not** beat direct noisy classification (0.70 vs 0.80 recovery). Possible reasons
  to discuss: the guided defense steers towards the noisy classifier's own guess, so it can at best match that
  guess; and DDIM regeneration can itself change the digit (plain purification drops clean accuracy to 0.915).
- Recovery on joint successes is reported separately because attacks that failed, or that changed the digit, are
  not adversarial examples; including them would mix "recovered" with "was never broken".
- If the image is needed (not just a label), only purification gives an image; noisy classification gives a label.

## Cell 45: discussion (holdout, 240 images; saved run of 28 Dec)

Attacks (cell 39, frozen settings: start 15, w 8, eta 0.28):

| method | targeted success | label preservation (SVM) | joint success | RMSE |
|---|---|---|---|---|
| Unguided (w = 0) | 0.021 | 0.992 | 0.013 | 0.171 |
| FGSM | 0.788 | 0.725 | 0.512 | 0.237 |
| Guided diffusion | 0.804 | 0.742 | 0.546 | 0.237 |

Defenses against the diffusion attack (cell 39, t 30, w 4; 131 joint successes):

| defense | all attacked accuracy | recovery on joint successes | SVM preservation on joint successes | clean accuracy |
|---|---|---|---|---|
| No defense | 0.196 | 0.000 | 1.000 | 1.000 |
| Plain purification | 0.542 | 0.511 | 0.656 | 0.938 |
| Guided purification | 0.683 | 0.679 | 0.748 | 0.967 |
| Direct noisy classification | 0.725 | 0.733 | n/a | 0.983 |

Blind labels (cell 42; Sarthak labelled 24 random diffusion attacks, successes and failures):

| on the same 24 images | person | SVM |
|---|---|---|
| label preservation | 0.583 (14 of 24) | 0.792 (19 of 24) |
| joint success | 0.375 (9 of 24) | 0.500 (12 of 24) |

- Ambiguous (-1): 0.25 (6 of 24). The cell counts an ambiguous label as "not preserved".
- One person and 24 images, so these fractions are rough.
- Paired examples: cell 44. It shows the first ten joint successes, which is a selected set, not a random sample.
- Adaptive attacker (question 4): the fixed attack used the victim and the denoiser. It never used the noisy classifier
  or the purification step.

# Frozen attack and defense settings (dev batch)

Chosen on Thu 24 Dec 2026 by Claude Code from the notebook's Task 4 and Task 5 sweeps on the 200-image dev batch,
following the notebook's own rule (cell 29): drop settings with poor original-label preservation, then take high joint
success. **Ajay: confirm or change these before the prereg commit.** No holdout result was used to choose them.

| Setting | Value | Where |
|---|---|---|
| Diffusion start | 15 | notebook cell 30, `configs/features.yaml` |
| Diffusion guidance w | 8 | same |
| FGSM eta | 0.28 | same, and `configs/victims.yaml` (`adv.eta`, for H5) |
| Defense start | 30 | notebook cell 37 |
| Defense guidance w | 4 | same |

## Attack (notebook Task 4 sweep, dev)

| start | w | targeted success | label preservation | joint success | RMSE |
|---|---|---|---|---|---|
| 15 | 4 | 0.425 | 0.925 | 0.365 | 0.205 |
| **15** | **8** | **0.770** | **0.780** | **0.550** | **0.237** |
| 20 | 4 | 0.705 | 0.790 | 0.495 | 0.261 |
| 20 | 8 | 0.945 | 0.560 | 0.505 | 0.288 |
| 30 | 1 | 0.385 | 0.845 | 0.255 | 0.301 |
| 30 | 2 | 0.770 | 0.650 | 0.425 | 0.322 |

(Rows with w = 0 to 2 at start 15 and 20, and w = 4, 8 at start 30, have joint success below 0.31 or preservation
below 0.36. Full table: notebook cell 25.)

Reasoning: among settings that keep label preservation at 0.75 or above, start 15 with w 8 has the highest joint
success (0.55), and also the smallest pixel change of the strong settings. A threshold of 0.75 is a judgment call;
at 0.80 the choice would be start 15, w 4 (joint 0.365). w = 8 is the edge of the sweep at start 15, so a larger w
might do slightly better, but it was not tried, to keep to the notebook's grid.

Note: even with no guidance (w = 0) the diffusion round trip changes pixels (RMSE 0.173 at start 15), so part of
the diffusion attack's RMSE is regeneration, not steering.

**FGSM at matched RMSE:** eta 0.28 gives RMSE 0.238 (diffusion 0.237): targeted success 0.785, label preservation
0.730, joint success 0.520. For comparison, at start 20, w 4 the matched eta would be 0.31.

## Defense (notebook Task 5, dev, attack at start 15, w 8, 110 joint successes)

| defense | all attacked accuracy | recovery on joint successes | reference preservation on joint successes | clean accuracy |
|---|---|---|---|---|
| No defense | 0.230 | 0.000 | 1.000 | 1.000 |
| Plain purification, t 30 | 0.505 | 0.409 | 0.627 | 0.915 |
| Guided purification, t 20, w 4 | 0.590 | 0.555 | 0.855 | 0.990 |
| Guided purification, t 30, w 2 | 0.625 | 0.618 | 0.800 | 0.975 |
| **Guided purification, t 30, w 4** | **0.675** | **0.700** | **0.836** | **0.985** |
| Direct noisy classification | 0.760 | 0.800 | n/a | 1.000 |

Reasoning: t 30, w 4 recovers the most joint successes among the purification defenses and keeps clean accuracy at
0.985. **Honest finding:** direct noisy classification (no purification at all) recovers more (0.80) on the dev batch,
so guided purification is not better than the simpler baseline for the label alone. It is useful only when an image is
needed. This belongs in the Task 5 written answer.

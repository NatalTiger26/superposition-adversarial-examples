# A third superposition measure, checked in the toy model (exploratory)

> Script: `experiments/effective_features.py`, 27 Dec 2026. The rule below was fixed before any number was seen. A code review then showed that
> one SAE seed per toy model was not enough, so the table uses 5 and the rule applies to the median.

Neither H4 measure tracks superposition in the toy model (`results/toy_measure_check/`). Bereska et al. (2025) propose counting
*effective features*: the exponential of the entropy of each SAE feature's share of the total activation, divided by the number
of neurons (above 1 means superposition). We computed it on the same 25 toy models, where the true number of features per dimension
is known, with three SAEs (dictionary 8x the width).

| Features per dimension (true) | L1 SAE, their settings | L1 SAE, activations rescaled | our TopK SAE |
|---|---|---|---|
| 1.0 | 0.90 | 0.87 | 4.93 |
| 2.0 | 2.00 | 2.00 | 4.21 |
| 2.7 | 2.09 | 1.95 | 3.27 |
| 3.9 | 3.06 | 2.01 | 4.35 |
| 4.8 | 3.00 | 2.09 | 4.04 |
| **Spearman, 25 models: median (range over 5 SAE seeds)** | **0.81** (0.69 to 0.87) | **0.42** (0.37 to 0.72) | **−0.30** (−0.44 to −0.01) |

**Rule:** use a variant on the victims only if its Spearman correlation is at least 0.9. None reaches it, so the victims were not
measured, and H4 stays exploratory without a validated measure.

**Reading.** With the L1 SAE this measure is clearly better than our two H4 measures (−0.58 and −0.39): it separates "none" from
"some" superposition, but does not order the two highest levels. It fails with our TopK SAE, whose fixed number of active features
spreads the activation over the dictionary. The paper reports a correlation of 0.94 over 100 toy models with other sparsities and
feature importances, so the two numbers are not directly comparable. We did not tune the SAE to reach the bar.

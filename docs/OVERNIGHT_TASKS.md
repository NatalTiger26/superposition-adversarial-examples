# Overnight tasks (night of Wed 23 Dec 2026)

Work through these **in order**. Each task has a "Done when" line. When a task is done, change its `[ ]` to `[x]`, commit, and add a short entry to `docs/MORNING_REPORT.md`. If a task is blocked after a genuine attempt, mark it `[blocked]`, write the reason and what you tried in the morning report, and move on to the next task. Do not get stuck on one task for more than about an hour.

Follow every rule in `CLAUDE.md`, especially hard rule 1: **never implement `targeted_fgsm`, `attack_predictor` or `defense_predictor`, or working equivalents.**

Run `date` at the end of each task and record the time in the morning report.

---

## Phase 0. Setup

- [ ] **T0.1 Branch and first commit.** First check that `git config user.name` prints `Ajay Sharma` and that `.claude/settings.json` exists (both created by `scripts/setup.sh`). If not, stop and report. Create and switch to branch `overnight/2026-12-23`. Commit the existing uncommitted project files (README.md, CLAUDE.md, docs/, prereg.md, pyproject.toml, Makefile, .claude/settings.json, .gitignore, notebook/, scripts/) as one commit: `Add project context, plan and docs`. Do not commit anything in `reference/`.
  - Done when: `git log` shows the commit on the branch, authored by Ajay Sharma, with no Claude trailer.
- [ ] **T0.2 Environment.** `uv sync` with Python 3.12. Confirm `torch`, `numpy`, `scikit-learn`, `matplotlib`, `pandas`, `scipy`, `pyyaml`, `pytest`, `nbformat` import. Add `src/__init__.py`, `tests/__init__.py`.
  - Done when: `uv run python -c "import torch, sklearn; print(torch.__version__)"` works and `uv run pytest -q` runs (zero tests is fine at this point).

## Phase 1. Faithful reproduction of the notebook's given code

- [ ] **T1.1 `src/models.py`.** Reproduce the notebook's given setup exactly: data loading and split, `eligible`, `dev_idx`, `holdout_idx`, targets for each image as the notebook defines them, `get_batch`, the victim, denoiser, noisy classifier and SVM judge with the embedded weights. Parse the weights from the notebook file rather than copying the 540 KB string into source. Expose a single `load_all()` that returns everything in a small dataclass.
  - Done when: `tests/test_models.py` executes the notebook's given cells (2, 4, 6, 8 of the reference notebook, with plotting turned off, for example by setting the matplotlib backend to Agg and stubbing `plt.show` and `display`) in a separate namespace, and checks that `src/models.py` gives identical victim, noisy-classifier and judge accuracies, identical `dev_idx` and `holdout_idx`, and identical targets. The notebook file has no saved outputs, so executing its given cells is the reference. Record the numbers in the morning report.
- [ ] **T1.2 `src/diffusion.py`.** The schedule (`T`, `a`, `b`), `time_features`, `forward_noise`, `gaussian_like`, `extract`, and `ddim` exactly as given. Add `ddim_differentiable`, identical but without `@torch.no_grad()`, for later adaptive or gradient-based use. The guidance itself is graded code, so the sampler only accepts a `predict_eps` callable.
  - Done when: a test confirms that `ddim` with the plain denoiser matches the notebook's own `ddim` run on the same inputs (start 20, `gaussian_like` with seed 100) to `assert_close` tolerance, and that the differentiable version gives identical output.
- [ ] **T1.3 `src/attacks.py`.** Stubs for `targeted_fgsm(x, target, eta)`, `attack_predictor(target, w)`, `diffusion_attack(x, target, start, w, seed=100)` (this wrapper is given in the notebook and may be written, but it calls the stub `attack_predictor`), and `defense_predictor(guessed_label, w)`. The three graded functions raise `NotImplementedError("Ajay implements this from the notebook")`. Add the given `defense_init`, `purify` and `evaluate_defense` wrappers exactly as in the notebook. Add `random_sign_perturbation(x, eta, seed)`, clearly labelled as a **pipeline-testing placeholder, not an attack**, and `attack_metrics` exactly as given.
  - Done when: tests confirm the stubs raise `NotImplementedError` and the placeholder returns the right shape, clipped to [-1, 1].

## Phase 2. Layer 1: toy model of superposition

- [ ] **T2.1 `src/toy.py`.** The Elhage et al. (2022) toy model: `n=20` features, `m=5` hidden, feature importance `I_i = 0.9**i`, sparsity S in {0, 0.7, 0.9, 0.97, 0.99}, `x_hat = ReLU(W.T @ W @ x + b)`. Training loop with importance-weighted MSE. Metrics: `W.T W`, feature norms, and feature dimensionality `D_i = ||W_i||^2 / sum_j (W_i_hat . W_j)^2`.
- [ ] **T2.2 Toy attack.** For a target feature i active in an input: PGD on an L-infinity ball of radius epsilon with `delta_i = 0` (the target feature is never touched), maximising `|x_hat_i(x + delta) - x_hat_i(x)|`. Vulnerability = mean absolute change at fixed epsilon. Sweep epsilon in {0.05, 0.1, 0.2}. Several seeds.
- [ ] **T2.3 `experiments/toy_superposition.py` + `make toy`.** Train all sparsities with 5 seeds, save CSV to `results/toy/`, and save figures: `W.T W` heatmaps per sparsity, and vulnerability vs sparsity with seed error bars. Write `results/toy/README.md` with a 1-paragraph plain-language result.
  - Done when: `make toy` runs in a few minutes on CPU and produces the CSV, figures and README. A test covers the dimensionality formula on a hand-built W.

## Phase 3. Layer 2: SAEs on the victim

- [ ] **T3.1 `src/sae.py`.** TopK SAE: `z = TopK(W_enc (a - b_dec) + b_enc)`, `a_hat = W_dec z + b_dec`, unit-norm decoder columns (renormalise after each step). Default dictionary 4× the layer width, k=8. Training loop with MSE. Track dead features (never active on a held-out set). Optional: simple dead-feature resampling.
- [ ] **T3.2 Activation capture.** `get_activations(victim, x, layer)` for both hidden layers (after the nonlinearity) using forward hooks or by splitting the `nn.Sequential`. Shape-checked.
- [ ] **T3.3 Quality checks.** Variance explained (1 − FVU), dead fraction, and spliced accuracy: the victim's accuracy when layer activations are replaced by `a_hat`, and with `a_hat + (a - a_hat)` as a sanity check (must equal the original accuracy exactly).
- [ ] **T3.4 `experiments/train_sae.py` + `make sae`.** Train on victim activations of the **training** images. Report quality per layer and a small sweep of k in {4, 8, 16} and dictionary multiplier in {2, 4, 8}. Save to `results/sae/`. Pick a default and justify it in the README there.
  - Done when: quality numbers are saved, and `results/sae/README.md` states whether the rough bar from the guide is met (variance explained about 85% or more, dead below about 20%, spliced-accuracy drop a few points at most). If it isn't met, say so plainly.
- [ ] **T3.5 Feature visualisation.** For each feature: the top-activating training digits (grid) and the input gradient of the feature activation as an 8×8 image. Save a contact sheet of the 32 most active features to `results/sae/figures/`.

## Phase 4. Metrics (`src/metrics.py`)

- [ ] **T4.1 Implement and unit-test** with synthetic data where the answer is known:
  - `breadth(dz, thresh)` → L0 and Gini of |dz|
  - `selectivity(acts, labels, target)` → per-feature `(mu_tar - mu_rest)/(mu_tar + mu_rest)`, safe for zero activations
  - `interference(W_dec, changed_idx, target_feats, top=10)` → max cosine between changed features' decoder columns and the 10 most target-selective features
  - `causal_recovery(victim, sae, layer, x_adv, x_clean, k, control="random", seed)` → reset the top-k changed features to their clean values, decode, add the error term `a - a_hat` of the attacked activation, run the rest of the victim, and return the fraction whose prediction returns to the original label, plus the same for k random features
  - `sae_fidelity(sae, acts)` → variance explained on a given batch (used for clean vs perturbed inputs)
  - `superposition_score(W_dec, freq, min_freq)` → mean squared cosine between decoder columns of features active at least `min_freq`
  - `participation_ratio(acts)` → `(sum lambda)^2 / sum lambda^2` of the activation covariance (SAE-free check)
  - `bootstrap_ci(values, n=1000, seed)` → percentile interval
  - Done when: each function has at least one test with a hand-checkable answer, and all pass.
- [ ] **T4.2 `experiments/attack_features.py`.** End-to-end pipeline on the **dev batch only**: clean vs perturbed images → activations → SAE → all metrics above, at matched RMSE. Takes `--attack` with choices `placeholder`, `fgsm`, `diffusion`. Only `placeholder` works until Ajay adds his functions. The other two must fail with a clear message pointing to `src/attacks.py`. Save to `results/attack_features/<attack>/`.
  - Done when: `uv run python experiments/attack_features.py --attack placeholder` runs end to end and writes CSV plus figures. Mark the outputs as placeholder results, not findings.

## Phase 5. Layer 2 victims for H4 and H5

- [ ] **T5.1 `src/victims.py`.** Retrain MLP victims with the notebook's architecture but second-hidden-layer width in {32, 64, 128, 256, 512}, plus an L1-activation-penalty variant at the original width. Same data split. 5 seeds each. Save checkpoints to `checkpoints/` (gitignored) and a CSV of clean accuracies to `results/victims/`. Also write the adversarial-training script `experiments/adv_train.py`, which imports `targeted_fgsm` from `src/attacks.py` and fails cleanly until it exists. **Do not run adversarial training with a self-written FGSM.**
- [ ] **T5.2 Superposition per victim.** Train one SAE per victim (dictionary = 4× layer width, same k) and compute `superposition_score` and `participation_ratio`. Save CSV and one figure.
  - Done when: `results/victims/` holds accuracies and both superposition measures for all widths and seeds.

## Phase 6. Engineering and docs

- [ ] **T6.1 `Makefile`** with targets `sync`, `test`, `toy`, `sae`, `victims`, `features` (placeholder), `all`, and `reproduce` (everything that can run now).
- [ ] **T6.2 `prereg.md`.** Tidy the draft. Make each hypothesis specify its metric, comparison, test and decision rule, using the functions you implemented. Keep the DRAFT banner. Ajay finalises it.
- [ ] **T6.3 `docs/CODE_WALKTHROUGH.md`.** For every file in `src/` and `experiments/`: what it does, each function's inputs and outputs with shapes, and the 2 or 3 questions an examiner is most likely to ask about it, with short answers. This matters for the presentation.
- [ ] **T6.4 `docs/AI_USE.md`.** List every file or function written tonight.
- [ ] **T6.5 `docs/MORNING_REPORT.md` final summary.** Top section: what is done, headline numbers (SAE quality, toy model result), what failed or is blocked, decisions you made that Ajay should check, and an exact "Next steps" list split into Ajay and Sarthak (see `docs/PLAN.md`).
- [ ] **T6.6 Push.** `uv run pytest -q` passes. Push the branch: `git push -u origin overnight/2026-12-23`. Do not merge into `main`.

---

## Stretch tasks (only if everything above is done or blocked)

- [ ] **S1** `src/victims.py`: a small CNN victim on the 8×8 digits (2 conv layers + linear head, ≥ 95% clean accuracy), plus a conv SAE on per-position channel vectors of the last conv layer. (Sarthak owns this in the plan, so keep it simple and leave notes for him.)
- [ ] **S2** `site/build.py`: a script that exports SAE features to JSON (top activations as small base64 PNGs, selectivity) and writes one static `site/index.html` feature browser.
- [ ] **S3** `study/app.py`: a Gradio blind labelling app skeleton (one image at a time, digits 0 to 9 or "unclear", labels appended to CSV, shuffled set from `study/items.csv`). Leave the image set empty until real attacks exist.

# Code walkthrough

A plain-language guide to every file in `src/` and `experiments/`, for presentation prep. For each file: what it
does, each function's inputs and outputs with shapes, and the questions an examiner is most likely to ask, with
short answers. B is a batch size, N a dataset size, F the SAE dictionary size, d a layer width.

Read alongside the code. If an answer here does not match the code, the code wins: fix this file.

**How the pieces fit.** `models.py` and `diffusion.py` reproduce the notebook. `attacks.py` holds the notebook's
attack/defense code, including the three notebook exercises. `activations.py` reads the victim's hidden
layers, `sae.py` learns features from them, and `metrics.py` measures how attacks change those features. `toy.py`
is the Layer 1 toy model. `victims.py` retrains victims with more or less superposition. Each script in
`experiments/` produces one set of results in `results/`.

---

## src/diffusion.py

The notebook's noise schedule, time features and DDIM sampler, copied unchanged (cells 2, 4, 10), plus a copy of
DDIM that keeps gradients.

| Name | Inputs | Output |
|---|---|---|
| `T`, `a`, `b` | | `T = 100`; `a`, `b` tensors (101,): `a[t] = sqrt(abar_t)`, `b[t] = sqrt(1 - abar_t)`, cosine schedule |
| `gaussian_like(x, rng)` | x any shape, numpy Generator | standard normal noise, same shape as x |
| `time_features(t)` | t (B,) long | (B, 11): t/T, 5 sines, 5 cosines |
| `time_input(x, t)` | x (B, 64), t (B,) | (B, 75) |
| `forward_noise(x, t, eps)` | x (B, 64), int t, eps (B, 64) | x_t = a_t x + b_t eps, (B, 64) |
| `extract(values, t)` | values (101,), t (B,) | (B, 1), one coefficient per image |
| `ddim(predict_eps, initial, start, nsteps=20)` | function (x_t, t) -> eps, initial (B, 64), int start | images at t = 0, (B, 64), no gradients |
| `ddim_differentiable(...)` | same | same values, but gradients can flow |

**Q: What does one DDIM step do?** Estimate the clean image x0 = (x_t − b_t ε̂)/a_t, clip it to [−1, 1], recompute the
noise that matches the clipped x0, then jump to the smaller time s: x_s = a_s x0 + b_s ε̂. No fresh noise is added,
so the process is deterministic.

**Q: Why does the sampler take a `predict_eps` function?** The attack and the defense only change which noise
prediction is used. Plain denoiser gives reconstruction; a guided predictor gives the attack or defense. The sampler
itself never changes.

**Q: Why a differentiable copy?** `ddim` has `@torch.no_grad()`, so no gradient can pass through it. An adaptive
attack on the whole purification pipeline would need gradients through DDIM. A test checks both versions give
identical outputs.

## src/models.py

Reproduces the notebook's data, split and four models exactly. The weights are read out of the notebook file.

| Name | Inputs | Output |
|---|---|---|
| `find_code_cell(notebook_path, marker)` | path, string | source of the first code cell containing the marker |
| `read_weights(notebook_path)` | path | dict name -> numpy array (`victim_0` = first weight matrix, `victim_1` = first bias, ...) |
| `mlp(widths)` | list like [64, 96, 64, 10] | `nn.Sequential` of Linear layers with ReLU between them |
| `load_network(widths, weights, name)` | | frozen MLP in eval mode with the notebook's weights |
| `load_data()` | | X (1797, 64) in [−1, 1], Y (1797,), train (1347,), test (450,) indices |
| `accuracy(pred, y)` | (B,), (B,) | float |
| `NotebookSetup` | dataclass | X, Y, train, test, D, V, C, ref, eligible, dev_idx, holdout_idx, plus methods below |
| `.victim(x)`, `.denoiser(x, t)`, `.noisy_classifier(x, t)` | x (B, 64), t (B,) | logits (B, 10) / noise (B, 64) / logits (B, 10) |
| `.predict_v(x)`, `.predict_ref(x)` | x (B, 64) | predicted digits (B,) |
| `.get_batch(indices)` | (B,) | x (B, 64), y (B,), target (B,) = the victim's top wrong class |
| `load_all()` | | `NotebookSetup` |

**Q: How do you know it matches the notebook?** `tests/test_models.py` executes the notebook's own given cells
(2, 4, 6, 8) in a separate namespace with plotting switched off, then checks the data, split, weights, all three
accuracies (victim 0.9778, noisy classifier 0.9756, SVM 0.9911), `eligible`, `dev_idx`, `holdout_idx` and every
target are identical.

**Q: Why are the weight matrices transposed when loaded?** They were saved as (in, out). PyTorch's `nn.Linear` stores
(out, in). The notebook does the same `.T`.

**Q: What are `eligible`, `dev_idx` and `holdout_idx`?** Eligible = test images both the victim and the SVM get right
(440), so we never count errors that existed before the attack. 200 are drawn with a fixed seed (71) for the dev
batch, used for all choices. The other 240 are the holdout, used once at the end.

## src/attacks.py

The notebook's attack and defense code. The three notebook exercises (Tasks 2, 3, 5) and PGD are written here
(by Claude Code at Ajay's request, 24 Dec, disclosed in `docs/AI_USE.md`); notebook cells 13, 20 and 32 hold the
same lines with the networks as notebook globals.

| Name | Inputs | Output |
|---|---|---|
| `log_prob_of(logits, labels)` | logits (B, 10), labels (B,) | scalar: sum over images of log p(label) |
| `targeted_fgsm(x, target, eta, victim)` | x (B, 64), target (B,), float, victim | (B, 64) |
| `targeted_pgd(x, target, eta, steps, step_size, victim)` | | (B, 64), within eta of x (H5 secondary) |
| `attack_predictor(target, w, victim, denoiser)` | target (B,), float | function (x_t, t) -> guided noise (B, 64) |
| `defense_predictor(guessed_label, w, denoiser, noisy_classifier)` | (B,), float | function (x_t, t) -> guided noise (B, 64) |
| `diffusion_attack(x, target, start, w, victim, denoiser, seed=100)` | | edited images (B, 64) |
| `defense_init(received, start, noisy_classifier, seed=199)` | received (B, 64) | noisy start (B, 64), guessed labels (B,) |
| `purify(received, start, w, denoiser, noisy_classifier)` | | purified (B, 64), guesses (B,) |
| `evaluate_defense(adv, clean, y, target, start, w, m)` | | DataFrame, plain (B, 64), guided (B, 64), joint-success mask (B,) |
| `predict_v(victim, x)`, `predict_ref(ref, x)` | | digits (B,) |
| `attack_metrics(edited, original, y, target, victim, ref)` | | dict: targeted success, label preservation, joint success, RMSE |
| `random_sign_perturbation(x, eta, seed)` | x (B, 64) | (B, 64): x ± eta per pixel, clipped. **Not an attack**, a pipeline placeholder |

**The three exercises, line by line.**

- `targeted_fgsm`: make a copy of x that tracks gradients; `log_prob_of(victim(x_in), target)` is the sum over the
  batch of log p_V(target | x); `torch.autograd.grad` gives its gradient with respect to the image only (weights are
  untouched); return `clamp(x_in + eta * sign(gradient), -1, 1)`, detached.
- `attack_predictor`: returns `predict_eps(xt, t)` for `ddim`. With w = 0 it is the plain denoiser. Otherwise, under
  `torch.enable_grad()` (ddim runs with gradients off): predict the noise `ep`, form the clean estimate
  `x0 = clamp((xt - b_t ep) / a_t)`, take log p_V(target | x0), differentiate with respect to **xt** (through x0 and
  the denoiser), and return `ep - w b_t gradient`, detached.
- `defense_predictor`: the same shape, but the classifier is the noisy-image classifier C, applied to xt directly,
  with the **guessed** label; the denoiser runs under `no_grad` because no gradient goes through it.
- `targeted_pgd`: repeat a small FGSM step, then project back into the box |x_adv - x| <= eta and into [-1, 1].

**Q: Why sum the log probabilities, not average?** The images are independent, so the gradient of the sum with
respect to image i is exactly that image's own gradient. Averaging would divide every gradient by B (harmless for
FGSM's sign, but it would shrink the diffusion correction).

**Q: Why a plus sign in FGSM but a minus sign in the guided noise?** FGSM moves the image up the target's log
probability. In diffusion, the score is about -eps / b_t, so adding w times the gradient to the score means
subtracting w b_t times the gradient from the noise prediction. Both push toward the target.

**Q: Why differentiate with respect to x_t and not x0 in the attack?** DDIM updates x_t. The victim only makes sense
on clean images, so we score x0_hat, but the change has to be expressed for x_t, and x0_hat depends on x_t through
the denoiser, so the gradient must flow through the denoiser.

**Q: Why no clean-image estimate in the defense?** C was trained on noisy images, so log p_C(guess | x_t, t) is
already a function of x_t. This is the exact classifier guidance from the lecture.

**Q: Why are the networks arguments instead of globals?** So the same attack code runs on the notebook victim, the
retrained width-sweep victims (H4), the adversarially trained victims (H5) and the CNN.

**Q: What is joint success and why is it the metric that matters?** The victim predicts the wrong target **and** the
independent SVM still sees the original digit. Fooling the victim by actually turning a 3 into an 8 is not an
adversarial example.

**Q: Why does the placeholder exist?** So the whole feature-analysis pipeline could be built and tested before the
real attacks existed. Its outputs are labelled "PLACEHOLDER RESULTS, NOT FINDINGS".

## src/activations.py

Reads hidden activations by slicing the victim's `nn.Sequential`.

| Name | Inputs | Output |
|---|---|---|
| `LAYER_END` | | `{"h1": 2, "h2": 4}`: modules up to and including each hidden ReLU |
| `layer_width(victim, layer)` | | int (96 for h1, 64 for h2 of the notebook victim) |
| `get_activations(victim, x, layer)` | x (B, 64) | (B, d_layer), after the ReLU, gradients kept |
| `run_from_layer(victim, acts, layer)` | acts (B, d_layer) | logits (B, 10) |
| `collect(victim, x, layer, batch=512)` | x (N, 64) | (N, d_layer), no gradients |

**Q: Why slice the Sequential instead of using hooks?** Slicing gives two plain functions: "up to the layer" and "the
rest". That lets us both read activations and replace them (SAE splicing, causal recovery). A test checks that the
two halves give back the victim's own logits.

**Q: Why read after the ReLU?** That is what the next layer actually receives, and it is non-negative, like the SAE codes.

## src/sae.py

TopK sparse autoencoder, its training loop and quality checks.

| Name | Inputs | Output |
|---|---|---|
| `TopKSAE(d, n_features, k)` | | parameters W_enc (F, d), b_enc (F,), W_dec (d, F), b_dec (d,) |
| `.pre_activation(a)` | a (B, d) | (B, F) = (a − b_dec) W_encᵀ + b_enc |
| `.encode(a)` | a (B, d) | z (B, F), at most k non-zero, all ≥ 0 |
| `.decode(z)` | z (B, F) | a_hat (B, d) = z W_decᵀ + b_dec |
| `.forward(a)` | a (B, d) | (a_hat, z) |
| `.normalize_decoder()` | | rescales each column of W_dec to length 1 |
| `train_sae(acts, n_features, k, steps=10000, ...)` | acts (N, d) | (trained SAE, loss history) |
| `resample_dead(sae, acts, dead, generator)` | dead (F,) bool | points dead features at badly reconstructed inputs |
| `variance_explained(a, a_hat)` | (N, d), (N, d) | float, 1 − FVU |
| `feature_frequency(z)` | (N, F) | (F,) firing rates |
| `dead_fraction(z)` | (N, F) | float |
| `spliced_accuracy(victim, sae, x, y, layer)` | | dict: original, spliced (a → a_hat), spliced_with_error (a_hat + (a − a_hat)) |
| `save_sae`, `load_sae`, `checkpoint_path` | | file helpers (`checkpoints/` is gitignored) |

Training: Adam (lr 1e-3, batch 256), squared error, decoder columns renormalised after every step, dead-feature
resampling every 250 steps, then a linear learning-rate decay to 0 over the last 30% of steps.

**Q: What does TopK do and why use it instead of an L1 penalty?** It keeps the k largest pre-activations and zeroes the
rest, so every input uses exactly (at most) k features. Sparsity is set directly. There is no L1 coefficient to tune,
and no L1 shrinkage of the feature values.

**Q: Why unit-norm decoder columns?** Otherwise the SAE could make z small and the columns long, and the size of a
feature would be split between the two. With unit columns, z_j alone says how much feature j is present, and
cosines between columns are meaningful.

**Q: How do you know the SAE is good enough?** Variance explained on the dev batch (0.954 at h2), dead features (13%
on dev, 7% on training images) and spliced accuracy (drops 0.3 points). All meet the guide's bars. `a_hat + (a − a_hat)`
must give exactly the original accuracy: that checks the splicing code itself.

**Q: Why the learning-rate decay and resampling?** Without them about 22% of features ended up dead, because rarely
used features flicker on and off. Resampling revives dead features. The decay lets them settle. This was a tuning
choice made on the dev batch, and it is reported. One simplification: a resampled feature keeps its old Adam
optimiser state (the running gradient averages). Some implementations reset it. With 250 steps between resamplings
the old state fades quickly, so we kept the code simple.

## src/metrics.py

Everything we measure. `dz = z(x_adv) − z(x_clean)`, shape (B, F).

| Name | Inputs | Output | Meaning |
|---|---|---|---|
| `gini(values)` | (B, n) ≥ 0 | (B,) | 0 = spread evenly, (n−1)/n = all in one entry |
| `breadth(dz, thresh)` | (B, F), float | dict l0 (B,), gini (B,) | how many features changed, how concentrated |
| `selectivity(acts, labels, target)` | (N, F), (N,), int | (F,) in [−1, 1] | (μ_tar − μ_rest)/(μ_tar + μ_rest), 0 if both are 0 |
| `top_changed(dz, k)` | (B, F), int | (B, k) indices | largest \|dz\| |
| `interference(W_dec, changed_idx, target_feats, top=10)` | (d, F), (n,), (F,) | (n,) | max cosine between each changed feature and the 10 most target-selective features (not itself) |
| `causal_recovery(victim, sae, layer, x_adv, x_clean, k, control, seed)` | | dict top, control, per-image bools | reset top-k changed features, keep the error term, does the prediction come back? |
| `sae_fidelity(sae, acts)` | (N, d) | float | variance explained on this batch |
| `superposition_score(W_dec, freq, min_freq)` | (d, F), (F,), float | float | mean squared cosine between frequent features' directions |
| `participation_ratio(acts)` | (N, d) | float in [1, d] | (Σλ)² / Σλ² of the covariance |
| `bootstrap_ci(values, n, seed)` | (N,) | (low, high) | percentile interval of the mean |
| `bootstrap_diff_ci(a, b, n, seed)` | two 1-D arrays | (low, high) | interval of mean(a) − mean(b), independent groups |

**Q: Why keep the error term in causal recovery?** The SAE does not reconstruct activations perfectly. If we decoded
without the error term, part of the change in the prediction would come from the reconstruction error, not from the
features we reset. Adding back `a − a_hat` of the attacked activation means only the chosen features change.

**Q: What is the random control and why two kinds?** `random` resets k features from the whole dictionary. Most of
those are zero in both images, so resetting them does nothing, a weak control. `random_active` resets k features
among those active in either code, a fair comparison. With k = 8 it covers most active features, so small k is the
informative comparison. To pick random active features, every feature gets a random score in [0, 1); inactive
features get 2 added, so after sorting all active features come first in random order, and the first k are taken.

**Q: What does the superposition score measure, and what is the participation ratio for?** If the frequent features'
directions overlap, their squared cosines are large: the layer packs features into shared directions. Because this
depends on SAE settings, the participation ratio is an SAE-free cross-check: how many directions the activations
effectively spread over.

**Q: Why is selectivity safe for zero activations?** If a feature never fires, μ_tar + μ_rest = 0 and the ratio would
be 0/0. We return 0 in that case.

## src/toy.py

The Elhage et al. (2022) toy model of superposition and an attack that can only work through interference.

| Name | Inputs | Output |
|---|---|---|
| `importances(n, decay)` | | (n,) = 0.9^i |
| `sample_features(batch, sparsity, generator)` | | (B, 20): each feature 0 with probability S, else U[0, 1) |
| `ToyModel` | | W (5, 20), b (20,); `forward(x)` (B, 20) -> ReLU(x Wᵀ W + b) (B, 20) |
| `train_toy(sparsity, seed, steps=5000)` | | (model, final loss) |
| `gram(W)` | (m, n) | (n, n) = WᵀW |
| `feature_norms(W)` | | (n,) |
| `feature_dimensionality(W)` | | (n,): D_i = ‖W_i‖² / Σ_j (Ŵ_i · W_j)² |
| `features_per_dimension(W)` | | float ‖W‖²_F / m |
| `attack_feature(model, x, i, eps, steps=50)` | x (B, 20) | (B,) largest \|change in x̂_i\| |
| `vulnerability(model, sparsity, eps, n_inputs=200, seed)` | | (n,) mean change per target feature |
| `seeds_mean_and_interval(values)` | per-seed values | (mean, low, high), mean ± 1.96 SE |

**Q: What does the attack do and why can it only work through superposition?** It changes every input feature except
the target i (δ_i = 0), by at most ε each, to move x̂_i as much as possible. x̂_i = ReLU(Σ_j (W_i · W_j) x_j + b_i).
Because x_i never changes, x̂_i can only move through other features j with W_i · W_j ≠ 0, which is interference.
Without superposition the represented features are orthogonal and the change is about 0.

**Q: Why two ascents (up and down)?** The objective |change| is flat at δ = 0 (its gradient there is 0), so a single
ascent from 0 would not move. Pushing x̂_i up and down separately and keeping the larger change avoids that.

**Q: What did you find?** Vulnerability rises with sparsity, from 0.012 at S = 0 to 0.297 at S = 0.99 (ε = 0.1), and
tracks features per dimension with Spearman ρ = 0.98 over 25 models.

**Q: Why is the mean of D_i always about 0.25?** The D_i add up to about m = 5 (dimensions are shared out), so the mean
over 20 features is about 5/20. The mean over represented features is the informative number.

## src/victims.py

Retrained MLP victims 64 → 96 → width → 10 for H4 and H5.

| Name | Inputs | Output |
|---|---|---|
| `make_victim(width)` | | untrained `nn.Sequential` |
| `train_victim(x, y, width, seed, l1=0, epochs=100, batch=64, lr=1e-3, make_adversarial=None)` | x (N, 64), y (N,) | (model, loss per epoch) |
| `accuracy(model, x, y)` | | float |
| `victim_name`, `save_victim`, `load_victim` | | file helpers |

**Q: How does the L1 variant reduce superposition?** It penalises `mean(|h2|)`, so the network learns sparser h2
activations (61% zeros vs 24%). Sparser, more dedicated units are expected to share directions less.

**Q: Is adversarial training implemented here?** Only the training loop. `make_adversarial` is a function passed in
from `experiments/adv_train.py`, which calls `targeted_fgsm`. Each batch uses half clean and half adversarial
loss, with targets = the model's current top wrong class.

**Q: Why not compare these victims to the notebook victim?** We do not know the notebook victim's training recipe.
All retrained victims share our recipe, so they are compared with each other.

### CNN victim (stretch S1, in `src/victims.py` and `src/activations.py`)

| Name | Inputs | Output |
|---|---|---|
| `make_cnn()` | | untrained `nn.Sequential`: Unflatten → Conv(1→16, 3×3, pad 1) → ReLU → MaxPool(2) → Conv(16→32, 3×3, pad 1) → ReLU → Flatten → Linear(512→10). Takes flat images (B, 64) |
| `train_cnn(x, y, seed, epochs=60, batch=64, lr=1e-3)` | x (N, 64), y (N,) | (model in eval mode, loss per epoch) |
| `CNN_LAST_CONV_END` | | 6: modules up to and including the ReLU after the last conv |
| `cnn_channel_vectors(cnn, x)` | x (B, 64) | (B·16, 32): the 32-channel vector at each of the 4×4 positions, image by image |
| `cnn_run_from_channel_vectors(cnn, vectors, n_images)` | (B·16, 32) | logits (B, 10) |

**Q: Why does the CNN take flat images?** So every attack function, `get_batch` targets aside, works on it unchanged:
`targeted_fgsm(x, target, eta, cnn)` needs no new code.

**Q: What is a "conv SAE" here?** A conv layer applies the same filters at every position, so each position's
32-channel vector is one SAE input. 1,347 training images give 21,552 vectors. k = 4 with a 128-feature dictionary
keeps k / width = 1/8, as for the MLP SAE.

## src/plotting.py

Shared figure style: colour-blind-checked colours (`SERIES`), a blue–grey–red map for signed values (`DIVERGING`),
recessive grid and axes (`setup_style()`), and `save(fig, path)`.

**Q: Why a diverging map for WᵀW?** Its entries are signed: positive overlap (red) and negative overlap such as
antipodal pairs (blue) mean different things, and grey marks zero.

---

## experiments/toy_superposition.py (`make toy`)

Trains the toy model at 5 sparsities × 5 seeds, attacks every feature at ε ∈ {0.05, 0.1, 0.2}, writes
`results/toy/` (models, features, vulnerability and summary CSVs, three figures, auto-written README). About 30 s.

Functions: `run(config)` (train and attack everything), `summarise(models, vuln)` (mean and interval over seeds),
`plot_gram`, `plot_vulnerability`, `plot_vs_superposition` (also returns Spearman ρ), `write_readme`.

**Q: Why is the x-axis 1/(1 − S) on a log scale?** 1/(1 − S) is the average number of inputs per activation of a
feature: 1, 3.3, 10, 33 and 100 for our five sparsities. Those are evenly spaced on a log axis (as in Elhage et al.),
and the tick labels show the sparsities themselves.

**Q: Where do the error bars come from?** Mean ± 1.96 standard errors over the 5 seeds.

## experiments/train_sae.py (`make sae`)

Trains SAEs on the victim's h1 and h2 activations for the training images: a sweep of k ∈ {4, 8, 16} × dictionary
{2, 4, 8}× width, plus 3 seeds of the default (k = 8, 4×). Measures quality on training images and the dev batch,
saves `results/sae/quality.csv`, a sweep figure, a README with the bar check, and the default SAEs to `checkpoints/`.

Functions: `evaluate(...)` (all quality numbers for one SAE), `meets_bars(row, bars)`, `plot_sweep`, `write_readme`.

**Q: Why train on training images but evaluate on the dev batch?** The dev batch is held out from SAE training, so it
measures generalisation, and it is the batch we are allowed to make choices on. The holdout is never touched.

**Q: Why not just pick the best setting?** k = 8, 4× was fixed in the project guide in advance. The sweep checks it is
reasonable: k = 16 is better on every quality number, but its codes are less sparse. That trade-off is listed for Ajay.

## experiments/sae_features.py (`make sae`)

For the default SAE on each layer: a per-feature table (`features_<layer>.csv`: firing rate, per-class mean
activation, top class) and a contact sheet of the 32 most frequent features (top 6 training digits plus the input
gradient of the feature's pre-activation, averaged over those digits).

Functions: `feature_table(z, labels)`, `input_gradient(victim, sae, layer, x)` (returns a function of the feature
index), `contact_sheet(...)`.

**Q: Is the input gradient an attack?** No. It is a saliency map for one internal SAE feature: which pixels would raise
that feature. It never changes an image and never looks at the victim's output.

**Q: Why use the pre-activation instead of z?** TopK zeroes non-selected features, which would give zero gradient. On
the feature's top images it is selected, so z_j equals its pre-activation there anyway.

## experiments/attack_features.py (`make features` for the placeholder, `make real-features` for the attacks)

The Layer 2 pipeline on the **dev batch only**: attack -> activations (h1, h2) -> SAE codes -> per-image metrics ->
summaries with bootstrap intervals, causal recovery, SAE fidelity, and a metric-vs-RMSE sweep. `--attack placeholder`
works now. `fgsm` and `diffusion` stop with a message naming the missing function. `--match-diffusion` picks FGSM's
eta so its mean RMSE matches the saved diffusion run.

| Function | Does |
|---|---|
| `attack_images(name, m, x, target, strength, config)` | dispatches to the placeholder, `targeted_fgsm` or `diffusion_attack` |
| `match_eta(...)` | eta on a 0.005 grid whose mean RMSE is closest to a goal |
| `selectivity_table(z_train, labels)` | (10, F) selectivity of every feature for every class |
| `feature_metrics(sae, z_clean, z_adv, target, sel, config)` | per-image l0, gini, switched, selectivity and interference of the top changed features (and of those that went up) |
| `summarise`, `causal_table`, `run_sweep` | tables with bootstrap intervals |
| `plot_breadth`, `plot_sweep`, `write_readme` | outputs, titled PLACEHOLDER for the placeholder |

**Q: Which RMSE?** Always the notebook's `attack_metrics` RMSE: pooled over every pixel of every image (the
`rmse` column in `per_image.csv` is per image, and its mean is not exactly the pooled value).

**Q: Why compare at matched RMSE?** FGSM's strength is a free knob. A bigger eta changes more pixels and probably more
features. Matching mean pixel change makes the breadth comparison about the kind of change, not its size. The sweep
shows the whole curve too.

**Q: What is `switched` and why add it?** TopK keeps exactly k features, so at most 2k can change. Even a tiny
perturbation slightly changes all active features' values, so L0 is about 8 for almost anything. `switched` counts
features that turn on or off, which is closer to "the attack used different features".

**Q: Why the "went up" versions of selectivity and interference?** The biggest |dz| are often the original class's
features turning down. H2 is about which features the attack pushes toward the target, which are the ones that go up.

**Holdout mode.** `--split holdout` is the confirmatory run. It first calls `require_final_prereg()` (see
`src/prereg.py` below), refuses the placeholder and every override (`--eta`, `--match-*`, `--start`, `--w`), reads
FGSM's eta from the dev run's `settings.json` (`frozen_settings`), skips the sweep, and writes to
`results/confirmatory/attack_features/`. `per_image_causal` saves each hit image's H3 value (top-2 reset minus 2
random active features reset: 1, 0 or -1) as `<layer>_h3_diff`, so `experiments/hypotheses.py` can compare the two
attacks image by image.

## experiments/train_victims.py (`make victims`)

Trains 5 widths × 5 seeds plus the L1 variant × 5 seeds (30 victims, about 30 s). Saves checkpoints and
`results/victims/accuracies.csv` (training images and dev batch only).

Function: `victim_settings(config)` -> list of (width, l1).

**Q: Why not report test accuracy?** The test split contains the holdout. We keep the holdout untouched until the
pre-registered runs, so we report training and dev accuracy only.

## experiments/victim_superposition.py (`make victims`)

One SAE per victim on h2 (4× width, k = 8). Computes the superposition score, participation ratio and SAE quality
per victim, writes `superposition.csv`, `summary.csv`, a figure and a README.

Functions: `measure(model, width, m, x_dev, config, seed)`, `summarise(table)`, `plot(summary, path)`, `write_readme`.

**Q: Isn't the superposition score confounded by the SAE size?** Partly. Bigger widths get bigger dictionaries trained
on the same 1,347 images. That is why the SAE-free participation ratio is reported too, and why SAE quality per victim
is saved.

**Q: Does wider mean less superposition?** It depends on the measure, which is an open choice (prereg item 7). Random
unit directions in d dimensions already have a mean squared cosine of 1/d, so the raw score falls with width partly for
geometric reasons. Relative to 1/d the score rises with width. Frequent features per dimension fall with width. At a
fixed width (standard vs L1 at 64) the 1/d baseline is the same, which makes that comparison cleaner.

## experiments/adv_train.py (`make adv-train`)

Adversarially trains width-64 victims (5 seeds) with `targeted_fgsm` (or `targeted_pgd`) at the frozen eta 0.28,
then measures their superposition with the same `measure` function.

Function: `make_adversarial_function(method, settings)` wraps the attack for `train_victim`.

**Q: Why targeted, and which target?** The project's attacks are targeted, so training uses the same kind of example.
The target is the model's current top wrong class, the notebook's rule for choosing targets.


## experiments/h5_analysis.py (run by `make adv-train`)

Compares the 5 adversarially trained width-64 victims (per method) with the 5 standard ones: mean difference of
`superposition_score` (primary) and participation ratio per width, with `bootstrap_diff_ci` over seeds (the prereg
H5 test). It also attacks every victim on the **dev** batch with the frozen attacks, a sanity check that adversarial
training actually made them harder to fool. Writes `results/victims/h5/`. The README says EXPLORATORY while
prereg.md is a draft.

Functions: `load_groups` (standard + adversarial rows), `add_robustness` (reuses `victim_batch`/`attack_victim`
from `h4_robustness.py`), `compare` (the differences, intervals and decision), `main`.

**Q: Why check robustness if H5 is about superposition?** If adversarial training had not made the victims robust,
a change in superposition would tell us nothing about robustness. On dev it raised FGSM robustness from 0.26 to
0.78 and, without ever seeing a diffusion example, diffusion robustness from 0.11 to 0.76.
## experiments/cnn_victim.py (`make cnn`, stretch S1)

Trains the CNN with 5 seeds, saves checkpoints, trains the conv SAE on the seed-0 CNN, and writes
`results/cnn/` (accuracies, SAE quality, README with notes for Sarthak). About 10 s.

Function: `conv_sae_quality(cnn, sae, x, y)` → variance explained, dead fraction, accuracy, spliced accuracy (every
position vector replaced by its reconstruction) and the error-term sanity check.

## site/build.py (`make site`, stretch S2)

Writes `site/features.json` and a self-contained `site/index.html` (gitignored) for browsing the default SAE features
of both layers: firing rate, top class, a 10-bar selectivity chart and the 8 training digits on which each feature
fires most strongly (8×8 PNGs, enlarged by the browser with square pixels).

The **attack explorer** view (`attack_examples(m)`) reruns the frozen attacks on the dev batch and, for the 140
images both attacks hit, lists the 6 h2 features each attack changed most (signed dz), each linked to its card.
Useful in the presentation: "on this 7 → 8 image FGSM switched on f37, diffusion pushed up f112".

Functions: `digit_png(image)` → base64 PNG; `layer_features(m, layer)` → list of per-feature dicts;
`attack_examples(m)` → list of per-image dicts; `main()`.

**Q: Why embed the data in the page?** A page opened from disk cannot fetch a local JSON file in most browsers. The
JSON file is written too, for other uses.

## study/app.py (stretch S3)

Gradio skeleton for the blind human study. Plain functions (tested without gradio): `load_items`, `labelled_ids`,
`annotator_queue` (a fixed shuffle per annotator, seeded by a checksum of the name, minus items already labelled),
`append_label` (one CSV row per click), `clean_name`, `enlarged_image`. `build_app()` wires them to the interface.
The item set is empty until the real attacks exist (see `study/README.md`).

**Q: How is it blind?** `items.csv` holds only an id and an image path. The answer key is a separate file the app
never reads, and item ids are neutral and in random order.

**Q: Why seed by a checksum, not `hash(name)`?** Python salts string hashes per process, so `hash` would give a new
order after every restart. `zlib.crc32` is fixed.

## src/prereg.py (the holdout guard)

`prereg_problems()` lists why the holdout may not be used yet: `prereg.md` still says DRAFT in its first lines,
or `git status` shows uncommitted changes to it. `require_final_prereg()` exits with that list. Every script that
can touch the holdout calls it first.

It also checks `configs/prereg_choices.yaml` against the prereg text (`choice_problems`): the H1 primary metric,
the H4 measure and whether the H4 standard-only secondary analysis is pre-registered. The confirmatory scripts read
their choices from that YAML file (`load_choices`), so if Ajay changes a choice in `prereg.md` but not in the YAML,
the holdout run refuses instead of silently using the old choice.

**Q: Why check git and not just the DRAFT word?** The commit timestamp is the evidence that the predictions came
before the results. An edited but uncommitted prereg has no such timestamp.

**Q: Why a separate YAML file instead of parsing everything from prereg.md?** The code needs exact column names;
the prereg is prose for people. The check only looks for the chosen name on the "primary" line of each section,
which is simple to explain and catches the realistic mistake (editing one and not the other).

## experiments/preflight.py (`make preflight`, first step of `make confirmatory`)

Reads files only: no images, no training. `prereg_problems()` says whether the holdout is still blocked;
`input_problems()` checks that the SAE checkpoints, the 30 H4 victims, their superposition measures and the dev
FGSM run exist, and that the dev run's eta equals the frozen eta in `configs/features.yaml`. It exits with 1 on any
problem, so `make confirmatory` stops before starting rather than halfway through.

**Q: Why not just let the scripts fail?** The holdout should be used once. A run that stops after the first two
steps leaves partial confirmatory files and an awkward story; checking first is cheaper.

## experiments/results_summary.py (`make summary`, last step of `make confirmatory`)

Reads the tables the other scripts wrote (`hypotheses.csv`, the H4 `regression.csv`, the H5 `summary.csv` and each
attack's `settings.json`) and writes one page, `results/summary/<split>.md`: attack success, the h2 SAE fidelity gate
(0.85), and every decision with its interval. It runs no model.

## experiments/hypotheses.py (`make dev-analysis`, `make confirmatory`)

Reads the FGSM and diffusion runs' `per_image.csv`, joins them on image index and applies the prereg rules.
`decide(low, high, predicted)` turns an interval into supported / contradicted / inconclusive. `compare` gives FGSM
minus diffusion for one metric: paired on images both attacks hit (`bootstrap_ci` of differences), or, if fewer than
30 were hit by both, unpaired on each attack's own hit set (`bootstrap_diff_ci`). `own_hit_set` is H3 for one attack.
`h2_overall` combines the two H2 intervals. `run` builds the 9-row table. Dev output is labelled EXPLORATORY.

**Q: Why pair on images both attacks hit?** The same image under two attacks removes image-to-image variation from
the comparison. Only hit images are attacks that worked, so only they say how a successful attack changes features.

## experiments/h4_robustness.py (`make dev-analysis`, `make confirmatory`)

For each of the 30 victims: `victim_batch` keeps the split's images that victim gets right and gives each its own
top-wrong-class target (the true class is set to minus infinity before the argmax). `attack_victim` runs both
attacks at the frozen settings (`frozen_attack_settings`: FGSM's dev-matched eta, the config's diffusion start, w
and noise seed) and returns 1 minus targeted success. `slope_with_interval` is the OLS slope with a bootstrap over
victims (1,000, seed 0). `regression` fits D = robustness_FGSM minus robustness_diffusion on the superposition
measure, plus each attack alone, plus the secondary slope over the 25 standard victims only (suggested by the dev
data, so reported but never the decision). The figure shows both fits. The measure: on the holdout it comes from
`configs/prereg_choices.yaml` (`h4_measure`, now `participation_ratio_per_width`), and the D slope on the secondary
measure (`h4_secondary_measure`) is added as a "reported" row. On dev it stays `superposition_score` with no secondary
row, so the dev slope on the new primary is not computed before the prereg is final. `--measure` overrides both.
`--placeholder --limit 3` tests the pipeline.

**Q: Why the difference D rather than two separate regressions?** H4 predicts an interaction: superposition matters
for FGSM but not for diffusion. The slope of the difference is that interaction in one number.

## experiments/cnn_attack_features.py (`make cnn-features`, dev only)

H1 to H3 on the seed-0 CNN with its conv SAE: a replication check, not pre-registered. The CNN takes flat images,
so the attacks run unchanged with the CNN as the victim. Targets are the CNN's own top wrong class; FGSM's eta is
matched to the diffusion attack's RMSE on the CNN.

Each image has 16 positions × 128 features. Breadth (L0, `switched`) and the causal reset use all 2048
(position, feature) values (`image_codes`, `cnn_causal_recovery`). Selectivity and interference use each feature
summed over positions (`summed_codes`), because selectivity belongs to a feature, wherever it fires. The tests
are the same as `hypotheses.py`: paired FGSM − diffusion on both-hit images, and top-2 minus random-active per
attack.

**Q: Why sum over positions for H2 but not for H1?** H1 asks how much of the network's internal state the attack
touches, which is per position. H2 asks what kind of feature it pushes up; a "loop" feature means the same at any
position.

## experiments/report_figures.py (`make figures`)

Draws four summary figures from results that already exist: example images (the only part that reruns the
attacks, on dev), every H1 to H3 effect with its interval for the MLP and the CNN, H3 recovery against k, and H5
per victim. `--split holdout` reads `results/confirmatory/` once the holdout run exists (for fig 4, the
fresh-seed H5 run from `h5_fresh.py`, which has no PGD group). Each effect in fig 2 has
its own panel because the effects are on different scales (counts of features vs fractions of images).

## experiments/robustness_checks.py (`make robustness`, dev only)

Reruns the dev pipeline (diffusion attack, FGSM re-matched to its RMSE, `hypotheses.py`) once per variant, each
with one seed changed: the SAE seed (1, 2; prereg's robustness check) or the diffusion starting-noise seed (101 to
104). It writes a temporary config per variant into `results/robustness/<variant>/` and collects every decision
in one table. On dev, every H1 to H3 decision is the same in all 7 variants.

**Q: Why rerun FGSM for each noise seed?** The diffusion attack's RMSE changes a little with the noise, and the
comparison is defined at matched RMSE, so FGSM's eta is re-matched each time.

## experiments/h5_fresh.py (part of `make confirmatory`)

The first H5 run (seeds 0 to 4) was seen before the prereg was final, so it cannot confirm anything. This script
trains 5 standard and 5 FGSM-trained width-64 victims on **fresh seeds 20 to 24**, measures them with the same
`measure`, and applies the same test (`compare` from `h5_analysis.py`). It calls `require_final_prereg()` first, so
nobody can see the result before the prereg commit. No holdout images are involved.

## experiments/manifold_check.py (`make manifold`, dev only)

Checks the premise that FGSM leaves the digit manifold and the diffusion attack stays on it. Two proxies per image:
`nearest_train_rmse` (RMSE to the closest training digit, via `torch.cdist`) and `denoising_error` (the diffusion
training loss of that image: noise it to t ∈ {10, ..., 50}, ask the denoiser for the noise, mean squared error).
On dev, diffusion images are nearly as digit-like as clean ones on the second proxy, but only somewhat closer than
FGSM images on the first (0.326 vs 0.350, clean 0.266). So "on-manifold" means *closer* to real digits, not on them.

**Q: Is the denoising error a fair judge?** Not fully: the diffusion attack uses the same denoiser, so it is favoured
by construction. That is why the nearest-neighbour distance, which knows nothing about the diffusion model, is
reported too.

## experiments/make_study_items.py and study/label.html (human study items)

Reruns the frozen attacks on the **dev** batch and picks 50 diffusion and 30 FGSM joint successes and 40 clean
images, each from a different dev image (`choose_items`), shuffled, with neutral ids. Writes `study/items.csv`,
`study/images/`, the answer key `study/key.csv` (kept out of git until labelling closed on 27 Dec) and `study/label.html`.

`label.html` is `label_template.html` with the 120 images embedded as data URIs: one file, no server. Each annotator
gets a fixed shuffled order from their name, progress stays in their browser, and **Download my answers** saves the
same CSV columns as the Gradio app.

Once items are published, a rerun must not change them. If `study/items.csv` exists, the script draws the new images
into a temporary folder, compares them pixel by pixel with the published ones (`same_pixels`, `changed_items`) and
stops if any differ; `--force` rebuilds anyway. It also writes `study/key.sha256` (tracked), and `human_study.py`
refuses a `key.csv` whose fingerprint does not match.

**Q: Why only joint successes?** The study asks whether people still see the original digit in an adversarial
example. An attacked image that does not fool the victim, or that the SVM reads as the target, is not one.

**Q: Why disjoint images?** If someone saw the clean 3 and then the attacked 3, the first would prime the second.

## experiments/human_study.py (`make study-analysis`)

Reads `study/labels/*.csv` and the answer key `study/key.csv` (item_id, condition, label, target). `per_item` counts
each item's answers per category and the shares giving the original label (accuracy), the target, or "unclear".
`summarise` gives the per-condition means with bootstrap intervals over items. `fleiss_kappa(counts)` takes an
(items, categories) table and allows a different number of raters per item: per-item agreement is the share of
rater pairs that agree, `(sum n_ij^2 - n_i) / (n_i (n_i - 1))`, averaged over items. Chance agreement is the sum of
squared overall category shares, and kappa = (observed - chance) / (1 - chance).

## experiments/human_vs_features.py (`make human-features`, exploratory, dev only)

Joins three existing tables (human answers, the private study key, per-image feature metrics), so it runs no attack.
`join_tables` gives one row per attacked study image and marks it `kept` if most annotators still gave the original
digit. `compare` gives kept minus lost for the three h2 metrics and RMSE with `bootstrap_diff_ci` (unpaired, because
the two groups are different images).

**Q: What did it show?** No clear difference on any measure for either attack: all eight intervals contain 0. With 30
FGSM and 50 diffusion images only large differences could be seen, so this is weak evidence, not proof of no effect.

**Q: Why is it not in the prereg?** We thought of it after seeing the human study, so it is post hoc and labelled so.

## experiments/measure_reliability.py (exploratory; planned for the HPC, all reported rows run on the Mac)

Input for prereg choices 7 and 2, blind to robustness: 20 seeds of each victim type, SAEs at k = 8 and 16 with two
SAE seeds. `sae_measures` gives one SAE's measures. `run_shard` handles every n-th victim so a Slurm array can split
the work. `summarise` gives per measure and k: `retest` (Spearman between SAE seeds across victims),
`retest_within` (the same inside each victim type, the stricter test), `width_rho`, L1 minus standard with an
interval, and `seed_cv`.

**Q: Why does retest matter for H4?** The regression's x-axis is the measure. If retraining the SAE moves a victim's
score a lot, the x values are noisy and the slope is pulled toward 0.

## status/build.py (`make status`)

Builds `status/index.html` from `status/status.yaml`. `CHECKS` maps a name to a function that inspects the repo
(`function_is_stub` parses `src/attacks.py` with `ast`; the notebook check looks for `NotImplementedError` in each
exercise cell). `effective_states` marks a task done when its check passes and "waiting" when an earlier task is
unfinished. `root_blockers` follows the `needs` chain back to tasks someone can do now, and `waiting_on` groups
them by who waits on whom. The page is deterministic. Today's column and late tasks are computed by JavaScript in
the browser, so the file does not change every day. `--check` exits 1 if the file is stale or `status.yaml` is wrong.

## experiments/generality.py

Repeats H1 to H3 for 50 cases: the notebook victim with 20 SAE seeds, and 10 new victims (seeds 40 to 49) with 3 SAE seeds each.
`run_case` does one case from attack to table: `make_attacks` matches FGSM's and PGD's eta to that victim's diffusion RMSE,
`feature_metrics` (from `attack_features.py`) gives the H1 and H2 values, and `metrics.causal_recovery` gives H3.

`edit_results` compares edits of the attacked activation. All are "add a vector to a_adv, run the rest of the victim, check the
prediction": `feature_edit` (top 2 features back to clean), `projection` (only the part of that edit pointing at the clean
activation), `shrink_edit` (straight back by the same length), noise, and `neuron_edit`. `cross_results` resets the features chosen
from the *other* attack, or from another image (`pick_partner`). `difference_at_equal_size` is a straight-line fit whose
intercept is the H1 difference when both attacks move the activation equally far. `summarise` averages the 3 SAE seeds first, so each
victim counts once. `generality_figure.py` draws `fig5_generality.png` from `cases.csv`.

## experiments/cnn_generality.py

The same three checks on the 5 CNNs. All 16 channel vectors of an image are laid out in one row, so an edit is again "add a vector".
`value_edit` resets chosen (position, feature) values, and `run_cnn` does one CNN from attack to table.

## experiments/h5_sae_quality.py

Asks whether H5 depends on dead SAE features. `run_job` loads one of the 20 width-64 victims, trains an SAE with 1, 2 or 4 times
the layer width and calls `measure` from `victim_superposition.py`. `summarise` averages the 3 SAE seeds per victim first, so the bootstrap is over
victims, and marks the sizes where both groups pass the gates. The largest passing size (2 times) is the main comparison, a rule written before the run.

## src/mnist.py, experiments/train_mnist.py, experiments/mnist_sae_choice.py

`src/mnist.py` holds what differs on 28 x 28 images. `read_idx` reads MNIST's file format: a small header with the sizes, then one byte per pixel. `load_images`
gives flat images in [-1, 1] and keeps three separate parts: 50,000 to train, 10,000 for dev, and the test file. `make_mnist_cnn` is a small CNN whose last
hidden layer sits at the same index as in the MLP, so all feature code works on it unchanged. `TinyUNet` and `ResBlock` are the course's denoiser with a
reshape at the start and end; `train_unet` is the usual "predict the added noise" loss, and returns a running average of the weights.
`train_mnist.py` trains everything and keeps finished checkpoints. `mnist_sae_choice.py` picks the SAE size by quality alone.

## experiments/mnist_study.py, experiments/mnist_figure.py

`choose_images` samples images that all 5 victims and the SVM get right. `sweep` picks the attack settings on dev with the notebook's rule. `study_victim` does one
victim: attack, activations, then the measures. M1 and M2 compare switched features before and after shrinking FGSM's hidden change to the diffusion
attack's length. M3 and M4 use `causal_recovery` and `edit_results`; M5 uses `cross_results`. `predictions_table` turns the intervals into decisions.
`final_test_problems` stops the final test if `prereg_mnist.md` or the code has uncommitted changes, or if the test has already run.

## experiments/guidance_strength.py

Asks if stronger guidance is why H1 reverses on MNIST. `compare` takes one diffusion attack, matches FGSM's eta to its pixel change and counts switched features for both. `run_digits` and
`run_mnist` repeat that for several w. `summarise` gives intervals over victims, and `conclusion` applies the rule written in the docstring before the run.

## experiments/effective_features.py

`effective_features(z)` is exp(entropy) of each feature's share of the total activation. `train_l1_sae_codes` trains the paper's
kind of SAE (ReLU, tied weights, L1 penalty). `main` first correlates the measure with the known superposition of the 25 toy
models, and measures the victims only if a variant reaches 0.9. None did, so the victim part has not been run.

---

## tests/

`uv run pytest -q`. `conftest.py` executes the notebook's given cells once per session (`notebook_ns`) and loads
`src/models.py` (`models`). `test_models.py` and `test_diffusion.py` check exact reproduction. `test_attacks.py`
runs the notebook's own sanity checks on the three exercises (eta 0 returns x, w 0 equals plain DDIM), checks PGD stays in its ball and the placeholder behaves, and `attack_metrics`/`defense_init` match the notebook.
`test_toy.py`, `test_sae.py`, `test_metrics.py` and `test_victims.py` use hand-checkable cases.
`test_experiments.py` runs the placeholder pipeline and checks the clean failures and the holdout guard.
`test_hypotheses.py`, `test_h4.py`, `test_human_study.py` and `test_status.py` use synthetic inputs with known answers.

## configs/ and Makefile

Every experiment reads a YAML config (`toy.yaml`, `sae.yaml`, `features.yaml`, `victims.yaml`) with its seeds and
settings. `make all` runs the toy model, SAEs, victims and placeholder features. `make reproduce` = `sync`, `all`,
`test`. `make real-features`, `make adv-train` and `make dev-analysis` run the real attacks on dev. `make confirmatory`
needs the final, committed prereg.md.

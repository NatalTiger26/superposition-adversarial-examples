# 10-minute presentation: plan, speaker notes and likely questions

> Drafted by Claude Code on 26 Dec 2026 (disclosed in `docs/AI_USE.md`). Numbers are **dev** (exploratory) until
> the holdout run; replace them with the holdout numbers before presenting. Figures: `results/figures/dev/` (rerun
> `make figures` and `uv run python experiments/report_figures.py --split holdout` after `make confirmatory`).

## Slides (about 1 minute each, 9 slides)

A draft deck built from this plan (10 slides: H4 and H5 split, dev numbers, HOLDOUT tags, speaker notes; plus a backup slide on the
superposition measures) is in Ajay's
Claude account, private: https://claude.ai/artifact/VX6fbTnCbExE9KEFuKqCms. AI-drafted, disclosed in `docs/AI_USE.md`.

| # | Slide | Show | Say (one or two sentences) | Who |
|---|---|---|---|---|
| 1 | Title + question | title, one-line question | "Two attacks that fool the same digit classifier by the same amount of pixel change. Do they work the same way inside the network?" | A |
| 2 | The two attacks | `fig1_examples.png` | FGSM = one signed gradient step. Diffusion attack = guide a diffusion model's denoising with the victim's gradient, so the image stays closer to real digits. Same RMSE (0.24), same targets; the SVM still sees the original digit. | A |
| 3 | Notebook results | sweep table, defense table (`docs/FROZEN_SETTINGS.md`) | Settings chosen on dev: start 15, w 8 → joint success 0.55; FGSM at matched RMSE 0.52. Defense: guided purification recovers 70%, but simply classifying the noisy image recovers 80%. | S |
| 4 | Why superposition | `results/toy/figures/vulnerability_vs_superposition.png` | In the toy model, the sparser the features, the more of them share neurons, and an attack that never touches the target feature moves it 24× more (ρ = 0.98). | S |
| 5 | How we look inside | diagram: image → victim h2 → SAE (256 features, 8 active) | A TopK SAE turns the 64 neurons into sparse features; it explains 95% of the variance on clean and ≥ 86% on attacked activations. dz = features(attacked) − features(clean). | A |
| 6 | H1 to H3 | `fig2_hypotheses.png` (MLP rows) | FGSM changes about one more feature (H1); H2 is inconclusive and depends on which SAE was trained, so we claim nothing from it; both attacks act through ~2 features that matter causally (H3). H1 and H3 also hold on the CNN, across SAE / noise seeds and on a second computer. | A |
| 7 | H3 detail | `fig3_causal.png` | Resetting the 2 most-changed features undoes 77% (FGSM) and 92% (diffusion) of attacks, vs 19% / 32% for 2 random active ones. | S |
| 7b | What it means (new, 27 Dec) | `fig5_generality.png` | Same result for 20 SAEs and 10 more victims. But at equal hidden change FGSM no longer switches more features, and both attacks mostly use the same 2 features: resetting the other attack's features works almost as well. | A |
| 8 | H4 and H5 | `results/h4/.../d_vs_superposition.png`, `fig4_h5.png` | H4 is exploratory (no validated measure of superposition). On dev it came out the opposite way, driven entirely by the L1 victims; how superposition is changed matters more than the score. Adversarial training lowers the score and transfers robustness to the diffusion attack (0.11 → 0.76). | A |
| 9 | Takeaways + honesty | three bullets | At the same pixel change the diffusion attack pushes the hidden layer less far, but through mostly the same features. People often did not see the original digit (52% diffusion, 62% FGSM, 83% clean), so the SVM is a generous judge. Pre-registered, dev/holdout split, negative results reported. AI-written code disclosed (`docs/AI_USE.md`). | S |

## Questions we should be ready for (with short answers)

### About the checks added on 27 Dec (`results/generality/`)

- **Is H1 just because FGSM moves the hidden layer further?** Yes, as far as we can tell. It moves h2 27% further at the same pixel
  change. After rescaling to equal length the difference is about 0. H1 is true as pre-registered, but it is about size.
- **Are the top 2 features special?** Not much beyond holding about half of the change. Moving the whole activation back by the same
  distance towards clean undoes 71% (FGSM) and 94% (diffusion), against 75% and 94% for the 2 features. The random control moves less.
- **Do both attacks use the same features?** Mostly: 1.25 of the top 2 are shared, and resetting the other attack's features undoes 68% and
  90%. Much of this comes from the digit pair: another image with the same original and target digit gives 63% and 84%.
- **Does it hold on another architecture?** On 5 CNNs, yes: H1 falls from +4.9 to +0.4 at equal hidden change, and the attacks share 4.0 of
  their top 8 values. The CNN attack is more spread out: resetting 8 of 2,048 values undoes 36% (FGSM) and 66% (diffusion).
- **Did you choose these checks after seeing results?** The first set was fixed before the run. The equal-size and same-distance
  checks came later, and the results page marks them.

### About the notebook code

- **Walk us through `targeted_fgsm`.** Copy x with gradients on; `log_softmax` of the victim's logits; `gather`
  picks log p(target) per image; sum over the batch; `torch.autograd.grad` gives d/dx; step `eta * sign(grad)`
  (plus: towards the target); clamp to [-1, 1]; `detach`.
- **Why `sum()` and not `mean()`?** Each image's gradient depends only on its own term, so the sum gives each image
  its own gradient. A mean divides by B: harmless for FGSM (sign) but it would weaken the diffusion correction.
- **Why a minus sign in `attack_predictor` and a plus in FGSM?** score ≈ −ε / b_t. Adding w·∇log p to the score
  is the same as subtracting w·b_t·∇log p from the noise prediction. Both push towards the target.
- **Why compute the gradient through x̂₀ and the denoiser?** The victim was trained on clean images, so we score
  the clean estimate x̂₀ = (x_t − b_t ε)/a_t. DDIM updates x_t, so we need d/dx_t, which flows through ε_θ.
- **Why is the denoiser under `no_grad` in `defense_predictor`?** The noisy classifier takes x_t directly; nothing
  needs to flow through the denoiser.
- **Why `torch.enable_grad()` inside `predict_eps`?** `ddim` runs under `no_grad`; the guidance step needs a
  gradient, so it turns gradients back on locally.
- **What does w = 0 give?** The plain denoiser; the test checks the attack then equals plain DDIM reconstruction.
- **Why does the defense never use the true label?** It guides towards the noisy classifier's own guess
  (`defense_init`: average softmax over 8 noisy copies at t = 20).

### About the extension

- **What is an SAE and why TopK?** An autoencoder with many more hidden units than inputs, where only the k largest
  activations are kept. It splits the 64 neurons into sparse, more interpretable directions; TopK fixes the sparsity
  exactly, so there is no L1 weight to tune.
- **How do you know the SAE is good enough?** Variance explained 0.954 on dev (bar 0.85), 13% dead features,
  replacing h2 by its reconstruction costs 0.3 accuracy points; on attacked activations 0.89 / 0.86. h1 fails the
  bar on attacked activations, so we only use h2.
- **What is `switched` vs L0?** `switched` = features active in exactly one of the two codes. L0 = features whose
  value moved by more than 0.1. Under TopK every active feature shifts a little, so L0 has a floor.
- **What exactly is the superposition score?** The mean squared cosine between decoder directions of SAE
  features that fire on ≥ 1% of training images: high = frequent features share directions.
- **Is the diffusion attack really "on-manifold"? You assume it.** We measured it (`results/manifold/`, dev): at the
  same RMSE, diffusion images are closer to the nearest real training digit than FGSM images (0.326 vs 0.350; clean
  0.266; per-image difference +0.024 [0.020, 0.028]), and the denoiser predicts their noise almost as well as for
  clean digits (0.355 vs 0.403; clean 0.352). The second proxy favours diffusion by construction (same denoiser),
  which is why we report the first too.
- **Why paired analysis?** Both attacks hit the same image for 140 of 200 dev images; comparing per image removes
  image difficulty from the comparison.
- **Why a bootstrap?** No distributional assumptions; we resample images (or victims, or seeds) 1,000 times and take
  the 2.5% and 97.5% percentiles of the mean.
- **Why is H4's measure the participation ratio and not your SAE score?** We committed a rule before measuring:
  keep the score only if two SAEs on the same victim rank victims of the same type alike (Spearman ≥ 0.5). It
  came out 0.46 over 120 victims, so the rule picked the SAE-free measure. Also, SAEs on wide victims had up to
  88% dead features, which our own quality gate flags. We say openly that the direction of the measure was written
  down late, and that in the toy model, where superposition is known, neither the participation ratio nor the SAE
  score tracks it (only the true feature directions do), so we report H4 as exploratory, decided before the holdout run.
- **Why was H4 contradicted?** The L1 victims have the lowest superposition score and are the only ones more
  robust to diffusion than FGSM. Among standard victims the trend goes the predicted way, but there it is tangled
  with width. So the score alone does not capture what matters.
- **Did people still see the original digit?** Three annotators, 120 dev images: 83% of answers on clean images, 62% on
  FGSM, 52% on diffusion (`results/study/`). For 11 of 50 diffusion images most annotators saw the *target* digit, so
  those edits arguably changed the digit. All 80 attacked images had passed the SVM.
- **Do the images that also fool people look different inside?** Not measurably (`results/human_vs_features/`): all
  eight intervals contain 0, but the groups are small.
- **Does the literature agree that adversarial training lowers superposition?** It is split. Gorton and Lewis (2025)
  say yes; Bereska et al. (2025) find it can raise the number of effective features. Our two measures also disagree.
- **Was the holdout touched before the prereg was final?** Its notebook cells were executed once by accident by an AI
  session that reported deleting the output unread. `prereg.md` discloses it. No setting changed because of it.
- **What did you fix in advance and what did you see first?** `prereg.md` lists both, with dates.
- **How did you choose the attack settings?** On dev only, by the notebook's own rule (cell 29): drop settings with
  label preservation below 0.75, then maximise joint success; FGSM's eta matched to the diffusion RMSE.
- **Which code did the AI write?** All of it is listed in `docs/AI_USE.md`, including the three notebook
  exercises; we have read and can explain every line, and every function has a docstring with tensor shapes.

## Rehearsal checklist

- [ ] Each person can explain `src/attacks.py` line by line without notes.
- [ ] Each person can open `experiments/hypotheses.py` and say how a decision is made (`decide`, `compare`).
- [ ] Holdout numbers replace dev numbers on slides 3, 6, 7, 8.
- [ ] Time a full run-through: under 10 minutes.

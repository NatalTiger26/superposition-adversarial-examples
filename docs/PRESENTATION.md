# 10-minute presentation: plan, speaker notes and likely questions

> Drafted by Claude Code on 26 Dec 2026 (disclosed in `docs/AI_USE.md`). Updated on 27 Dec with the
> holdout results and on 28 Dec with the notebook's holdout run. H1 to H5 numbers are from the confirmatory run; everything marked dev is exploratory. Figures: `results/figures/holdout/`
> and `results/figures/dev/`. Use the **dev** `fig1_examples.png` (made for slide 2).

## Slides (10 minutes in total, so under 1 minute each)

A draft deck built from this plan (11 slides: H4 and H5 split, holdout numbers, a MNIST slide, speaker notes; plus backup slides on H3 in detail and on the
superposition measures) is in Ajay's
Claude account: https://claude.ai/artifact/VX6fbTnCbExE9KEFuKqCms. A PDF copy of 29 Dec is in [`SLIDES.pdf`](SLIDES.pdf). AI-drafted, disclosed in `docs/AI_USE.md`.
The numbers below differ from the deck's: 7b is deck slide 8, 8 is deck slides 9 (H4) and 10 (H5), and 9 is deck slide 11.

| # | Slide | Show | Say (one or two sentences) | Who |
|---|---|---|---|---|
| 1 | Title + question | title, one-line question | "Two attacks that fool the same digit classifier by the same amount of pixel change. Do they work the same way inside the network?" | A |
| 2 | The two attacks | `fig1_examples.png` (dev) | FGSM = one signed gradient step. Diffusion attack = guide a diffusion model's denoising with the victim's gradient, so the image stays closer to real digits. Same RMSE (0.24), same targets. In the examples shown, the SVM still sees the original digit (over all dev images: 73% FGSM, 78% diffusion). | A |
| 3 | Notebook results | sweep table, defense table (`docs/FROZEN_SETTINGS.md`) | Settings chosen on dev: start 15, w 8 → joint success 0.55; FGSM at matched RMSE 0.52. Defense: guided purification recovers 70%, but simply classifying the noisy image recovers 80%. Holdout (notebook cell 39, same settings): joint success 0.55 and 0.51; recovery 68% and 73%. | S |
| 4 | Why superposition | `results/toy/figures/vulnerability_vs_superposition.png` | In the toy model, the sparser the features, the more of them share neurons, and an attack that never touches the target feature moves it 24× more (ρ = 0.98). | S |
| 5 | How we look inside | diagram: image → victim h2 → SAE (256 features, 8 active) | A TopK SAE turns the 64 neurons into sparse features (at most 8 active); on dev it explains 95% of the variance on clean and ≥ 86% on attacked activations. dz = features(attacked) − features(clean). | A |
| 6 | H1 to H3 | `fig2_hypotheses.png` (MLP rows) | Holdout, 240 images: FGSM switches 1.2 more features (H1, supported). H2 is inconclusive and depends on which SAE was trained, so we claim nothing from it. Resetting the top 2 features beats random ones for both attacks (H3, supported). On dev, H1 and H3 also hold on the CNN, across SAE / noise seeds and on a second computer. | A |
| Backup | H3 detail | `fig3_causal.png` | Holdout: resetting the 2 most-changed features undoes 71% (FGSM) and 91% (diffusion) of attacks, vs 24% / 38% for 2 random active ones. Dev was a little higher (77% / 92%). | S |
| 7 | What it means (new, 27 Dec) | `fig5_generality.png` | Dev only. Same result for 20 SAEs and 10 more victims. But at equal hidden change FGSM no longer switches more features, and both attacks mostly use the same 2 features: resetting the other attack's features works almost as well. | A |
| 7b | Does it carry over to MNIST? (dev) | `results/mnist/dev/predictions.png` | 5 new CNNs on 28×28 images. Concentration and shared features appear on all 5. H1 does not: FGSM switches about one feature fewer. One quality gate failed by 2 points (FGSM success 48%, gate 50%), so we did not run the final test. | S |
| 8 | H4 and H5 | `results/h4/confirmatory/figures/d_vs_superposition.png`, `fig4_h5.png` | H4 is exploratory (no validated measure of superposition). Our two measures give opposite slopes on the same victims (−1.2 and +4.4), so we conclude nothing. H5 is supported on fresh seeds: adversarial training lowers the score (0.081 → 0.062) and transfers robustness to the diffusion attack (0.10 → 0.73), but the other measure rises. | A |
| 9 | Takeaways + honesty | three bullets | Both attacks act through a few, mostly shared features, on the digits and on MNIST (dev). FGSM switches more features on the 8×8 digits, but not on MNIST. People often did not see the original digit (52% diffusion, 62% FGSM, 83% clean), so the SVM is a generous judge. Pre-registered, dev/holdout split, negative results reported. AI-written code disclosed (`docs/AI_USE.md`). | S |

## Questions we should be ready for (with short answers)

### About the checks added on 27 Dec (`results/generality/`)

- **Is H1 just because FGSM moves the hidden layer further?** Yes, as far as we can tell. It moves h2 27% further at the same pixel
  change (32% on the 10 other victims). After rescaling to equal length the difference is about 0; a
  regression leaves a small part (+0.09 to +0.21). H1 is true as pre-registered, but it is about size.
- **Are the top 2 features special?** Not much beyond holding about half of the change. Moving the whole activation back by the same
  progress towards clean undoes 71% (FGSM) and 94% (diffusion), against 75% and 94% for the 2 features. The random control moves less.
- **Do both attacks use the same features?** Mostly: 1.25 of the top 2 are shared on the main victim and 1.37 on the 10 others. On those 10, resetting the other attack's features undoes 68% and
  90%. Much of this comes from the digit pair: another image with the same original and target digit gives 63% and 84%.
- **Does it hold on another architecture?** On 5 CNNs, yes: H1 falls from +4.9 to +0.4 at equal hidden change, and the attacks share 4.0 of
  their top 8 values. The CNN attack is more spread out: resetting 8 of 2,048 values undoes 36% (FGSM) and 66% (diffusion).
- **Did you choose these checks after seeing results?** The first set was fixed before the run. The equal-size and same-progress
  checks came later, and the results page marks them.

### About MNIST and the H5 check (27 Dec, afternoon)

- **Why was the final MNIST test not run?** We fixed quality gates in advance. FGSM fooled one of the 5 victims on 48% of dev images, below the 50% gate, and our rule was to stop. Lowering the gate
  after seeing the results would have defeated its purpose.
- **H1 reverses on MNIST. Is H1 wrong?** H1 is confirmed for the 8×8 victim and does not generalise. On MNIST the dev sweep chose stronger guidance for the diffusion attack, and FGSM no longer pushes the
  hidden layer further (0.98 times, against 1.27). We then varied only the guidance: stronger guidance lowers the H1 difference in both
  setups, but on the digits FGSM still switches more features at w = 64 (+0.90), and on MNIST there is no clear difference at w = 8 (−0.05 [−0.58, 0.41]). So guidance is part of the reason,
  not all of it. The rest could be the data, the network, the denoiser or the start step.
- **What does carry over?** Resetting 2 features undoes about 60% of attacks, against 7% to 19% for random ones, and the two attacks share features. Both on 5 of 5 victims.
- **Is H5 caused by worse SAEs in one group?** That is not needed to explain it. With smaller dictionaries both groups pass the quality gates, and the score still falls by 0.017 [0.015, 0.018], close to the 0.018 with
  the original size.
- **Why keep MNIST images flat?** All attack and feature code takes flat images. The CNN and the U-Net reshape them inside, so nothing else had to change.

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
  replacing h2 by its reconstruction costs 0.3 accuracy points (means of 3 SAE seeds); on attacked activations 0.89 / 0.86. h1 fails the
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
- **Why paired analysis?** Both attacks hit the same image for 177 of 240 holdout images (dev: 140 of 200); comparing per image removes
  image difficulty from the comparison.
- **Why a bootstrap?** No distributional assumptions; we resample images (or victims, or seeds) 1,000 times and take
  the 2.5% and 97.5% percentiles of the mean.
- **Why is H4's measure the participation ratio and not your SAE score?** We committed a rule before measuring:
  keep the score only if two SAEs on the same victim rank victims of the same type alike (Spearman ≥ 0.5). It
  came out 0.46 over 120 victims, so the rule picked the SAE-free measure. Also, SAEs on wide victims had up to
  89% dead features, which our own quality gate flags. We say openly that the direction of the measure was written
  down late, and that in the toy model, where superposition is known, neither the participation ratio nor the SAE
  score tracks it (only the true feature directions do), so we report H4 as exploratory, decided before the holdout run.
- **H4's primary slope is negative, as predicted. Why don't you claim it?** The other measure gives the opposite sign on the same
  victims. The 5 L1 victims are the only ones more robust to diffusion than to FGSM. They have a low score but a high participation
  ratio, so they pull the two slopes in opposite directions. Among the standard victims the slope is −0.44, but there the measure
  mostly follows width.
- **Did the holdout agree with dev?** Yes for H1, H2, H3 and H5. H3 was smaller (FGSM 0.47 against 0.58) and H1 larger (1.19
  against 0.96). H4 changed from "contradicted" to "supported" only because the primary measure changed, by a rule written before
  the reliability results. Each measure gives the same sign on dev and holdout: the score goes against H4, the participation ratio with it.
- **How often did you run the holdout?** Our analysis ran once, on 27 Dec, after the prereg was on GitHub. The notebook's own holdout cells
  ran on 27 and 28 Dec with the same frozen settings and the same numbers. The accidental notebook run is a separate question below.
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
- **How did you choose the attack settings?** On dev only, as the notebook suggests (cell 29): drop settings with poor
  label preservation, then maximise joint success. The 0.75 cutoff is ours; FGSM's eta matched to the diffusion RMSE.
- **Which code did the AI write?** All of it is listed in `docs/AI_USE.md`, including the three notebook
  exercises; we have read and can explain every line, and every function has a docstring with tensor shapes.

## Rehearsal checklist

- [ ] Each person can explain `src/attacks.py` line by line without notes.
- [ ] Each person can open `experiments/hypotheses.py` and say how a decision is made (`decide`, `compare`).
- [x] Holdout numbers on slides 6, 7 and 8 (27 Dec).
- [x] Slide 3 in the deck: the notebook's holdout numbers are added (29 Dec).
- [ ] Time a full run-through: under 10 minutes.

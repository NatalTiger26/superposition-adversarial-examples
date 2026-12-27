# Do natural adversarial examples exploit superposition?

**Ajay Sharma and Sarthak Monga** · AI5109 Hands-on Deep Learning, Plaksha University · December 2026

> **DRAFT written by Claude Code on 26 Dec 2026 for Ajay to edit** (disclosed in `docs/AI_USE.md`). Every number
> below is from the **dev batch** and is exploratory, except where a cell says HOLDOUT. Cells marked
> `[HOLDOUT]` are filled after `make confirmatory`. Check every claim against the cited results file.

## 1. Question

The assigned notebook builds two targeted attacks on a small digit classifier (the *victim*, an MLP on 8×8
digits). Targeted FGSM takes one signed gradient step in pixel space. The diffusion attack instead steers the
reverse process of a small diffusion model with the victim's gradient, which should keep the edited image closer to
images the diffusion model has learned. We measure how far that is true (Sections 2 and 3.5).

One explanation of adversarial examples is **superposition**: a network represents more features than it has
neurons, so feature directions overlap, and a small input change aimed at one feature also moves others
(Elhage et al., 2022). We ask whether the two attacks use the victim's internal features differently:

- **H1 (breadth).** FGSM changes more of the victim's features than the diffusion attack, at the same RMSE.
- **H2 (kind).** The features FGSM pushes up are less specific to the target class and overlap more with the
  target's features (interference) than the ones the diffusion attack pushes up.
- **H3 (cause).** Resetting the few most-changed features undoes either attack far better than resetting random ones.
- **H4 (control).** Victims with less superposition are relatively more robust to FGSM than to the diffusion attack.
- **H5 (training).** Adversarial training lowers superposition.

**Related work.** Gorton and Lewis (2025) propose superposition as a major cause of adversarial examples and report that
adversarial training controls it in toy models and ResNet18. Stevinson et al. (2025) show that interference between
superposed features is enough to create vulnerability in synthetic settings. The evidence is not one-sided: Bereska et
al. (2025) count "effective features" from SAE activations and find that adversarial training can *increase* them while
improving robustness, and Das et al. (2026) argue that two published measures disagree partly because of activation scale.
We add a comparison between a pixel-gradient attack and a diffusion-guided attack at matched size.

The hypotheses, metrics, tests and decision rules were written in `prereg.md` before any holdout result was seen. The
notebook's holdout cells were executed once by accident before that file was final; the output was reported deleted
unread, and `prereg.md` discloses it.

## 2. Method

**Data and models.** scikit-learn digits, the notebook's split, its pretrained victim (64→96→64→10), denoiser,
noisy classifier and SVM judge (`src/models.py`, which reproduces the notebook exactly; `tests/test_models.py`).
Of 440 eligible test images, 200 form the **dev batch** (every choice was made on it) and 240 the **holdout**
(kept for the final tests; see the disclosure in Section 1).

**Attacks** (notebook Tasks 2 to 4). Diffusion attack: noise to t = 15, then 15 DDIM steps (one per time index) with the victim-guided
noise prediction ε − w·b_t·∇ log p(target | x̂₀), w = 8. FGSM: eta = 0.28, chosen so its RMSE matches the diffusion
attack's (0.238 vs 0.237). Both target the victim's top wrong class. Settings were chosen on dev
(`docs/FROZEN_SETTINGS.md`): the highest joint success among settings keeping label preservation ≥ 0.75.

| Attack (dev) | RMSE | targeted success | joint success (victim fooled, SVM still sees original) |
|---|---|---|---|
| Diffusion | 0.237 | 0.77 | 0.55 |
| FGSM | 0.238 | 0.785 | 0.52 |

At this matched RMSE the diffusion images are somewhat closer to real digits, though not on par with clean ones: RMSE to the nearest training digit
0.326 vs 0.350 for FGSM (clean 0.266), and the denoiser predicts their noise almost as well as for clean digits
(error 0.355 vs 0.403 for FGSM, clean 0.352; this second proxy favours the diffusion attack by construction)
(`results/manifold/`).

**Features.** A TopK sparse autoencoder (k = 8, 256 features) on the victim's second hidden layer (h2), trained
on the training images. On dev it explains 0.954 of the variance of clean activations and 0.89 / 0.86 of
attacked ones (diffusion / FGSM), above our 0.85 bar. For each image, dz = z(attacked) − z(clean).

**Metrics.** Breadth: features switched on or off (primary), and features with |dz| > 0.1. Kind: mean target
selectivity and interference (largest cosine with a top target-selective feature) of the top-changed features
that went up. Cause: the fraction of attacks undone when the top-2 changed features are reset to their clean
values, minus the same with 2 random active features. All intervals are 95% percentile bootstrap (1,000, seed 0);
H1 to H3 compare the two attacks on the images both hit (paired).

**Victims with controlled superposition (H4, H5).** 30 retrained MLPs: h2 width 32 to 512 and an L1 penalty
variant at width 64, 5 seeds each. Superposition score: mean squared cosine between the decoder directions of
frequent SAE features. Participation ratio per width: the effective number of directions the h2 activations use,
divided by the width (no SAE). A reliability study of 120 further victims (`results/measure_reliability/`) found
that two SAEs trained on the same victim rank victims of the same type only weakly alike (Spearman 0.46), below the
bar we committed to in advance (0.5), so the pre-registered H4 measure is the participation ratio per width, with
the score secondary. Robustness: 1 − targeted success of the frozen attacks.

**Toy model (Layer 1).** The toy model of superposition (20 sparse features through 5 neurons), attacked with a
bounded perturbation that never touches the target feature.

## 3. Results

### 3.1 Toy model: superposition makes interference attacks possible

As features get sparser the toy model stores more features per neuron (1.0 → 4.8) and an attack that never
touches the target feature moves its output 24 times more (Spearman ρ = 0.98 between features per neuron and
vulnerability, 25 models; `results/toy/`). This supports the premise where superposition is known exactly.

### 3.2 H1 to H3 on the victim

| | FGSM − diffusion, dev [95% CI] | HOLDOUT |
|---|---|---|
| H1 switched (primary) | +0.96 [0.57, 1.33] | `[HOLDOUT]` |
| H1 L0 | +0.56 [0.31, 0.80] | `[HOLDOUT]` |
| H2 selectivity of features that went up | −0.004 [−0.071, 0.063] | `[HOLDOUT]` |
| H2 interference of features that went up | +0.005 [−0.004, 0.014] | `[HOLDOUT]` |
| H3 top-2 − random, FGSM | +0.58 [0.50, 0.65] | `[HOLDOUT]` |
| H3 top-2 − random, diffusion | +0.60 [0.53, 0.68] | `[HOLDOUT]` |

On dev, FGSM switches about one more feature on or off than the diffusion attack (H1), but we could not
detect a difference in how target-specific the features each attack pushes up are, or in how much they overlap with the
target's features (H2: inconclusive). Both attacks act through a handful of features: resetting the 2 most-changed ones undoes 77% (FGSM)
and 92% (diffusion) of attacks, against 19% and 32% for 2 random active features (H3, `results/figures/dev/fig3_causal.png`). Every H1 to H3
decision is the same with SAE seeds 1 and 2 and with four other diffusion noise seeds (`results/robustness/`). The size of
the H3 effect does depend on the SAE seed (FGSM +0.39 to +0.58, diffusion +0.45 to +0.61). We also repeated the dev
analysis on a second computer, where rounding differences lead to a different SAE for the same seed. The H1 and H3 decisions
held in all 7 variants, but H2 did not: it was inconclusive in 3, partly supported in 2 and contradicted in 2
(`results/platform_check/`). We therefore draw no conclusion from H2: its intervals cover the choice of images, not of SAE.

**Other SAEs, other victims (dev, exploratory, run after the prereg was final).** We repeated H1 to H3 with 20 SAE seeds on the
same victim and on 10 newly trained victims (`results/generality/`, `results/figures/dev/fig5_generality.png`). H1 and H3 were
supported in every case. H2 averaged close to zero. The FGSM effect for H3 in the main run (+0.58) is at the top of the range over SAE
seeds; +0.49 is more typical. Three further checks change how we read these results:

- **H1 reflects a larger push.** At equal pixel change FGSM moves the hidden activation 27% further than the diffusion attack.
  When FGSM's change is rescaled to the same length, the H1 difference disappears (−0.10 over 20 SAEs, +0.02 over 10 victims). PGD
  behaves like FGSM. So FGSM is not shown to be a broader *kind* of attack.
- **H3 shows concentration, not special features.** The top 2 features hold about half of the attack's change. Moving the whole
  activation back towards clean by the same distance undoes almost as many attacks (on 10 victims 71% against 75% for FGSM, 94% against 94% for
  diffusion).
- **The two attacks mostly use the same features.** Of the 2 most-changed features, 1.25 are shared on average. Resetting the
  *other* attack's 2 features undoes 68% of FGSM and 90% of diffusion attacks, against 74% and 93% with the attack's own (10 victims).
  Using another image with the same original and target digit still works for 63% and 84%, so the features depend mainly on
  which digit is turned into which.

On 5 CNNs these three checks give the same picture: the H1 difference falls from +4.9 to +0.4 at equal hidden change, resetting the top 8 values does no better than
an equal step straight back, and the attacks share 4.0 of their top 8 values (`results/generality/`).

**CNN replication (dev, exploratory).** On a small CNN with a convolutional SAE the same pattern holds: FGSM
changes more (position, feature) values (+6.6 switched [5.1, 8.0]), H2 is inconclusive, and resetting the top 2
of 2,048 values beats 2 random ones for both attacks (`results/cnn/attack_features/`).

### 3.3 H4: superposition and relative robustness

`[HOLDOUT: primary result on participation_ratio_per_width, secondary on the score.]` The dev numbers below use the
superposition score (the measure at the time; the dev slope on the participation ratio was not computed).

Across all 30 victims the slope of D = robustness_FGSM − robustness_diffusion on the superposition score was
positive on dev (+3.8 [0.55, 5.50]), the **opposite** of H4. `[HOLDOUT]`.

This slope comes entirely from the 5 L1 victims, which have the lowest scores and are the only ones more robust to
the diffusion attack than to FGSM (`results/h4/dev/figures/d_vs_superposition.png`). Among the 25 standard victims
the slope is negative (−3.1), but that trend is confounded with width: wider victims have lower scores and are
easier to fool with diffusion. We added this standard-only slope to the prereg as a labelled secondary analysis
after seeing the dev data. `[HOLDOUT secondary]`.

### 3.4 H5: adversarial training

FGSM adversarial training (5 seeds) lowered the superposition score from 0.080 to 0.062 (difference −0.018
[−0.022, −0.014]; PGD −0.015 [−0.019, −0.011]) and raised robustness to FGSM from 0.26 to 0.78. It also raised
robustness to the diffusion attack from 0.11 to 0.76, although no diffusion example was seen in training. The
SAE-free participation ratio per width moved the other way (0.075 → 0.098), so "less superposition" depends on
the measure. The literature shows the same split: Gorton and Lewis (2025) report less superposition after adversarial
training, Bereska et al. (2025) report cases with more effective features. This first run needs no holdout images and was
seen before the prereg was final, so it is exploratory. The confirmatory run uses fresh seeds 20 to 24: `[HOLDOUT: H5 fresh
seeds]`.

### 3.5 Human study: do people still see the original digit?

An attack only counts as adversarial if the image still shows the original digit. So far the SVM has judged that.
Here we ask people. Three annotators each labelled the same 120 dev images (50 diffusion, 30 FGSM, 40 clean), in a
shuffled order, choosing a digit or "unclear". The page did not say that some images were altered. All 80 attacked
images are joint successes: the victim predicts the target and the SVM still predicts the original digit. The study
is descriptive and exploratory, as stated in `prereg.md`.

| Images | Original digit | Target digit | Unclear | Fleiss' κ |
|---|---|---|---|---|
| Clean (40) | 0.83 [0.73, 0.91] | – | 0.04 [0.01, 0.08] | 0.74 |
| FGSM (30) | 0.62 [0.48, 0.77] | 0.07 [0.02, 0.12] | 0.11 [0.04, 0.20] | 0.60 |
| Diffusion (50) | 0.52 [0.40, 0.64] | 0.20 [0.11, 0.30] | 0.06 [0.03, 0.10] | 0.63 |

Values are shares of answers, with 95% bootstrap intervals over images (`results/study/`). Agreement over all
images is κ = 0.66.

- **People recognise the original digit less often in attacked images than in clean ones.** Clean images are not
  read perfectly either (0.83), because 8×8 digits are hard to read, so 0.83 and not 1 is the fair reference.
- **The SVM is a generous judge.** It accepted all 80 attacked images, but people gave the original digit in only
  52% (diffusion) and 62% (FGSM) of answers. Joint success as measured with the SVM therefore probably overstates
  how often an attack keeps the digit.
- **Some diffusion images look like the target digit to people.** At least two of the three annotators chose the
  target for 11 of 50 diffusion images and for none of the 30 FGSM images. For those 11, the edit seems to have
  changed the digit itself, so the victim's answer is arguably not a mistake.
- **We do not claim that either attack preserves the digit better.** The intervals for the original digit overlap.
- **Images that keep the digit for people do not look different inside the network.** We split the attacked images by
  whether most annotators still gave the original digit (19 of 30 FGSM, 27 of 50 diffusion) and compared the features
  switched, the selectivity and interference of features that went up, and RMSE. All eight intervals contain 0
  (`results/human_vs_features/`). This check is post hoc, and with groups this small only large differences would show.

**Limits.** Three annotators from our own circle, few images per condition, and only attacks that had already passed
the SVM, so these rates do not describe all attacks. The intervals resample images, not annotators. Two files we first received
had not been produced by the labelling page; we rejected them before any analysis, and those two annotators then
labelled the images on the page.

### 3.6 Defense (notebook Task 5)

Guided purification (t = 30, w = 4) recovers 70% of joint successes on dev, plain purification 41%. Classifying
the noisy image directly recovers 80%, so purification helps only when an image is needed, not for the label.

## 4. Discussion

`[Rewrite after the holdout.]` On dev, the two attacks differ in **how far** they push the victim's hidden layer, but we found no
difference in **which** features they push. FGSM switches more features at the same pixel change, and that difference disappears once
the hidden change is equally large. Both attacks are concentrated in a few features, mostly the same ones, set mainly by which digit is
turned into which. So we find no sign that "natural" adversarial examples work through a different mechanism inside this network. This says
nothing direct about superposition itself, which we could not measure reliably. The human study adds a caution: some of them are not adversarial at all, because the edit changed the
digit people see. The
controlled-superposition experiment (H4) is dominated by how superposition was varied: an L1 penalty changes
robustness very differently from changing width, and the superposition score does not separate those effects.

**Measuring superposition is the weak link.** We checked our two measures where the answer is known. In the toy
model (20 features in 5 dimensions, true superposition 1.0 to 4.8 features per dimension), the overlap of the true
feature directions tracks superposition (Spearman 0.97), but neither measure we can compute on a real network does:
the SAE superposition score stays at 0.14 to 0.17 (Spearman −0.39), close to what random directions would give, and
the participation ratio per width stays near 1 (−0.58) (`results/toy_measure_check/`). On the real victims, two SAEs
trained on the same victim rank victims of the same type only weakly alike (Spearman 0.46 over 120 victims), and
20 of the 30 H4 victims' SAEs have more than 20% dead features. H4 is therefore reported as exploratory, a decision made
before the holdout run. A better test of H4 would need a superposition measure validated against known ground
truth first. We tried the entropy-based feature count of Bereska et al. (2025) on our 25 toy models. With their type of SAE it tracks the
truth better than our measures (median Spearman 0.81 over 5 SAE seeds) but misses the 0.9 bar we set in advance, and with our TopK SAE it fails
(−0.30), so we did not apply it to the victims (`results/effective_features/`). Their toy models differ from ours, so this is not a
failed replication.

**Limitations.** One tiny victim on 8×8 digits (plus a small CNN); a TopK SAE is only one view of the features
(h1 failed the fidelity bar on attacked images); the superposition measures disagree with each other and neither
tracks known superposition in the toy model; 5 seeds per victim type; the H4 measure's direction and the H4
standard-only analysis were written down after the dev readout, and H5 was seen before the prereg was final (all
listed in `prereg.md`, with dates).

## 5. Reproducibility and AI use

`make reproduce-dev` rebuilds every dev result from a fresh clone in about 15 minutes on a laptop CPU (checked:
every committed number matched on the same Mac; on a Linux computer retrained SAEs differ and H2 decisions change, see `results/platform_check/`), and `make confirmatory` runs the holdout analysis after the prereg commit. All AI-written code and text
is listed in `docs/AI_USE.md`, including the notebook's three implementation exercises, written by Claude Code at
the authors' request; the notebook's written answers are the authors' own.

## References

- Elhage, N. et al. (2022). Toy Models of Superposition. Transformer Circuits Thread.
- Gorton, L., Lewis, O. (2025). Adversarial Examples Are Not Bugs, They Are Superposition. arXiv:2508.17456.
- Stevinson, E., Prieto, L., Barsbey, M., Birdal, T. (2025). Adversarial Attacks Leverage Interference Between Features
  in Superposition. arXiv:2510.11709 (ICML 2026).
- Bereska, L., Tzifa-Kratira, Z., Samavi, R., Gavves, E. (2025). Superposition as Lossy Compression: Measure with Sparse
  Autoencoders and Connect to Adversarial Vulnerability. TMLR. arXiv:2512.13568.
- Das, I., Chaudhari, A., Edara, U., Spisar, M. (2026). Superposition and Adversarial Robustness Under Controlled Scale.
  arXiv:2612.00222.
- Goodfellow, I., Shlens, J., Szegedy, C. (2015). Explaining and Harnessing Adversarial Examples. ICLR.
- Dhariwal, P., Nichol, A. (2021). Diffusion Models Beat GANs on Image Synthesis (classifier guidance). NeurIPS.
- Song, J., Meng, C., Ermon, S. (2021). Denoising Diffusion Implicit Models. ICLR.
- Bricken, T. et al. (2023). Towards Monosemanticity: Decomposing Language Models With Dictionary Learning.
- Gao, L. et al. (2024). Scaling and Evaluating Sparse Autoencoders (TopK SAEs).
- Nie, W. et al. (2022). Diffusion Models for Adversarial Purification (DiffPure). ICML.

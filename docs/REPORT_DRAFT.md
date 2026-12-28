# Do natural adversarial examples exploit superposition?

**Ajay Sharma and Sarthak Monga** · AI5109 Hands-on Deep Learning, Plaksha University · December 2026

> **DRAFT written by Claude Code (26 to 27 Dec 2026) for Ajay and Sarthak to rewrite in their own words** (disclosed in
> `docs/AI_USE.md`). Holdout results come from the single run on 27 Dec, after the final `prereg.md` was on GitHub. Numbers marked
> dev were used to make choices and are exploratory. Check every claim against the cited results file.

## Abstract

We compare two targeted attacks on a small digit classifier: FGSM, which adds a signed gradient step to the pixels, and an attack that steers a diffusion model with the
classifier's gradient. Both change the pixels by the same amount. A sparse autoencoder shows which internal features each attack changes. On 240 holdout images, tested once after the
hypotheses were fixed, FGSM switches 1.2 more features than the diffusion attack, and resetting the 2 most-changed features undoes 71% of FGSM and 91% of diffusion attacks, against 24% and
38% for random active features. Exploratory checks suggest that both attacks act through a few, mostly shared features. That holds on 5 MNIST networks too, but there FGSM switches fewer
features, so the first result is not general. (MNIST was tested on development images only; its final test was not run.) Adversarial training lowers our superposition score. We cannot say whether the attacks exploit superposition: our two measures
of it disagree, and neither tracks known superposition in a toy model.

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
unread, and `prereg.md` discloses it. After the file was final, the notebook's holdout cells were also run on purpose, on 27 and 28 December, with the
frozen settings and the same numbers both times. The hypothesis tests themselves ran once.

## 2. Method

**Data and models.** scikit-learn digits, the notebook's split, its pretrained victim (64→96→64→10), denoiser,
noisy classifier and SVM judge (`src/models.py`, which reproduces the notebook exactly; `tests/test_models.py`).
Of 440 eligible test images, 200 form the **dev batch** (every choice was made on it) and 240 the **holdout**
(kept for the final tests; see the disclosure in Section 1).

**Attacks** (notebook Tasks 2 to 4). Diffusion attack: noise to t = 15, then 15 DDIM steps (one per time index) with the victim-guided
noise prediction ε − w·b_t·∇ log p(target | x̂₀), w = 8. FGSM: eta = 0.28, chosen so its RMSE matches the diffusion
attack's (0.238 vs 0.237). Both target the victim's top wrong class. Settings were chosen on dev
(`docs/FROZEN_SETTINGS.md`): for the diffusion attack, the highest joint success among settings keeping label preservation ≥ 0.75, a cutoff we chose ourselves.
FGSM's eta was chosen only to match the RMSE; its label preservation is 0.73, below that cutoff.

| Attack (dev) | RMSE | targeted success | joint success (victim fooled, SVM still sees original) |
|---|---|---|---|
| Diffusion | 0.237 | 0.77 | 0.55 |
| FGSM | 0.238 | 0.785 | 0.52 |

At this matched RMSE the diffusion images are somewhat closer to real digits, though not on par with clean ones: RMSE to the nearest training digit
0.326 vs 0.350 for FGSM (clean 0.266), and the denoiser predicts their noise almost as well as for clean digits
(error 0.355 vs 0.403 for FGSM, clean 0.352; this second proxy favours the diffusion attack by construction)
(`results/manifold/`).

**Features.** A TopK sparse autoencoder (k = 8, 256 features) on the victim's second hidden layer (h2), trained
on the training images. On dev it explains 0.95 of the variance of clean activations and 0.89 / 0.86 of
attacked ones (diffusion / FGSM), above our 0.85 bar. For each image, dz = z(attacked) − z(clean).

**Metrics.** Breadth: features switched on or off (primary), and features with |dz| > 0.1. Kind: mean target
selectivity and interference (largest cosine with a top target-selective feature) of the top-changed features
that went up. Cause: the fraction of attacks undone when the top-2 changed features are reset to their clean
values, minus the same with 2 random active features. All intervals are 95% percentile bootstrap (1,000, seed 0);
H1 and H2 compare the two attacks on the images both hit (paired). H3 uses each attack's own hits (holdout: 189 for FGSM, 193 for diffusion); only its
FGSM − diffusion difference is paired.

**Victims with controlled superposition (H4, H5).** 30 retrained MLPs: h2 width 32 to 512 and an L1 penalty
variant at width 64, 5 seeds each. Superposition score: mean squared cosine between the decoder directions of
frequent SAE features. Participation ratio per width: the effective number of directions the h2 activations use,
divided by the width (no SAE). A reliability study of 120 victims, 20 seeds of each type (`results/measure_reliability/`) found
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

The holdout run used 240 images that no choice was made on, and both attacks hit 177 of them (dev: 140 of 200).

| | Holdout [95% CI] | Decision | Dev [95% CI] |
|---|---|---|---|
| H1 switched, FGSM − diffusion (primary) | **+1.19 [0.84, 1.53]** | **supported** | +0.96 [0.57, 1.33] |
| H1 L0, FGSM − diffusion | +0.68 [0.46, 0.89] | supported | +0.56 [0.31, 0.80] |
| H2 selectivity of features that went up | +0.020 [−0.045, 0.085] | inconclusive | −0.004 [−0.071, 0.063] |
| H2 interference of features that went up | +0.000 [−0.009, 0.010] | inconclusive | +0.005 [−0.004, 0.014] |
| H3 top-2 − random active, FGSM | **+0.47 [0.39, 0.54]** | **supported** | +0.58 [0.50, 0.65] |
| H3 top-2 − random active, diffusion | **+0.53 [0.46, 0.61]** | **supported** | +0.60 [0.53, 0.68] |

(`results/confirmatory/attack_features/hypotheses.md`)

- **H1 is supported.** At the same pixel change FGSM switches about 1.2 more features on or off than the diffusion attack.
  *Limit:* on dev this reflects a larger push, not a broader kind of attack (see below).
- **H2 is inconclusive.** We could not detect a difference in how target-specific the features each attack pushes up are, or in
  how much they overlap with the target's features. This holds for our fixed SAE only.
- **H3 is supported.** Resetting the 2 most-changed features undoes 71% of FGSM and 91% of diffusion attacks, against 24% and 38% for
  2 random active features (`results/figures/holdout/fig3_causal.png`). The effect does not clearly differ between the attacks (−0.06
  [−0.15, 0.04]). *Limit:* on dev, moving the whole activation back does almost as well at equal progress towards clean (see below).

**How stable is this? (dev, exploratory)** Every H1 to H3
decision is the same with SAE seeds 1 and 2 and with four other diffusion noise seeds (`results/robustness/`). The size of
the H3 effect does depend on the SAE seed (20 seeds: FGSM +0.39 to +0.59, diffusion +0.45 to +0.62). We also repeated the dev
analysis on a second computer, where rounding differences lead to a different SAE for the same seed. The H1 and H3 decisions
held in all 7 variants, but H2 did not: it was inconclusive in 3, partly supported in 2 and contradicted in 2
(`results/platform_check/`). We therefore draw no conclusion from H2: its intervals cover the choice of images, not of SAE.

**Other SAEs, other victims (dev, exploratory, run after the prereg was final).** We repeated H1 to H3 with 20 SAE seeds on the
same victim and on 10 newly trained victims (`results/generality/`, `results/figures/dev/fig5_generality.png`). H1 and H3 were
supported in every case. H2 stayed small: the selectivity difference averaged −0.006 over the SAE seeds and −0.024 [−0.037, −0.012] over the 10 victims. The
second is in the predicted direction, but it was supported in only 7 of 30 cases. The FGSM effect for H3 in the main run (+0.58) is at the top of the range over SAE
seeds; +0.49 is more typical. Three further checks change how we read these results:

- **H1 reflects a larger push.** At equal pixel change FGSM moves the hidden activation 27% further than the diffusion attack on the main victim, and 32% further on the 10 others.
  When FGSM's change is rescaled to the same length, the H1 difference disappears (−0.10 over 20 SAEs, +0.02 over 10 victims). A
  regression that controls for the size of the change leaves a small difference (+0.09 and +0.21 [0.14, 0.28]). PGD
  behaves like FGSM. So FGSM is not shown to be a broader *kind* of attack.
- **H3 shows concentration, not special features.** The top 2 features hold about half of the attack's change. Moving the whole
  activation back until it has made the same progress towards clean undoes almost as many attacks (on 10 victims 71% against 75% for FGSM, 94%
  against 94% for diffusion). With an edit of the same length, moving straight back undoes more than the 2 features do (85% and 99%).
- **The two attacks mostly use the same features.** Of the 2 most-changed features, 1.25 are shared on average on the main victim and 1.37 on the 10 others. Resetting the
  *other* attack's 2 features undoes 68% of FGSM and 90% of diffusion attacks, against 74% and 93% with the attack's own (10 victims).
  Using another image with the same original and target digit still works for 63% and 84%, so much of the sharing
  comes from which digit is turned into which. On the main victim the image matters more: 44% and 71%, against 58% and 87% for the same image.

On 5 CNNs the picture is similar: the H1 difference falls from +4.9 to +0.4 at equal hidden change, resetting the top 8 values does no better than
equal progress straight back, and the attacks share 4.0 of their top 8 values. There the sharing depends more on the image: the other attack's top 8
values undo 31% and 55% on the same image, but 20% and 29% on another image with the same digits (`results/generality/`).

**CNN replication (dev, exploratory).** On a small CNN with a convolutional SAE the same pattern holds: FGSM
changes more (position, feature) values (+6.6 switched [5.1, 8.0]), H2 is inconclusive, and resetting the top 2
of 2,048 values beats 2 random ones for both attacks, but by much less than on the MLP: +0.10 [0.06, 0.15] for FGSM and +0.16 [0.10, 0.21] for diffusion,
against +0.58 and +0.60 (`results/cnn/attack_features/`).

### 3.3 H4: superposition and relative robustness

H4 is exploratory: neither measure of superposition passed our toy-model check (Section 4), and the direction of the primary measure was
written down after the dev results. D is robustness to FGSM minus robustness to the diffusion attack, and H4 predicts a negative slope of D
on superposition.

| Slope of D on | Victims | Holdout [95% CI] | Direction H4 predicts? |
|---|---|---|---|
| Participation ratio per width (primary) | all 30 | −1.24 [−1.97, −0.66] | yes |
| Participation ratio per width | 25 standard | −0.44 [−0.57, −0.31] | yes |
| SAE superposition score (secondary) | all 30 | +4.44 [1.39, 6.04] | **no, opposite** |

By the written rule the primary slope counts as supported, but **we do not conclude that superposition matters here**, because the two
measures give opposite answers on the same victims. The 5 L1 victims are the likely reason: on dev, the slope on the score changes sign without them (see below; we did not compute this on the holdout). They are the only victims more robust to the diffusion
attack (0.43) than to FGSM (0.35), and they have the lowest superposition score (0.038) but one of the highest participation ratios per width
(0.126). Among the standard victims both measures mostly follow the width: the participation ratio per width falls from 0.147 to 0.010 between
width 32 and width 512, so that slope cannot separate superposition from width (`results/h4/confirmatory/`).

On dev, the slope on the score was also opposite to H4 (+3.8 [0.55, 5.50]), and among the 25 standard victims it was negative (−3.1). After the
holdout run we also computed the dev slope on the participation ratio per width: −1.31 for all victims and −0.59 for the standard ones (from
`results/h4/dev/per_victim.csv` and `results/victims/superposition.csv`). So each measure gives the same sign on dev and holdout.

### 3.4 H5: adversarial training

FGSM adversarial training (5 seeds) lowered the superposition score from 0.080 to 0.062 (difference −0.018
[−0.022, −0.014]; PGD −0.015 [−0.019, −0.011]) and raised robustness to FGSM from 0.26 to 0.78. It also raised
robustness to the diffusion attack from 0.11 to 0.76, although no diffusion example was seen in training. The
SAE-free participation ratio per width moved the other way (0.075 → 0.098), so "less superposition" depends on
the measure. The literature shows the same split: Gorton and Lewis (2025) report less superposition after adversarial
training, Bereska et al. (2025) report cases with more effective features. This first run was seen before the prereg was final, so it is
exploratory.

**The confirmatory run on fresh seeds 20 to 24 repeats it: H5 is supported.** The score fell from 0.081 to 0.062 (−0.019 [−0.021, −0.017]), the
participation ratio per width again rose (0.073 → 0.100), and robustness on dev images rose from 0.28 to 0.77 against FGSM and from 0.10 to 0.73
against the diffusion attack (`results/confirmatory/h5/`). *Limits:* there are 5 seeds per group, and the two groups' SAEs differ in quality. On seeds 0 to 4 the standard victims' SAEs have
38% dead features, above our 20% gate, and the FGSM-trained ones 20% (`results/victims/`). SAEs of this size on the confirmatory seeds 20 to 24 fail it too: 37% and 21% (mean of 3 SAE seeds per victim). We checked whether this explains
the result (exploratory, post hoc, `results/h5_sae_quality/`). With a dictionary twice the layer width, both groups pass our quality gates (12% and 2% dead
features), and the score still falls by 0.017 [0.015, 0.018] over all 10 victims per group. With 1 times the width the fall is 0.015, and with the original 4 times 0.018. So
the result does not depend on SAEs that fail the gates. The score did not track known superposition in the toy model, so this shows that the *score* falls, not that
superposition does.

### 3.5 Human study: do people still see the original digit?

Throughout the project, the SVM decides whether an attacked image still shows the original digit. That is a
convenient judge, but the real question is whether a person would still read the same digit. To check this, we ran
a small labelling study on the dev batch.

**Setup.** We showed 120 dev images to three annotators: 50 diffusion attacks, 30 FGSM attacks and 40 clean images.
Every annotator saw all 120, in a shuffled order, and picked a digit from 0 to 9 or "unclear". The page never said that
some images had been altered. All 80 attacked images were joint successes, meaning the victim gave the target class and
the SVM still gave the original digit. As `prereg.md` says, the study is descriptive and exploratory.

| Images | Original digit | Target digit | Unclear | Fleiss' κ |
|---|---|---|---|---|
| Clean (40) | 0.83 [0.73, 0.91] | – | 0.04 [0.01, 0.08] | 0.74 |
| FGSM (30) | 0.62 [0.48, 0.77] | 0.07 [0.02, 0.12] | 0.11 [0.04, 0.20] | 0.60 |
| Diffusion (50) | 0.52 [0.40, 0.64] | 0.20 [0.11, 0.30] | 0.06 [0.03, 0.10] | 0.63 |

Each value is the share of answers, with a 95% bootstrap interval over images (`results/study/`). Fleiss' κ over all
120 images is 0.66, so the three annotators agreed fairly well.

**What we found.**

- **Even clean digits are hard to read.** Annotators gave the right digit for clean images in 83% of answers, not
  100%, because 8×8 images are small and blurry. So 0.83 is the fair baseline to compare the attacks with.
- **Attacked images keep the original digit less often.** People gave the original digit in 62% of answers for FGSM
  and 52% for diffusion, both below the clean baseline. The SVM had accepted every one of these 80 images. This means
  the SVM is a generous judge, and our joint success rates probably overstate how often an attack really keeps the
  digit.
- **Some diffusion attacks turn into the target digit.** For 11 of the 50 diffusion images, at least two of the three
  annotators chose the target digit. This never happened for the 30 FGSM images. In those 11 cases the attack seems to
  have changed the digit itself, so the victim's answer can hardly be called a mistake.
- **Neither attack clearly keeps the digit better.** The intervals for the original digit overlap (FGSM 0.48 to 0.77,
  diffusion 0.40 to 0.64), so we make no claim either way.
- **Inside the network, the two groups look alike.** We split the attacked images by whether most annotators still
  gave the original digit (19 of 30 FGSM and 27 of 50 diffusion images kept it) and compared four measures between the
  groups: features switched, selectivity and interference of the features that went up, and RMSE. All eight intervals
  contain 0 (`results/human_vs_features/`). This comparison was decided after seeing the data, and the groups are small,
  so it would only catch large differences.

**Limits.** We had only three annotators, all from our own circle, and few images per condition. We only showed
attacks that had already passed the SVM, so these rates do not describe all attacks. The intervals resample images,
not annotators, so they do not show how a different set of people might answer. Two of the files we first received
had not been made by the labelling page. We set them aside before any analysis, and those two annotators then labelled
the images on the page.

### 3.6 Defense (notebook Task 5)

Guided purification (t = 30, w = 4) recovers 70% of joint successes on dev, plain purification 41%. Classifying
the noisy image directly recovers 80%, so purification helps only when an image is needed, not for the label.

### 3.7 Does it carry over to MNIST? (dev images, exploratory)

We repeated H1 and H3 on 28 × 28 MNIST with 5 newly trained CNNs, a denoiser trained with the course's U-Net and new SAEs (`results/mnist/dev/`). Five
predictions were fixed before any MNIST model was trained (`prereg_mnist.md`). A prediction holds if at least 4 of the 5 victims support it.

**The final test on unseen MNIST images was not run.** We had set quality gates in advance, and one failed: FGSM fooled victim 1 on 48.0% of the dev
images, and the gate was 50%. Our rule was to stop in that case. Everything below comes from 500 dev images and confirms nothing.

| Prediction | Victims supporting it | Mean over 5 victims (range) |
|---|---|---|
| M1: FGSM switches more features at equal pixel change (overall RMSE within 2%) | **0 of 5** (contradicted for 4) | −1.03 (−1.51 to −0.41) |
| M2: most of that is the size of the push | 0 of 5 (M1 fails, so there is no such effect to explain) | at equal hidden change −0.24 (−0.59 to +0.40) |
| M3: top 2 features beat 2 random active ones | **5 of 5** | FGSM +0.38 (0.33 to 0.46), diffusion +0.55 (0.48 to 0.60) |
| M4: the top 2 are no better or worse than equal progress straight back (within 0.10) | 1 of 5 | FGSM −0.09 (−0.12 to −0.06), diffusion −0.03 (−0.07 to 0.00) |
| M5: the other attack's top 2 work better than those of another image with the same target | **5 of 5** | FGSM +0.41 (0.38 to 0.44), diffusion +0.33 (0.27 to 0.40) |

- **H1 does not carry over on these dev images.** On MNIST FGSM switches about one feature *fewer*. The dev sweep chose much stronger guidance for the diffusion attack here (w = 64 against 8), and FGSM
  no longer pushes the hidden layer further (0.98 times the diffusion attack's push, against 1.27 on the 8 × 8 digits). So the direction of H1 was not
  the same in our two setups. On the images both attacks hit, FGSM's RMSE is the larger one
  (0.30 against 0.28), so a smaller FGSM change is not the reason.
- **Stronger guidance is part of the reason, but not all of it.** The two setups differ in dataset, victim, denoiser, start step and guidance. We varied only the guidance and matched FGSM's pixel change
  again each time (`results/guidance_strength/`, reading rule fixed before the run). As guidance gets stronger, the H1 difference falls in both setups: from +1.42 at w = 4 to +0.90 at w = 64 on the digits (10 victims), and
  from −0.05 at w = 8 to −1.03 at w = 64 on MNIST (5 victims). On the digits FGSM switches more features at every strength we tried. On MNIST it never clearly does: at w = 8, the digits' setting, the difference is
  −0.05 [−0.58, 0.41]. So H1 on the digits does not hinge on the guidance setting, and something else in the MNIST setup removes it. *Limits:* a stronger attack also changes more pixels and hits other
  images. Over all images, not only those both attacks hit, the MNIST difference at w = 8 is +0.99 [0.52, 1.47], so there the sign does depend on the guidance.
- **The size of the push is only part of the story.** At equal hidden change the average difference shrinks from −1.03 to −0.24, but it varies between victims (−0.59 to +0.40).
- **H3 carries over (dev).** Resetting the top 2 features undoes 57% of FGSM and 61% of diffusion attacks, against 19% and 7% for 2 random active ones. As on the digits,
  moving straight back by the same progress undoes about as many (66% and 64%). We could show that the two are within 0.10 of each other for only 1 of 5 victims; the other 4 are inconclusive.
  For FGSM, moving straight back is slightly better on every victim.
- **The attacks share features here too** (1.16 of the top 2). Resetting the other attack's top 2 undoes 57% of FGSM and 40% of diffusion attacks, against 57% and 50% for the attack's
  own. Features from another image with the same two digits undo 42% and 24%.

*Choices made along the way.* The first SAEs had 54% to 59% dead features, so we moved to 256 features with k = 16, the only allowed variant that passed on all victims. The best attack setting of
the first grid was in its corner, so we extended the grid once. Both choices were made before any feature result was seen.

## 4. Discussion

**Do natural adversarial examples work differently inside the network?** Mostly not. On the 8 × 8 digits, the holdout confirms that FGSM switches
more features at the same pixel change (H1) and that both attacks are concentrated in a few features (H3). We could not detect a difference in the kind of
features they push (H2). The exploratory checks suggest why: FGSM moves the hidden layer 27% (main victim) to 32% (10 others) further at the same pixel change, and
at equal hidden change most or all of the H1 difference disappears. The two attacks also share most of their top features, largely because the same digit
is turned into the same target. We did not test these two explanations on the holdout.

MNIST (dev only) shows which parts to trust. Concentration in a few features and sharing between the attacks appear on all 5 new victims. H1 does not: there the
diffusion attack switches more features. So "FGSM changes more features" is a confirmed result for our digits setup, not a general property of the two attacks. The
simplest reading is that both attacks act through a few, largely shared features, and that how many features switch differs between setups. Stronger guidance lowers the H1 difference in both setups,
but does not explain the reversal alone (Section 3.7).

**Do they exploit superposition?** We cannot say. Our two measures of superposition disagree about H4 on the same victims, and neither tracks
superposition where it is known. Adversarial training lowers the SAE score in both of our runs (H5) and transfers to an attack that was never trained on, but it raises
the other measure.

**Are they adversarial at all?** Not always. People often did not see the original digit in the attacked images (Section 3.5), and some
diffusion images looked like the target digit.

**Where the holdout and dev differ.** No H1, H2, H3 or H5 decision changed. The sizes did:

- H3 is smaller on the holdout for both attacks (FGSM 0.47 against 0.58, diffusion 0.53 against 0.60). Resetting random active features works better there
  (24% and 38%, against 19% and 32%), and the FGSM top-2 reset works less well (71% against 77%). The dev value for FGSM was already at the top of the range over SAE seeds.
- H1 is larger (1.19 against 0.96), close to the dev average over 20 SAE seeds (1.18).
- H2 selectivity changed sign (+0.020 against −0.004), with both intervals containing 0.
- H4 reads "supported" on the holdout and "contradicted" on dev, but with different primary measures: the measure was changed by a rule fixed
  after the dev H4 result but before the reliability results were known. The images are not the reason: on the score both slopes are positive (+3.8 on
  dev, +4.4 on the holdout), and on the participation ratio both are negative (−1.3 and −1.2).
- Attack success is similar: targeted 0.79 and 0.80 on the holdout against 0.785 and 0.77 on dev (FGSM, diffusion), and joint 0.51 and 0.55 against 0.52 and 0.55.

**Measuring superposition is the weak link.** We checked our two measures where the answer is known. In the toy
model (20 features in 5 dimensions, true superposition 1.0 to 4.8 features per dimension), the overlap of the true
feature directions tracks superposition (Spearman 0.97), but neither measure we can compute on a real network does:
the SAE superposition score stays at 0.14 to 0.17 (Spearman −0.39), a little below the 0.20 that random directions would give, and
the participation ratio per width stays near 1 (−0.58) (`results/toy_measure_check/`). On the real victims, two SAEs
trained on the same victim rank victims of the same type only weakly alike (Spearman 0.46 over 120 victims), and
20 of the 30 H4 victims' SAEs have more than 20% dead features. H4 is therefore reported as exploratory, a decision made
before the holdout run. A better test of H4 would need a superposition measure validated against known ground
truth first. We tried the entropy-based feature count of Bereska et al. (2025) on our 25 toy models. With their type of SAE it tracks the
truth better than our measures (median Spearman 0.81 over 5 SAE seeds) but misses the 0.9 bar we set in advance, and with our TopK SAE it fails
(−0.30), so we did not apply it to the victims (`results/effective_features/`). Their toy models differ from ours, so this is not a
failed replication.

**Limitations.** The confirmed results come from one tiny victim on 8×8 digits; the CNNs, retrained victims and MNIST were tested on dev only, and the final MNIST test was
not run because a quality gate failed; the holdout run uses one SAE; the explanations of H1 and H3 were tested on dev only; a TopK SAE is only one view of the features
(h1 failed the fidelity bar on attacked images); the superposition measures disagree with each other and neither
tracks known superposition in the toy model; 5 seeds per victim type; the H4 measure's direction and the H4
standard-only analysis were written down after the dev readout, and H5 was seen before the prereg was final (all
listed in `prereg.md`, with dates).

## 5. Reproducibility and AI use

`make reproduce-dev` rebuilds the main dev results from a fresh clone in about 20 minutes on a laptop CPU. On 27 Dec every number it rebuilt matched the
committed one on the same Mac. On a Linux computer retrained SAEs differ and H2 decisions change (`results/platform_check/`). The command does not rerun the
measure reliability studies, the toy measure check or the human-study analyses, which have their own scripts, or the MNIST study (`make mnist-train mnist guidance`, about 35 minutes on a Mac with its GPU, needs the MNIST files). `make confirmatory` runs the holdout analysis. All AI-written code and text
is listed in `docs/AI_USE.md`, including the notebook's three implementation exercises, written by Claude Code at
the authors' request; the ideas in the notebook's written answers are the authors' own, and `docs/AI_USE.md` says where AI helped with their wording.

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

# Do natural adversarial examples exploit superposition?

**Ajay Sharma and Sarthak Monga** · AI5109 Hands-on Deep Learning, Plaksha University · December 2026

> **How this report was written.** Claude Code drafted the first version of the whole report. Sarthak then replaced sections 3.1, 3.5, 3.6 and 3.7 with reworded versions
> and used an AI tool to restructure sentences. The abstract and sections 1, 2, 3.2, 3.3, 3.4, 4 and 5 are still Claude Code's draft, with corrected facts. Claude Code compared the numbers in all sections with the results files. `docs/AI_USE.md` has the details.
> The holdout results for H1 to H5 come from a single run on 27 Dec 2026, after the final `prereg.md` was on GitHub. Numbers marked dev were used to make choices and are exploratory.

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
improving robustness. Das et al. (2026) report that two published measures disagree on whether adversarial training lowers superposition. In their tests, scale explains
the fall in the toy model but not the rise in the effective feature count, and they suggest that the disagreement may depend on the set of models rather than on the measure.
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

### 3.1 Toy Model

The toy model helps us understand how superposition can make a neural network more vulnerable to targeted attacks. It compresses 20 sparse features into just 5 neurons. We trained 25 models in total, covering 5 different sparsity levels with 5 random seeds for each level.

When the features are dense, each neuron represents approximately 1.0 feature. Under these conditions, the attack changes the target output by only 0.012 (ε = 0.1). However, as the features become sparser, more of them need to share the same neurons. At the highest sparsity level (S = 0.99), each neuron represents approximately 4.8 features, and the same attack changes the target output by 0.297. This is 24 times larger than the change observed with dense features.

An important detail is that the attack never directly modifies the target feature. Instead, the change happens because other features sharing its direction are affected, indirectly influencing the target output.

This relationship is also reflected in the results across all 25 models. The Spearman correlation between the number of features per neuron and vulnerability is ρ = 0.98. This suggests a strong relationship between feature superposition and vulnerability to the attack.

There is, however, an important limitation. In this toy model, the feature structure and the effects of superposition are known exactly. The results support the idea behind our hypothesis, but they do not establish that the same mechanism explains the behaviour of the digit classification model.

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

### 3.5 Human Study

Throughout this project, the SVM is used to determine whether an attacked image still represents its original digit. While this provides a convenient way to evaluate the attacks, it does not necessarily reflect how a person would interpret the image. To investigate this difference, we conducted a small human labelling study using 120 images from the development set.

#### Setup

The study included 120 images: 50 diffusion attacks, 30 FGSM attacks and 40 clean images. Each image was labelled by three annotators, who selected a digit between 0 and 9 or marked the image as "unclear". The images were presented in a shuffled order, without indicating which ones had been modified.

All 80 attacked images were joint successes. In other words, the victim model predicted the target class while the SVM continued to recognise the original digit. As described in the study protocol, the results are intended to be descriptive and exploratory rather than conclusive.

| Images | Original digit | Target digit | Unclear | Fleiss' κ |
|---|---|---|---|---|
| Clean (40) | 0.83 [0.73, 0.91] | – | 0.04 [0.01, 0.08] | 0.74 |
| FGSM (30) | 0.62 [0.48, 0.77] | 0.07 [0.02, 0.12] | 0.11 [0.04, 0.20] | 0.60 |
| Diffusion (50) | 0.52 [0.40, 0.64] | 0.20 [0.11, 0.30] | 0.06 [0.03, 0.10] | 0.63 |

Each value represents the proportion of annotator responses, with a 95% bootstrap confidence interval calculated over images. Fleiss' κ across all 120 images was 0.66, indicating fairly good agreement between the annotators.

#### What we found

**Clean images are not always easy to recognise.**

Even without any attack, annotators correctly identified the original digit in 83% of their responses. Therefore, the clean-image accuracy of 0.83 provides a more realistic baseline than assuming that every digit should be recognised correctly.

**Attacks make it harder to recognise the original digit.**

The original digit was identified in 62% of responses for FGSM attacks and 52% for diffusion attacks. Both results are noticeably lower than the clean-image baseline. This is particularly interesting because the SVM accepted all 80 attacked images as still representing their original digits.

This suggests that the SVM may be too forgiving when evaluating whether an attack has preserved the original digit. As a result, the joint success rates could overestimate how often the attacks actually preserve the digit from a human perspective.

**Some diffusion attacks appear to change the digit itself.**

For 11 of the 50 diffusion images, at least two out of the three annotators identified the target digit rather than the original one. This did not happen in any of the 30 FGSM images.

In these cases, the attack appears to have changed the visual identity of the digit, rather than simply causing the victim model to misclassify it. Therefore, treating the victim's prediction as an ordinary classification error would not fully capture what happened.

**Neither attack clearly performs better at preserving the original digit.**

The confidence intervals for original-digit recognition overlap between FGSM (0.48–0.77) and diffusion (0.40–0.64). Based on these results, there is insufficient evidence to claim that either attack preserves the original digit better than the other.

**The internal feature changes do not clearly distinguish the two groups.**

We also examined whether the internal behaviour of the network differed depending on whether people could still recognise the original digit. The attacked images were divided into two groups based on the majority annotator response: 19 of 30 FGSM images and 27 of 50 diffusion images were still recognised as their original digits.

Four measures were compared between these groups: the number of features switched, the selectivity and interference of the features that increased, and the pixel change (RMSE).

All eight confidence intervals included zero. This means that we did not find a clear difference in these internal measures between images that people could and could not recognise. However, this comparison was exploratory, and the groups were relatively small. It may therefore fail to detect differences that are not particularly large.

#### Blind check on the holdout set

A separate check was performed on 24 randomly selected holdout diffusion attacks, including both successful and unsuccessful attacks, labelled by Sarthak alone. The original and target labels were hidden during the labelling process.

The original digit was identifiable in 14 of the 24 images, corresponding to 0.583. In comparison, the SVM continued to identify the original digit in 19 of the 24 images, corresponding to 0.792. Six of the 24 images were marked as unclear, and these count as not preserved.

Although this is a relatively small sample, the result follows the same pattern observed in the main human study: the SVM tends to accept more images as preserving their original digit than a human observer would.

#### Limitations

There are several limitations to consider when interpreting these results. First, the study involved only three annotators, all from the same general circle, and the number of images in each condition was relatively small.

Second, only attacks that had already passed the SVM evaluation were included in the main study. Therefore, these results should not be interpreted as describing the behaviour of all generated attacks.

The confidence intervals were calculated by resampling images rather than annotators. Consequently, they do not capture how much the results might change with a different group of people.

Finally, two initially received labelling files were not generated through the study's labelling page. These were excluded before analysis, and the corresponding annotators subsequently completed the labelling through the same page as everyone else.

### 3.6 Defense

The defense experiments investigate whether an attacked image can be restored to its original classification by adding noise and running the reverse diffusion process again. This process is referred to as purification.

We evaluate three approaches:

1. Plain purification: Noise is added to the input image, followed by the reverse diffusion process to produce a new image.
2. Guided purification: The reverse process is additionally guided towards a predicted digit class.
3. Direct noisy classification: Instead of generating a new image, the predicted digit from a noisy-image classifier is used directly as the final answer.

For guided purification and direct noisy classification, the predicted digit comes from a classifier trained on noisy images. Its prediction is averaged across 8 differently noised copies of the input. Importantly, none of these defenses has access to the true digit label.

#### Setup

The defense settings were selected using the 200-image development batch and then kept unchanged for the 240-image holdout set. The chosen settings were a starting diffusion timestep of 30 and a guidance strength of w = 4.

The evaluation focuses on the guided diffusion attack, which uses a starting timestep of 15 and guidance strength w = 8. The optional FGSM defense experiment was not included.

Recovery is measured only on joint successes: images for which the victim predicts the target class while the SVM still recognises the original digit. There were 110 such images in the development set and 131 in the holdout set.

This distinction is important because failed attacks and images that have already changed their original digit should not be counted as successful recovery cases. Including them would mix genuine recovery with cases where the defense was never required to restore the original digit.

Clean accuracy is measured separately using unattacked images that the victim originally classified correctly. Without any defense, the clean accuracy is therefore 1.000.

#### Results

| Defense | Recovery on joint successes (Holdout [Dev]) | SVM preserves original digit (Holdout [Dev]) | Clean accuracy (Holdout [Dev]) |
|---|---|---|---|
| No defense | 0.000 (0.000) | 1.000 (1.000) | 1.000 (1.000) |
| Plain purification (t = 30) | 0.511 (0.409) | 0.656 (0.627) | 0.938 (0.915) |
| Guided purification (t = 30, w = 4) | 0.679 (0.700) | 0.748 (0.836) | 0.967 (0.985) |
| Direct noisy classification | 0.733 (0.800) | No image generated | 0.983 (1.000) |

When considering all 240 attacked holdout images, including failed attacks, the victim's accuracy increases from 0.196 without a defense to 0.542 with plain purification and 0.683 with guided purification. Direct noisy classification, which uses the noisy classifier's prediction instead of the victim, reaches 0.725.

#### What we found

**Guided purification performs better than plain purification.**

On the holdout set, guided purification recovers 67.9% of joint successes, compared with 51.1% for plain purification. It also preserves clean accuracy better, achieving 0.967 compared with 0.938.

This suggests that guiding the reverse diffusion process towards the predicted digit helps restore attacked images while reducing the damage caused to clean inputs.

**However, guided purification does not outperform the simpler classification approach.**

Direct noisy classification achieves a recovery rate of 0.733 on the holdout set and 0.800 on the development set. Both results are higher than guided purification, which achieves 0.679 and 0.700, respectively.

This is an important finding because guided purification uses the same noisy classifier to determine the direction of the reverse process. If the objective is only to recover the correct label, directly using the classifier's prediction is more effective in these experiments.

Running the reverse process also introduces the possibility of changing an image even when it was already correctly classified. This is reflected in the lower clean accuracy of plain purification (0.938).

**Purification is more useful when a reconstructed image is actually required.**

Direct noisy classification provides only a predicted label and does not generate a new image. In contrast, guided purification produces an image that can be passed on to other stages of a system.

On the holdout set, the SVM still recognises the original digit in 74.8% of joint successes after guided purification, compared with 65.6% after plain purification. This makes guided purification a more suitable option when the output needs to remain an image rather than just a classification result.

**The holdout results are reasonably close to the development results.**

Guided purification's recovery rate decreases from 0.700 on development to 0.679 on holdout, while direct noisy classification decreases from 0.800 to 0.733. In contrast, plain purification improves from 0.409 to 0.511.

The difference between guided purification and direct noisy classification also becomes smaller, decreasing from 10 percentage points on development to approximately 5 percentage points on holdout.

Since the defense settings were fixed before evaluating the holdout set, these results provide a useful indication of how the selected approach performs on previously unseen data.

#### Limitations

The attacks were generated without considering the defense mechanisms. An attacker who knows how the denoising process and noisy classifier work could potentially target the entire defense pipeline. Therefore, these results should not be interpreted as proof of robustness against an attacker who is aware of the defense.

We also do not report confidence intervals for these results. With only 131 joint successes in the holdout set, the relatively small difference between guided purification and direct noisy classification may simply be due to variation in the sample.

Finally, recovery is evaluated using the victim classifier for plain and guided purification and using the noisy classifier's own prediction for direct noisy classification, while preservation of the original digit is evaluated using the SVM. As discussed in Section 3.5, the SVM may be overly generous when deciding whether an image still represents its original digit. This should be kept in mind when interpreting the recovery rates.

### 3.7 MNIST Experiments

To investigate whether the observations from the original digit experiments also apply to a larger and more complex dataset, we extended the experiments to MNIST.

The MNIST setup uses 5 newly trained CNN victim models operating on 28 × 28 images. It also includes a denoiser based on the course U-Net architecture and newly trained sparse autoencoders (SAEs). The development experiments cover 500 images.

However, the final test was not conducted because one of the required quality checks was not satisfied. Specifically, FGSM fooled victim 1 on 48.0% of development images, falling below the required 50% threshold. Therefore, the MNIST findings discussed here are based entirely on development results.

Five predictions were fixed before any MNIST model was trained (`prereg_mnist.md`). A prediction holds if at least 4 of the 5 victims support it.

| Prediction | Victims supporting it | Mean over 5 victims (range) |
|---|---|---|
| M1: FGSM switches more features at equal pixel change (overall RMSE within 2%) | **0 of 5** (contradicted for 4) | −1.03 (−1.51 to −0.41) |
| M2: most of that is the size of the push | 0 of 5 (M1 fails, so there is no such effect to explain) | at equal hidden change −0.24 (−0.59 to +0.40) |
| M3: top 2 features beat 2 random active ones | **5 of 5** | FGSM +0.38 (0.33 to 0.46), diffusion +0.55 (0.48 to 0.60) |
| M4: the top 2 are no better or worse than equal progress straight back (within 0.10) | 1 of 5 | FGSM −0.09 (−0.12 to −0.06), diffusion −0.03 (−0.07 to 0.00) |
| M5: the other attack's top 2 work better than those of another image with the same target | **5 of 5** | FGSM +0.41 (0.38 to 0.44), diffusion +0.33 (0.27 to 0.40) |

#### What we found

**The feature-switching behaviour observed earlier does not carry over directly to MNIST.**

One of the original hypotheses (H1) was that FGSM would switch more features than the diffusion attack at the same pixel change. However, the MNIST results show the opposite behaviour for FGSM attacks.

FGSM switches approximately 1.03 fewer features, with a range of −1.51 to −0.41. This suggests that the relationship between feature switching and attack behaviour is not necessarily consistent across datasets.

Similarly, the M1 hypothesis was not supported: it held for 0 out of the 5 victim models.

**Resetting the most important features still has a noticeable effect.**

The results for H3 are more consistent with the original experiments. Resetting the top 2 features reverses approximately 57% of FGSM attacks and 61% of diffusion attacks.

In comparison, resetting 2 randomly selected active features reverses only 19% of FGSM attacks and 7% of diffusion attacks.

This pattern holds across all 5 victim models. It suggests that the most important features play a much larger role in the attack than randomly selected active features.

**Different attacks appear to rely on overlapping features.**

The two attack types share approximately 1.16 of their top 2 features. This indicates that they do not necessarily exploit completely separate parts of the network.

Additionally, using the top 2 features from another attack produces better results than using the top 2 features from a different image with the same target digit. This behaviour is consistent across all 5 victim models.

**Guidance strength explains part, but not all, of the change in H1.**

We also examined whether the difference in guidance strength could explain why the feature-switching behaviour changed between the original digit experiments and MNIST.

At the guidance setting used for the original digit experiments (w = 8), the MNIST difference is −0.05, with a 95% confidence interval of −0.58 to 0.41.

This suggests that guidance strength explains some of the observed change, but it does not fully account for the difference in behaviour.

#### Overall interpretation

The MNIST experiments show that not every observation from the original digit setup transfers directly to a more complex dataset. In particular, the feature-switching behaviour differs, and the M1 hypothesis does not hold across the tested models.

However, the results for H3 remain encouraging. Resetting the most important features reverses substantially more attacks than resetting random active features, and this behaviour is consistent across all 5 victim models.

Taken together, these findings suggest that the importance of individual features in explaining attack behaviour may generalise better than the exact number of features switched by an attack.

The results should nevertheless be interpreted cautiously because the final MNIST test was not conducted, and all findings are based on the development set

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
  in Superposition. arXiv:2510.11709. Published at ICML 2026 as "Adversarial Vulnerability from Interference Between Features in Superposition".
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

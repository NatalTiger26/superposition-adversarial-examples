# Rehearsal guide

> Written by Claude Code on 27 Dec 2026 (disclosed in `docs/AI_USE.md`). Use it next to the source files. The slide plan and
> 20 or so other questions are in `docs/PRESENTATION.md`; nothing is repeated here. Numbers are from the
> dev batch unless they say holdout.

## 1. What to read, in what order

`docs/AI_USE.md` has about 50 rows. You do not need equal depth on all of them. Fill in "Reviewed by" only for files you have
really read.

| Priority | Files | Who leads | Why |
|---|---|---|---|
| 1. Know every line | `src/attacks.py` (first 170 lines), notebook cells 13, 20, 32 | both | The notebook's own exercises. The most likely questions |
| 2. Know every line | `src/diffusion.py`: `forward_noise`, `ddim` | both | You cannot explain the guidance without it |
| 3. Explain each function | `src/sae.py`, `src/metrics.py` | Ajay | The core of the extension |
| 4. Explain each function | `experiments/hypotheses.py`, `src/prereg.py` | Ajay | How a result becomes "supported" |
| 5. Explain the idea | `experiments/attack_features.py`, `src/activations.py` | Ajay | The pipeline from image to numbers |
| 6. Explain the idea | `src/toy.py`, `experiments/human_study.py`, `experiments/cnn_attack_features.py` | Sarthak | Slide 4, the human study, the CNN check |
| 7. Explain the idea | `src/victims.py`, `experiments/h4_robustness.py`, `experiments/h5_fresh.py` | Ajay | H4 and H5 |
| 8. Know it exists | figures, status page, tests, study page, checks | either | Rarely asked |

## 2. Line-by-line notes

### `src/attacks.py`

**`log_prob_of(logits, labels)`**
1. `log_softmax(logits, dim=1)` turns 10 scores per image into log probabilities.
2. `labels[:, None]` has shape (B, 1), so `gather(1, ...)` picks one column per row: log p(label) for that image.
3. `.sum()` gives one number, which `autograd.grad` needs. Images do not affect each other, so each image still gets its own
   gradient.

**`targeted_fgsm(x, target, eta, victim)`**
1. `x.detach().clone().requires_grad_(True)`: a fresh copy, so the caller's tensor is not changed, with gradients on.
2. `autograd.grad(objective, x_in)`: the gradient for the image only. The network's weights are never updated.
3. `x_in + eta * gradient.sign()`: every pixel moves by exactly eta, up or down (or 0 where the gradient is 0). Plus means
   *towards* the target.
4. `.clamp(-1, 1)`: keep valid pixels. This is why the RMSE is 0.238 and not 0.28: many pixels are already at the edge.

**`targeted_pgd`**: the same step repeated with a small step size. After each step, `min` and `max` against `x ± eta` pull every
pixel back within eta of the original.

**`attack_predictor(target, w, victim, denoiser)`** returns a function, because `ddim` calls it once per step.
1. `w == 0`: no guidance, so return the plain denoiser.
2. `torch.enable_grad()`: `ddim` runs under `no_grad`, so gradients must be switched on here.
3. `ep = denoiser(xt, t)`: predicted noise. It is *not* detached, so the gradient flows through the denoiser.
4. `x0 = (xt - b_t * ep) / a_t`, clipped: the clean image the denoiser currently expects.
5. The gradient of log p(target | x0) is taken with respect to `xt`, because `xt` is what the sampler updates.
6. `ep - w * b_t * gradient`: the corrected noise. Less noise in the target's direction means the denoised image moves that way.

**`defense_predictor`**: the same idea with three differences. The label is the *guessed* one, the noisy classifier reads `xt`
directly (it was trained on noisy images), and so the denoiser can stay under `no_grad`.

### `src/diffusion.py`: `ddim`

1. `times`: `min(20, start)` steps from `start` to 0. From t = 15 that is 15 steps, one per time index.
2. Estimate `x0` from the predicted noise and clip it.
3. Recompute the noise so it agrees with the clipped `x0`.
4. `xt = a[s] * x0 + b[s] * ep`: re-noise to the next, smaller time. No random noise is added, so the same start gives the same
   result.

### `src/sae.py`

1. `pre_activation`: subtract the decoder bias (about the mean activation), multiply by the encoder, add the encoder bias.
2. `encode`: keep the k = 8 largest values per image, set the rest to 0, then ReLU. So *at most* 8 features are active.
3. `decode`: a weighted sum of decoder columns plus the bias. Each column has length 1, so `z` alone carries the size.
4. `train_sae`: mean squared error with Adam. After each step the columns are rescaled to length 1. Every 250 steps, features
   that never fired are pointed at badly reconstructed inputs (`resample_dead`). The last 30% of steps lower the learning rate
   to 0 with no resampling, so features can settle.
5. `variance_explained`: 1 minus (squared error / total variance). 1 is perfect, 0 is no better than the mean.
6. `spliced_accuracy`: replace h2 by its reconstruction and run the rest of the victim. A small drop means the SAE kept what the
   victim uses.

### `experiments/hypotheses.py`

1. `load_runs`: join the FGSM and diffusion tables on `image_index`, so each row is one image under both attacks.
2. `run`: count images hit by both. With at least 30 (dev: 140, holdout: 177), use paired differences; otherwise compare separate groups.
3. `compare`: FGSM minus diffusion per image, drop missing values, then a bootstrap interval for the mean.
4. `decide`: the whole interval on the predicted side means *supported*, on the other side *contradicted*, across 0
   *inconclusive*.
5. `h2_overall`: both parts must be supported. One contradicted part makes H2 contradicted.
6. H3 uses each attack's own hit images, because it asks whether *that* attack can be undone.

### `src/mnist.py` and `experiments/mnist_study.py`

1. `read_idx`: byte 3 of the file is the number of dimensions, then come the sizes as 4-byte big-endian integers, then the pixels.
2. `load_images`: `/ 127.5 - 1` maps 0..255 to -1..1, the range the noise schedule expects.
3. `make_mnist_cnn`: 28 → 14 → 7 through two poolings, so 32 × 7 × 7 = 1568 values enter the 128-unit layer we study.
4. `TinyUNet.forward`: halve the resolution, process, go back up, and join the early features (`torch.cat`) so detail is not lost. The time embedding tells it how noisy the image is.
5. `train_unet`: pick a random time, add that much noise, predict the noise, mean squared error. The returned weights are a running average.
6. `study_victim`, M2: `change * size_diffusion / size_fgsm` keeps FGSM's direction and gives it the diffusion attack's length.
7. `study_victim`, M4: "straight back" keeps only the part of the top-2 edit that points at the clean activation.
8. `predictions_table`: an interval fully above 0 means supported. M4 needs the whole interval inside ±0.10.
9. `final_test_problems`: refuses without a committed `prereg_mnist.md`, with changed code, with a failed gate, or after a first run.

## 3. Mock questions

### Ajay

1. **What does "inconclusive" mean for H2? Did you show there is no difference?** No. The interval contains 0 on dev and on the holdout, so we could not
   detect one. And H2 is fragile: on a Linux computer the same seed gives a slightly different SAE, and H2
   became partly supported or contradicted in 4 of 7 variants. So we claim nothing from it (`results/platform_check/`).
2. **Why does the SAE read h2 and not h1?** On attacked images the h1 SAE explains only 0.70 to 0.75 of the variance, below our
   0.85 bar. If the SAE cannot describe attacked activations, its features there mean little.
3. **You keep the SAE's error term in H3. Why?** So the only change is the features we reset. Without it, we would also remove
   everything the SAE failed to reconstruct, and could not tell which one undid the attack.
4. **Why is `random_active` a harder control than `random`?** Most of the 256 features are 0 in both images, so resetting random
   ones does nothing (1% to 2% recovery on dev). Active ones really change the activation (dev 19% and 32%, holdout 24% and 38%).
5. **On the holdout, resetting 2 features undoes 91% of diffusion attacks but 71% of FGSM. Is the diffusion attack simpler?** We cannot say. After
   subtracting the control we could not detect a difference: −0.06 [−0.15, 0.04].
6. **Why can the SAE seed matter?** The SAE starts from random directions, so its dictionary differs per seed. The H1 to H3
   decisions held for 3 seeds on the Mac (on Linux H1 and H3 held, H2 did not), but the size of H3 for FGSM ranged from
   0.39 to 0.59 over 20 seeds, with a mean of 0.49. Our main dev run (0.58) is near the top of that range; the holdout gave 0.47.
7. **Why resample dead features?** A feature that never wins the TopK gets no gradient and can never recover. Resampling points it
   at something the SAE reconstructs badly.
8. **How can a participation ratio near 5 come from 64 neurons?** The activations vary mostly along about 5 directions. With 10
   digit classes and an easy task, the layer does not need more.
9. **Your victims reach 100% training accuracy. Are they overfitted?** They fit the training set fully but still get 99% to 100% on
   dev images. Dev images were chosen as ones the notebook victim gets right, so that number is a little generous.
10. **Is a slope over 30 victims strong evidence?** No. There are only 6 victim types, and the 5 L1 victims weigh heavily. On the holdout
    our two measures even give opposite signs (−1.24 and +4.44). This is why H4 is exploratory.
11. **What stops you from running the holdout early?** `require_final_prereg()` stops the scripts while `prereg.md` says DRAFT, has
    uncommitted changes or disagrees with the config. It does not guard the notebook, which is how the accidental run happened.

### Sarthak

12. **Why 8 × 8 digits?** The assignment provides them with the pretrained models. They run on a laptop, but they are hard to read:
    people got only 83% of clean images right.
13. **What is Fleiss' kappa and why not plain agreement?** Agreement among several raters, corrected for the agreement expected by
    chance. 1 is perfect, 0 is chance. Ours is 0.66.
14. **Only three annotators?** Yes. The intervals resample images, not people, so they do not cover how other annotators might
    differ. We say this in the limits.
15. **Why did you only show attacks that fooled the SVM?** The question was whether the SVM is a fair judge of "still the same
    digit". So the rates describe those images, not all attacks.
16. **In the toy model, how can an attack change a feature it never touches?** Several features share the same 5 neurons. Changing
    one also moves the output of others whose directions overlap with it.
17. **Why does sparsity cause superposition?** If features are rarely active together, sharing neurons rarely causes a clash, so
    the model gains by packing in more of them.
18. **Why does the defense lose to simply classifying the noisy image?** The guided defense steers towards the noisy classifier's
    guess, so it is limited by that guess, and rebuilding the image adds errors. Recovery is 0.70 against 0.80.
19. **Do the CNN results prove this is general?** No. MNIST shows it: H3 and the sharing carry over, H1 does not. The 8×8 CNN is not enough either, and neither do the 10 extra MLP victims, which share the same digits. It is one more small network on the same digits, with one seed. H3 is also
    weaker there (+0.10 and +0.16), partly because it resets 2 of 2,048 values.
20. **What would you do next?** Use a superposition measure checked against known ground truth, run the final MNIST test with gates that suit it (fixed before new
    victims are trained), and try an attack that knows about the defense.

### Either (the 27 Dec afternoon code)

21. **Did the MNIST SAE see dev or test images?** No. It is trained on activations of the 50,000 training images.
22. **Why k = 16 and 256 features on MNIST?** With 512 features and k = 8 more than half were dead. We tried the allowed variants, looking only at quality, and one passed on all victims.
23. **Why extend the attack grid?** Its best point was the corner (start 40, w 16). We extended it once, looking only at attack success, and say so in `prereg_mnist.md`.
24. **Why does the interval for M1 not cover "no difference between victims"?** It resamples images for one victim. That is why we also ask for 4 of 5 victims.
25. **Is the U-Net your own?** No, it is the course's `TinyUNet`; we added the reshape for flat images and use our noise schedule.
26. **FGSM on MNIST looks noisy. Why?** Every pixel moves by the same amount. The black background can only get brighter, so it turns speckled.
27. **Why average the 3 SAE seeds in the H5 check?** The victims are the independent units. Counting every SAE would make the interval too narrow.
28. **Why does H1 reverse on MNIST?** Partly because the diffusion attack uses stronger guidance there. We varied only w: the H1 difference falls in both setups, but on the digits it stays positive
    (+0.90 at w = 64), and on MNIST it is about zero at w = 8. The rest comes from something else that differs, and we have not separated those.
29. **Would the final MNIST test have rescued H1?** Very unlikely: on dev it was contradicted for 4 of 5 victims.

## 4. Claims to avoid

- "FGSM is a broader kind of attack." At equal hidden change it switches about as many features.
- "FGSM changes more features" without "on the 8×8 digits". On MNIST dev it changes fewer.
- "We confirmed it on MNIST." Those are dev results, and the final test was not run.
- "The two features are what makes the attack work." They hold about half of the change; other edits of equal progress do as well.
- "H4 was supported." Only on one of two measures, and neither passed our toy-model check.
- "Diffusion attacks stay on the manifold." We measured *closer* to real digits (0.326 vs 0.350, clean 0.266), not on it.
- "Adversarial training reduces superposition." Our two measures disagree, and so do published papers.
- "The attacks preserve the digit." The SVM says so; people often did not.

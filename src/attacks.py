"""Attacks, the diffusion defense and their evaluation, from the assigned notebook.

The notebook's three implementation exercises are written here:
`targeted_fgsm` (Task 2), `attack_predictor` (Task 3) and `defense_predictor`
(Task 5), plus `targeted_pgd` (iterated FGSM, for the PGD variant of H5). Each
follows the notebook's equation line by line. The notebook cells 13, 20 and 32
hold the same code with the networks as notebook globals. Here the networks
(`victim`, `denoiser`, `noisy_classifier`) are function arguments instead, so the
same code can attack the retrained victims (H4, H5) and the CNN.

The other functions (`diffusion_attack`, `defense_init`, `purify`,
`evaluate_defense`, `attack_metrics`) are given code from the notebook, with
the networks passed in the same way.

`random_sign_perturbation` is NOT an attack. It is a placeholder that was used to
test the pipeline before the real attacks existed.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.diffusion import a, b, ddim, device, extract, forward_noise, gaussian_like  # noqa: F401
from src.models import accuracy


# ---------------------------------------------------------------------------
# The notebook's implementation exercises (Tasks 2, 3 and 5) and PGD.
# ---------------------------------------------------------------------------

def log_prob_of(logits, labels):
    """Sum over the batch of log p(label | image), one chosen label per image.

    Summing (not averaging) keeps each image's gradient at full size: the images are
    independent, so the gradient of the sum with respect to image i is just the
    gradient of its own log probability (notebook Task 2 hint).

    Args:
        logits: (B, 10). labels: long tensor (B,).

    Returns:
        scalar tensor.
    """
    log_probs = F.log_softmax(logits, dim=1)                # (B, 10)
    return log_probs.gather(1, labels[:, None]).sum()       # pick column labels[i] in row i, then sum


def targeted_fgsm(x, target, eta, victim):
    """Targeted FGSM (notebook Task 2): x_adv = clip(x + eta * sign(grad_x log p_V(target | x))).

    The plus sign moves the image UP the target's log probability, toward the wrong class.

    Args:
        x: clean images, shape (B, 64), pixels in [-1, 1].
        target: wrong target labels, long tensor (B,).
        eta: step size (float). eta = 0 returns x unchanged.
        victim: function images (B, 64) -> logits (B, 10). The notebook victim is
            `load_all().victim`.

    Returns:
        adversarial images, shape (B, 64), clipped to [-1, 1] and detached.
    """
    x_in = x.detach().clone().requires_grad_(True)
    objective = log_prob_of(victim(x_in), target)
    (gradient,) = torch.autograd.grad(objective, x_in)     # (B, 64); network weights are not updated
    return (x_in + eta * gradient.sign()).clamp(-1, 1).detach()


def targeted_pgd(x, target, eta, steps, step_size, victim):
    """Iterated targeted FGSM in an L-infinity ball of radius eta around x (for the PGD variant of H5).

    Each step is one targeted FGSM step of size `step_size`, then a projection back
    into the ball (every pixel within eta of the clean pixel) and into [-1, 1].

    Args:
        x: clean images (B, 64) in [-1, 1].
        target: wrong target labels, long tensor (B,).
        eta: radius of the L-infinity ball around x (float).
        steps: number of steps (int).
        step_size: size of each signed step (float).
        victim: function images (B, 64) -> logits (B, 10).

    Returns:
        adversarial images (B, 64), within eta of x, clipped to [-1, 1], detached.
    """
    x = x.detach()
    x_adv = x.clone()
    for _ in range(steps):
        x_adv = targeted_fgsm(x_adv, target, step_size, victim)
        x_adv = torch.min(torch.max(x_adv, x - eta), x + eta)  # back into the ball around x
        x_adv = x_adv.clamp(-1, 1)
    return x_adv


def attack_predictor(target, w, victim, denoiser):
    """Guided noise prediction for the diffusion attack (notebook Task 3).

    eps_attack = eps_theta(x_t, t) - w * b_t * grad_{x_t} log p_V(target | x0_hat), where
    x0_hat = clip((x_t - b_t * eps_theta(x_t, t)) / a_t) is the denoiser's clean-image estimate.
    The gradient goes through x0_hat AND the denoiser back to x_t (so the noise prediction is
    not detached before the gradient). The minus sign turns a score correction into a noise
    correction (score ~ -eps / b_t), so it still increases the target's probability.

    Args:
        target: wrong target labels, long tensor (B,).
        w: guidance weight (float).
        victim: function images (B, 64) -> logits (B, 10).
        denoiser: function (x_t (B, 64), t (B,)) -> predicted noise (B, 64).

    Returns:
        predict_eps: function (x_t (B, 64), t (B,) long) -> corrected noise (B, 64), detached.
        With w = 0 it is the plain denoiser.
    """
    def predict_eps(xt, t):
        """Noise prediction (B, 64) for x_t (B, 64) at times t (B,), corrected toward the target."""
        if w == 0:
            return denoiser(xt, t)
        with torch.enable_grad():  # ddim runs under no_grad, so turn gradients back on here
            xt = xt.detach().requires_grad_(True)
            ep = denoiser(xt, t)
            x0 = ((xt - extract(b, t) * ep) / extract(a, t)).clamp(-1, 1)
            objective = log_prob_of(victim(x0), target)
            (gradient,) = torch.autograd.grad(objective, xt)   # with respect to x_t, not x0
            return (ep - w * extract(b, t) * gradient).detach()
    return predict_eps


def defense_predictor(guessed_label, w, denoiser, noisy_classifier):
    """Classifier-guided noise prediction for the defense (notebook Task 5).

    eps_defense = eps_theta(x_t, t) - w * b_t * grad_{x_t} log p_C(guessed | x_t, t).
    The noisy classifier C takes the noisy image directly, so no clean-image estimate is
    needed and the denoiser needs no gradient. It steers toward the class GUESSED by C,
    never toward the true label.

    Args:
        guessed_label: long tensor (B,), from `defense_init`.
        w: defense guidance weight (float).
        denoiser: function (x_t (B, 64), t (B,)) -> predicted noise (B, 64).
        noisy_classifier: function (x_t (B, 64), t (B,)) -> logits (B, 10).

    Returns:
        predict_eps: function (x_t (B, 64), t (B,) long) -> corrected noise (B, 64), detached.
        With w = 0 it is the plain denoiser.
    """
    def predict_eps(xt, t):
        """Noise prediction (B, 64) for x_t (B, 64) at times t (B,), corrected toward the guessed label."""
        if w == 0:
            return denoiser(xt, t)
        with torch.enable_grad():
            xt = xt.detach().requires_grad_(True)
            with torch.no_grad():
                ep = denoiser(xt, t)
            objective = log_prob_of(noisy_classifier(xt, t), guessed_label)
            (gradient,) = torch.autograd.grad(objective, xt)
            return (ep - w * extract(b, t) * gradient).detach()
    return predict_eps


# ---------------------------------------------------------------------------
# Given code from the notebook (cells 17, 22 and 34), networks passed in.
# ---------------------------------------------------------------------------

def diffusion_attack(x, target, start, w, victim, denoiser, seed=100):
    """Noise the images to `start`, then denoise with the guided predictor (notebook cell 22).

    Args:
        x: clean images (B, 64). target: wrong targets (B,).
        start: starting time index (int). w: guidance weight (float).
        victim, denoiser: the networks, as for `attack_predictor`.
        seed: seed of the starting Gaussian noise. The same seed gives the same noise,
            so different settings are compared on the same draw.

    Returns:
        edited images (B, 64).
    """
    initial = forward_noise(x, start, gaussian_like(x, np.random.default_rng(seed)))
    return ddim(attack_predictor(target, w, victim, denoiser), initial, start)


@torch.no_grad()
def defense_init(received, start, noisy_classifier, seed=199):
    """Guess the class and make the starting noisy image for purification (notebook cell 34).

    The guess averages the noisy classifier's softmax over 8 noisy copies at t = 20.
    The true label is never used.

    Args:
        received: images to defend (B, 64).
        start: noise level for purification (int).
        noisy_classifier: function (x_t (B, 64), t (B,)) -> logits (B, 10).
        seed: seed for the noise draws.

    Returns:
        ini: noisy images at time `start`, (B, 64).
        guessed: guessed labels, long tensor (B,).
    """
    rng = np.random.default_rng(seed)
    t = torch.full((len(received),), 20, dtype=torch.long, device=device)
    probs = []
    for _ in range(8):
        noisy = forward_noise(received, 20, gaussian_like(received, rng))
        probs.append(noisy_classifier(noisy, t).softmax(dim=1))
    guessed = torch.stack(probs).mean(0).argmax(1)
    ini = forward_noise(received, start, gaussian_like(received, rng))
    return ini, guessed


def purify(received, start, w, denoiser, noisy_classifier):
    """Plain (w = 0) or guided purification (notebook cell 34).

    Args:
        received: images (B, 64). start: noise level (int). w: guidance weight (float).
        denoiser, noisy_classifier: the networks.

    Returns:
        purified images (B, 64) and the guessed labels (B,).
    """
    ini, guess = defense_init(received, start, noisy_classifier)
    return ddim(defense_predictor(guess, w, denoiser, noisy_classifier), ini, start), guess


def evaluate_defense(adv, clean, y, target, start, w, m):
    """The notebook's defense table (cell 34).

    Args:
        adv: attacked images (B, 64). clean: the same images unattacked (B, 64).
        y: true labels (B,), used only for scoring. target: attack targets (B,).
        start, w: defense noise level and guidance weight.
        m: NotebookSetup from `src.models.load_all()` (victim, judge, denoiser, noisy classifier).

    Returns:
        (table as a pandas DataFrame, plain-purified images (B, 64),
         guided-purified images (B, 64), joint-success mask (B,) bool).
    """
    valid = (m.predict_v(adv) == target) & (m.predict_ref(adv) == y)

    # A low-success attack may leave an empty subset. Its recovery fraction is undefined.
    def subset_accuracy(pred):
        """Accuracy (float) of predictions pred (B,) on the joint successes only."""
        return accuracy(pred[valid], y[valid]) if valid.any().item() else np.nan

    plain, guess = purify(adv, start, 0, m.denoiser, m.noisy_classifier)
    guide, _ = purify(adv, start, w, m.denoiser, m.noisy_classifier)
    cplain, cguess = purify(clean, start, 0, m.denoiser, m.noisy_classifier)
    cguide, _ = purify(clean, start, w, m.denoiser, m.noisy_classifier)
    records = []
    for name, img, cimg in [('No defense', adv, clean), ('Plain purification', plain, cplain),
                            ('Guided purification', guide, cguide)]:
        pred = m.predict_v(img)
        records.append({'defense': name, 'all attacked accuracy': accuracy(pred, y),
                        'recovery on joint successes': subset_accuracy(pred),
                        'reference preservation on joint successes': subset_accuracy(m.predict_ref(img)),
                        'clean accuracy': accuracy(m.predict_v(cimg), y)})
    records.append({'defense': 'Direct noisy classification', 'all attacked accuracy': accuracy(guess, y),
                    'recovery on joint successes': subset_accuracy(guess),
                    'reference preservation on joint successes': np.nan,  # no output image
                    'clean accuracy': accuracy(cguess, y)})
    return pd.DataFrame(records), plain, guide, valid


@torch.no_grad()
def predict_v(victim, x):
    """Predicted digit (B,) of any victim (function (B, 64) -> logits (B, 10)) on images x (B, 64)."""
    return victim(x).argmax(1)


def predict_ref(ref, x):
    """Predicted digit (B,) of the SVM judge `ref` on images x (B, 64)."""
    return torch.tensor(ref.predict(x.detach().cpu().numpy()), device=device)


def attack_metrics(edited, original, y, target, victim, ref):
    """Targeted success, label preservation, joint success and RMSE (notebook cell 17).

    Args:
        edited: attacked images (B, 64). original: clean images (B, 64).
        y: true labels (B,). target: wrong targets (B,).
        victim: function (B, 64) -> logits (B, 10). ref: the SVM judge.

    Returns:
        dict with 'targeted success', 'label preservation', 'joint success'
        (fractions in [0, 1]) and 'RMSE' (root mean squared pixel change over all
        images and pixels).
    """
    v, r = predict_v(victim, edited), predict_ref(ref, edited)
    hit = v == target
    preserved = r == y
    return {'targeted success': hit.float().mean().item(),
            'label preservation': preserved.float().mean().item(),
            'joint success': (hit & preserved).float().mean().item(),
            'RMSE': (edited - original).square().mean().sqrt().item()}


# ---------------------------------------------------------------------------
# Placeholder for testing the pipeline. NOT an attack.
# ---------------------------------------------------------------------------

def random_sign_perturbation(x, eta, seed):
    """PIPELINE-TESTING PLACEHOLDER, NOT AN ATTACK.

    Adds eta times a random +1/-1 to every pixel and clips to [-1, 1]. It uses no
    gradient and no model, so any "effect" it has on the victim is noise. It
    exists only so that the feature-analysis pipeline can run end to end before
    the real attacks exist. Results computed with it are not findings.

    Args:
        x: images (B, 64) in [-1, 1].
        eta: size of the change per pixel (float).
        seed: seed for the random signs (int).

    Returns:
        perturbed images (B, 64) in [-1, 1].
    """
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=tuple(x.shape)).astype(np.float32)
    return (x + eta * torch.from_numpy(signs)).clamp(-1, 1)

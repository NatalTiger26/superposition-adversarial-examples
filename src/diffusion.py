"""Noise schedule, time features and the DDIM sampler from the assigned notebook.

Everything above `ddim_differentiable` is copied from the notebook's given cells
(cells 2, 4 and 10) without changes, so results match the notebook exactly.
The guidance itself (the attack and the defense) is graded code. It lives in
`src/attacks.py`. The samplers here only accept a `predict_eps` callable.
"""

import numpy as np
import torch

# The notebook runs everything on the CPU.
device = torch.device("cpu")

# ---- Noise schedule (notebook cell 4, unchanged) ----
# Cosine schedule with T = 100 steps. a[t] = sqrt(abar_t) scales the image and
# b[t] = sqrt(1 - abar_t) scales the noise, so x_t = a[t] * x_0 + b[t] * eps.
T = 100
u = np.linspace(0, 1, T + 1)
abar_curve = np.cos((u + .008) / (1 + .008) * np.pi / 2) ** 2
abar_curve /= abar_curve[0]
beta = np.r_[0, np.clip(1 - abar_curve[1:] / abar_curve[:-1], 1e-8, .2)].astype(np.float32)
abar = np.cumprod(1 - beta)
a = torch.tensor(abar ** .5, device=device)  # shape (T+1,)
b = torch.tensor((1 - abar) ** .5, device=device)  # shape (T+1,)


def gaussian_like(x, rng):
    """One independent standard normal value per entry of `x` (notebook cell 2).

    Args:
        x: tensor of any shape, usually (B, 64). Only its shape and device are used.
        rng: a `np.random.Generator`. A fixed seed gives the same noise every time,
            so two methods can be compared on the same starting noise.

    Returns:
        float32 tensor with the same shape as `x`.
    """
    return torch.tensor(rng.standard_normal(tuple(x.shape), dtype=np.float32), device=x.device)


def time_features(t):
    """The 11 time features the denoiser and noisy classifier receive (notebook cell 4).

    Args:
        t: long tensor of time indices, shape (B,).

    Returns:
        float32 tensor (B, 11): t/T, then five sines and five cosines of t/T at
        frequencies 2*pi*1, 2*pi*2, ..., 2*pi*16.
    """
    u = (t.float() / T).reshape(-1, 1)
    z = 2 * np.pi * u * 2. ** torch.arange(5, device=device)
    return torch.cat([u, z.sin(), z.cos()], dim=1)


def time_input(x, t):
    """Concatenate pixels and time features (notebook cell 4).

    Args:
        x: images, shape (B, 64).
        t: time indices, shape (B,).

    Returns:
        tensor (B, 75), the input format of the denoiser and the noisy classifier.
    """
    return torch.cat([x, time_features(t)], dim=1)


def forward_noise(x, t, eps):
    """Noise a clean batch to time t: x_t = a_t x + b_t eps (notebook cell 4).

    Args:
        x: clean images, shape (B, 64).
        t: a single Python int. The same t is used for every image in the batch.
        eps: Gaussian noise, shape (B, 64).

    Returns:
        noisy images, shape (B, 64).
    """
    return a[t] * x + b[t] * eps


def extract(values, t):
    """Pick one schedule coefficient per image (notebook cell 4).

    Args:
        values: a schedule tensor such as `a` or `b`, shape (T+1,).
        t: long tensor of time indices, shape (B,).

    Returns:
        tensor (B, 1), which broadcasts over the 64 pixels of each image.
    """
    return values[t].reshape(-1, 1)


@torch.no_grad()
def ddim(predict_eps, initial, start, nsteps=20):
    """Deterministic DDIM reverse process from time `start` down to 0 (notebook cell 10).

    At each step: estimate the clean image from the predicted noise, clip it to
    [-1, 1], recompute the noise that is consistent with the clipped image, and
    move to the next smaller time. No fresh noise is added.

    Args:
        predict_eps: function (x_t (B, 64), t (B,) long) -> predicted noise (B, 64).
            The plain denoiser gives ordinary reconstruction. The attack and the
            defense pass a guided version.
        initial: noisy images at time `start`, shape (B, 64).
        start: int, the starting time index.
        nsteps: int, the maximum number of reverse steps.

    Returns:
        images at time 0, shape (B, 64).
    """
    xt = initial.clone()
    # Take distinct, descending time steps (e.g. 20,19,...,0).
    times = np.rint(np.linspace(start, 0, min(nsteps, start) + 1)).astype(int)
    for t, s in zip(times[:-1], times[1:]):
        tb = torch.full((len(xt),), int(t), dtype=torch.long, device=device)
        ep = predict_eps(xt, tb)
        x0 = ((xt - b[t] * ep) / a[t]).clamp(-1, 1)
        ep = (xt - a[t] * x0) / b[t]  # noise consistent with the clipped x0
        xt = a[s] * x0 + b[s] * ep
    return xt


def ddim_differentiable(predict_eps, initial, start, nsteps=20):
    """Exactly `ddim`, but without `@torch.no_grad()`.

    Gradients can flow from the output back to `initial` (and to anything
    `predict_eps` depends on). This is for later adaptive or gradient-based
    experiments. With the same inputs it returns the same values as `ddim`.

    Args and returns: as for `ddim`.
    """
    xt = initial.clone()
    times = np.rint(np.linspace(start, 0, min(nsteps, start) + 1)).astype(int)
    for t, s in zip(times[:-1], times[1:]):
        tb = torch.full((len(xt),), int(t), dtype=torch.long, device=device)
        ep = predict_eps(xt, tb)
        x0 = ((xt - b[t] * ep) / a[t]).clamp(-1, 1)
        ep = (xt - a[t] * x0) / b[t]
        xt = a[s] * x0 + b[s] * ep
    return xt

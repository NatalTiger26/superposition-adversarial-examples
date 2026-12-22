"""`src/diffusion.py` must match the notebook's schedule and DDIM sampler."""

import numpy as np
import torch

from src import diffusion


def test_schedule_identical(notebook_ns):
    assert diffusion.T == notebook_ns["T"]
    assert torch.equal(diffusion.a, notebook_ns["a"])
    assert torch.equal(diffusion.b, notebook_ns["b"])
    # Values quoted in the project guide: at t = 20, a is about 0.95 and b about 0.32.
    assert abs(diffusion.a[20].item() - 0.95) < 0.01
    assert abs(diffusion.b[20].item() - 0.32) < 0.01


def test_time_features_identical(notebook_ns):
    t = torch.tensor([0, 10, 20, 55, 100])
    ours = diffusion.time_features(t)
    assert ours.shape == (5, 11)
    assert torch.equal(ours, notebook_ns["time_features"](t))


def test_forward_noise_and_extract(notebook_ns):
    x = torch.rand(4, 64) * 2 - 1
    eps = diffusion.gaussian_like(x, np.random.default_rng(0))
    assert torch.equal(diffusion.forward_noise(x, 20, eps), notebook_ns["forward_noise"](x, 20, eps))
    t = torch.tensor([10, 30, 30, 90])
    assert diffusion.extract(diffusion.b, t).shape == (4, 1)
    assert torch.equal(diffusion.extract(diffusion.b, t), notebook_ns["extract"](notebook_ns["b"], t))


def test_gaussian_like_reproducible():
    x = torch.zeros(3, 64)
    first = diffusion.gaussian_like(x, np.random.default_rng(100))
    second = diffusion.gaussian_like(x, np.random.default_rng(100))
    assert first.dtype == torch.float32 and first.shape == (3, 64)
    assert torch.equal(first, second)


def test_ddim_matches_notebook(notebook_ns, models):
    # Same inputs as notebook cell 10: dev batch, start 20, noise from seed 100.
    x, _, _ = models.get_batch(models.dev_idx)
    eps = diffusion.gaussian_like(x, np.random.default_rng(100))
    initial = diffusion.forward_noise(x, 20, eps)
    ours = diffusion.ddim(models.denoiser, initial, 20)
    torch.testing.assert_close(ours, notebook_ns["reconstructed"])
    # Also identical to running the notebook's ddim function on our inputs.
    theirs = notebook_ns["ddim"](notebook_ns["denoiser"], initial, 20)
    torch.testing.assert_close(ours, theirs)


def test_ddim_differentiable_identical(models):
    x, _, _ = models.get_batch(models.dev_idx)
    initial = diffusion.forward_noise(x, 20, diffusion.gaussian_like(x, np.random.default_rng(100)))
    plain = diffusion.ddim(models.denoiser, initial, 20)
    differentiable = diffusion.ddim_differentiable(models.denoiser, initial, 20)
    assert torch.equal(plain, differentiable)


def test_ddim_differentiable_passes_gradients(models):
    x, _, _ = models.get_batch(models.dev_idx[:4])
    initial = diffusion.forward_noise(x, 20, diffusion.gaussian_like(x, np.random.default_rng(100)))
    initial = initial.clone().requires_grad_(True)
    out = diffusion.ddim_differentiable(models.denoiser, initial, 20)
    out.sum().backward()
    assert initial.grad is not None and torch.isfinite(initial.grad).all()
    # The no-grad version gives an output with no graph attached.
    assert not diffusion.ddim(models.denoiser, initial, 20).requires_grad

"""Tests for experiments/manifold_check.py."""

import torch

from experiments import manifold_check
from src.models import load_all


def test_training_image_is_its_own_nearest_neighbour():
    train = torch.tensor([[0.0] * 64, [1.0] * 64])
    images = torch.tensor([[1.0] * 64, [0.5] * 64])
    distances = manifold_check.nearest_train_rmse(images, train)
    assert distances[0] == 0 and abs(distances[1] - 0.5) < 1e-6


def test_denoising_error_is_lower_for_digits_than_for_noise():
    m = load_all()
    digits = m.X[m.train][:50]
    noise = torch.rand(50, 64) * 2 - 1
    assert manifold_check.denoising_error(digits, m.denoiser).mean() < manifold_check.denoising_error(noise, m.denoiser).mean()

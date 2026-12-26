"""Tests for experiments/toy_measure_check.py."""

import torch

from experiments import toy_measure_check
from src import toy


def test_pr_per_width_is_between_one_over_width_and_one():
    model = toy.ToyModel()
    value = toy_measure_check.pr_per_width(model, sparsity=0.9, seed=0)
    assert 1 / model.W.shape[0] - 1e-9 <= value <= 1 + 1e-9


def test_one_used_direction_gives_one_over_width():
    model = toy.ToyModel()
    with torch.no_grad():
        model.W.zero_()
        model.W[0, :] = 1.0  # every input lands on hidden unit 0 only
    assert abs(toy_measure_check.pr_per_width(model, sparsity=0.5, seed=0) - 1 / model.W.shape[0]) < 1e-6


def test_true_score_is_zero_for_orthogonal_features_and_ignores_unrepresented_ones():
    W = torch.zeros(5, 20)
    for i in range(5):
        W[i, i] = 1.0  # five represented features on orthogonal axes
    W[:, 10] = 0.1  # a tiny, unrepresented feature pointing everywhere
    assert toy_measure_check.true_score(W) == 0.0

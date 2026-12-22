"""`src/models.py` must reproduce the notebook's given cells exactly."""

import numpy as np
import torch

from src.models import accuracy


def test_data_and_split_identical(notebook_ns, models):
    assert torch.equal(models.X, notebook_ns["X"])
    assert torch.equal(models.Y, notebook_ns["Y"])
    assert np.array_equal(models.train, notebook_ns["train"])
    assert np.array_equal(models.test, notebook_ns["test"])


def test_weights_identical(notebook_ns, models):
    for ours, theirs in [(models.V, notebook_ns["V"]), (models.D, notebook_ns["D"]), (models.C, notebook_ns["C"])]:
        for (name, p), (_, q) in zip(ours.state_dict().items(), theirs.state_dict().items()):
            assert torch.equal(p, q), name
        # Frozen, as in the notebook: gradients are only ever taken w.r.t. images.
        assert not any(p.requires_grad for p in ours.parameters())


def test_clean_accuracies_identical(notebook_ns, models):
    X, Y, test = models.X, models.Y, models.test
    ns = notebook_ns
    t0 = torch.zeros(len(test), dtype=torch.long)

    victim_ours = accuracy(models.predict_v(X[test]), Y[test])
    victim_nb = ns["accuracy"](ns["predict_v"](ns["X"][test]), ns["Y"][test])
    assert victim_ours == victim_nb

    noisy_ours = accuracy(models.noisy_classifier(X[test], t0).argmax(1), Y[test])
    noisy_nb = ns["accuracy"](ns["noisy_classifier"](ns["X"][test], t0).argmax(1), ns["Y"][test])
    assert noisy_ours == noisy_nb

    judge_ours = accuracy(models.predict_ref(X[test]), Y[test])
    judge_nb = ns["accuracy"](ns["predict_ref"](ns["X"][test]), ns["Y"][test])
    assert judge_ours == judge_nb


def test_eligible_dev_holdout_identical(notebook_ns, models):
    assert np.array_equal(models.eligible, notebook_ns["eligible"])
    assert np.array_equal(models.dev_idx, notebook_ns["dev_idx"])
    assert np.array_equal(models.holdout_idx, notebook_ns["holdout_idx"])
    assert len(models.dev_idx) == 200
    # Dev and holdout are disjoint and together make up all eligible images.
    assert len(np.intersect1d(models.dev_idx, models.holdout_idx)) == 0
    assert len(models.dev_idx) + len(models.holdout_idx) == len(models.eligible)


def test_targets_identical(notebook_ns, models):
    for indices in [models.dev_idx, models.holdout_idx]:
        x, y, target = models.get_batch(indices)
        x_nb, y_nb, target_nb = notebook_ns["get_batch"](indices)
        assert torch.equal(x, x_nb)
        assert torch.equal(y, y_nb)
        assert torch.equal(target, target_nb)
        assert (target != y).all()
    # The notebook's own dev batch variables (cell 8).
    x, y, target = models.get_batch(models.dev_idx)
    assert torch.equal(target, notebook_ns["target"])


def test_network_shapes(models):
    x = models.X[:5]
    t = torch.full((5,), 20, dtype=torch.long)
    assert models.victim(x).shape == (5, 10)
    assert models.denoiser(x, t).shape == (5, 64)
    assert models.noisy_classifier(x, t).shape == (5, 10)

"""Stubs must raise, the placeholder must behave, and the given wrappers must match the notebook."""

import pytest
import torch

from src import attacks
from src.models import find_code_cell
from tests.conftest import reference_notebook_path


def test_graded_stubs_raise(models):
    x, y, target = models.get_batch(models.dev_idx[:4])
    t = torch.full((4,), 20, dtype=torch.long)
    with pytest.raises(NotImplementedError, match="Ajay implements this from the notebook"):
        attacks.targeted_fgsm(x, target, 0.3, models.victim)
    with pytest.raises(NotImplementedError, match="Ajay implements this from the notebook"):
        attacks.targeted_pgd(x, target, 0.3, 10, 0.05, models.victim)
    with pytest.raises(NotImplementedError, match="Ajay implements this from the notebook"):
        attacks.attack_predictor(target, 4, models.victim, models.denoiser)(x, t)
    with pytest.raises(NotImplementedError, match="Ajay implements this from the notebook"):
        attacks.defense_predictor(y, 4, models.denoiser, models.noisy_classifier)(x, t)
    # The given wrappers call the stubs, so they raise too.
    with pytest.raises(NotImplementedError):
        attacks.diffusion_attack(x, target, 20, 4, models.victim, models.denoiser)
    with pytest.raises(NotImplementedError):
        attacks.purify(x, 30, 4, models.denoiser, models.noisy_classifier)


def test_placeholder_shape_and_range(models):
    x, _, _ = models.get_batch(models.dev_idx)
    out = attacks.random_sign_perturbation(x, 0.3, seed=0)
    assert out.shape == x.shape and out.dtype == torch.float32
    assert out.min() >= -1 and out.max() <= 1
    # Each pixel moves by at most eta (clipping can only shrink the change).
    assert (out - x).abs().max() <= 0.3 + 1e-6
    # eta = 0 changes nothing; the same seed repeats, a new seed differs.
    assert torch.equal(attacks.random_sign_perturbation(x, 0.0, seed=0), x)
    assert torch.equal(out, attacks.random_sign_perturbation(x, 0.3, seed=0))
    assert not torch.equal(out, attacks.random_sign_perturbation(x, 0.3, seed=1))


def given_function(marker, stop):
    """Source of a function defined in a notebook cell, cut before the cell's experiment code."""
    source = find_code_cell(reference_notebook_path(), marker)
    return source.split(stop)[0]


def test_attack_metrics_matches_notebook(notebook_ns, models):
    namespace = dict(notebook_ns)
    exec(given_function("def attack_metrics(", "fgsm_rows=[]"), namespace)
    x, y, target = models.get_batch(models.dev_idx)
    edited = attacks.random_sign_perturbation(x, 0.4, seed=3)
    ours = attacks.attack_metrics(edited, x, y, target, models.victim, models.ref)
    theirs = namespace["attack_metrics"](edited, x, y, target)
    assert ours == theirs
    # On unedited images: no target hits, every label preserved, zero RMSE.
    clean = attacks.attack_metrics(x, x, y, target, models.victim, models.ref)
    assert clean == {'targeted success': 0.0, 'label preservation': 1.0, 'joint success': 0.0, 'RMSE': 0.0}


def test_defense_init_matches_notebook(notebook_ns, models):
    namespace = dict(notebook_ns)
    exec(given_function("def defense_init(", "def purify("), namespace)
    x, _, _ = models.get_batch(models.dev_idx)
    ini, guess = attacks.defense_init(x, 30, models.noisy_classifier)
    ini_nb, guess_nb = namespace["defense_init"](x, 30)
    assert torch.equal(ini, ini_nb)
    assert torch.equal(guess, guess_nb)
    assert ini.shape == (200, 64) and guess.shape == (200,)


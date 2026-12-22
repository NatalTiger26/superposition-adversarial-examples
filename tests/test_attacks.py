"""Graded stubs (or, once filled in, the notebook's sanity checks), the placeholder, and the given wrappers."""

import numpy as np
import torch

from src import attacks
from src.diffusion import ddim, forward_noise, gaussian_like
from src.models import find_code_cell
from tests.conftest import reference_notebook_path


def is_stub(call):
    """Run `call()`. True if it raised the graded-stub NotImplementedError, False if it returned normally."""
    try:
        call()
    except NotImplementedError as error:
        assert "Ajay implements this from the notebook" in str(error)
        return True
    return False


# Each test below passes in two states. While a graded function is still a stub, it checks that the stub
# raises the right error. Once Ajay pastes in his own version, it runs the notebook's own sanity checks
# (cells 15 and 22) on it, plus range checks that follow from the notebook's formula (clip to [-1, 1],
# change at most eta). These checks only call the function; they do not implement anything.

def test_targeted_fgsm_stub_or_notebook_checks(models):
    x, _, target = models.get_batch(models.dev_idx)
    if is_stub(lambda: attacks.targeted_fgsm(x[:8], target[:8], 0, models.victim)):
        return
    assert torch.allclose(attacks.targeted_fgsm(x[:8], target[:8], 0, models.victim), x[:8])  # eta = 0
    adv = attacks.targeted_fgsm(x, target, .3, models.victim)
    assert adv.shape == x.shape and torch.isfinite(adv).all()
    assert adv.min() >= -1 and adv.max() <= 1 and (adv - x).abs().max() <= .3 + 1e-6


def test_targeted_pgd_stub_or_basic_checks(models):
    x, _, target = models.get_batch(models.dev_idx[:16])
    if is_stub(lambda: attacks.targeted_pgd(x, target, .3, 10, .05, models.victim)):
        return
    adv = attacks.targeted_pgd(x, target, .3, 10, .05, models.victim)
    assert adv.shape == x.shape and torch.isfinite(adv).all()
    assert adv.min() >= -1 and adv.max() <= 1 and (adv - x).abs().max() <= .3 + 1e-6


def test_attack_predictor_stub_or_notebook_checks(models):
    x, _, target = models.get_batch(models.dev_idx)
    t = torch.full((len(x),), 20, dtype=torch.long)
    if is_stub(lambda: attacks.attack_predictor(target, 4, models.victim, models.denoiser)(x, t)):
        return
    # Notebook cell 22: with w = 0 the attack is the ordinary reconstruction of Task 1.
    initial = forward_noise(x, 20, gaussian_like(x, np.random.default_rng(100)))
    reconstructed = ddim(models.denoiser, initial, 20)
    torch.testing.assert_close(attacks.diffusion_attack(x, target, 20, 0, models.victim, models.denoiser),
                               reconstructed)
    steered = attacks.diffusion_attack(x, target, 20, 4, models.victim, models.denoiser)
    assert steered.shape == x.shape and torch.isfinite(steered).all()


def test_defense_predictor_stub_or_basic_checks(models):
    x, y, _ = models.get_batch(models.dev_idx[:32])
    t = torch.full((len(x),), 20, dtype=torch.long)
    if is_stub(lambda: attacks.defense_predictor(y, 4, models.denoiser, models.noisy_classifier)(x, t)):
        return
    # With w = 0 the guided predictor is the plain denoiser, so guided purification equals plain DDIM.
    ini, _ = attacks.defense_init(x, 30, models.noisy_classifier)
    purified, _ = attacks.purify(x, 30, 0, models.denoiser, models.noisy_classifier)
    torch.testing.assert_close(purified, ddim(models.denoiser, ini, 30))
    guided, _ = attacks.purify(x, 30, 4, models.denoiser, models.noisy_classifier)
    assert guided.shape == x.shape and torch.isfinite(guided).all()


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


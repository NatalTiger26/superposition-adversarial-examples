"""Retrained victims: architecture, training, saving, and the adversarial-training hook."""

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src import victims
from src.activations import get_activations, layer_width
from src.attacks import random_sign_perturbation

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("width", [32, 512])
def test_architecture_matches_notebook_layout(width):
    model = victims.make_victim(width)
    assert len(model) == 5  # Linear, ReLU, Linear, ReLU, Linear
    assert layer_width(model, "h1") == 96 and layer_width(model, "h2") == width
    assert get_activations(model, torch.zeros(3, 64), "h2").shape == (3, width)


def test_training_learns_and_l1_sparsifies(models):
    x, y = models.X[models.train], models.Y[models.train]
    plain, history = victims.train_victim(x, y, 64, seed=0, epochs=20)
    sparse, _ = victims.train_victim(x, y, 64, seed=0, epochs=20, l1=0.1)
    assert history[-1] < history[0]
    assert victims.accuracy(plain, x, y) > 0.95
    with torch.no_grad():
        zeros_plain = (plain[:4](x) == 0).float().mean()
        zeros_sparse = (sparse[:4](x) == 0).float().mean()
    assert zeros_sparse > zeros_plain  # the L1 penalty makes h2 sparser


def test_training_is_seeded(models):
    x, y = models.X[models.train][:200], models.Y[models.train][:200]
    first, _ = victims.train_victim(x, y, 32, seed=3, epochs=2)
    second, _ = victims.train_victim(x, y, 32, seed=3, epochs=2)
    for p, q in zip(first.parameters(), second.parameters()):
        assert torch.equal(p, q)


def test_adversarial_hook_runs(models):
    # The hook is tested with the placeholder perturbation (not an attack), so no real attack is needed.
    x, y = models.X[models.train][:256], models.Y[models.train][:256]
    calls = []

    def fake_adversarial(images, target, model):
        calls.append((images.shape, target.shape))
        return random_sign_perturbation(images, 0.1, seed=0)

    model, _ = victims.train_victim(x, y, 64, seed=0, epochs=1, make_adversarial=fake_adversarial)
    assert len(calls) == 4  # 256 images / batch 64
    assert calls[0] == ((64, 64), (64,))


def test_save_and_load(tmp_path):
    model = victims.make_victim(128)
    path = tmp_path / "v.pt"
    victims.save_victim(model, 128, 0.03, path)
    loaded, width, l1 = victims.load_victim(path)
    assert (width, l1) == (128, 0.03)
    x = torch.randn(4, 64)
    assert torch.equal(model(x), loaded(x))
    assert victims.victim_name(64, 2, 0.03) == "victim_l1_w64_seed2"
    assert victims.victim_name(64, 2) == "victim_w64_seed2"


def test_adv_train_fails_cleanly_without_graded_fgsm():
    from tests.test_experiments import graded_function_is_stub
    if not graded_function_is_stub("targeted_fgsm"):
        pytest.skip("targeted_fgsm is implemented; run experiments/adv_train.py itself instead")
    result = subprocess.run([sys.executable, str(REPO_ROOT / "experiments" / "adv_train.py"), "--method", "fgsm"],
                            cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 1
    assert "targeted_fgsm" in result.stderr and "src/attacks.py" in result.stderr
    assert "Traceback" not in result.stderr


def test_cnn_shapes_and_channel_vectors():
    from src.activations import cnn_channel_vectors, cnn_run_from_channel_vectors
    torch.manual_seed(0)
    cnn = victims.make_cnn()
    x = torch.rand(5, 64) * 2 - 1
    assert cnn(x).shape == (5, 10)  # takes flat images, like the MLP victims
    vectors = cnn_channel_vectors(cnn, x)
    assert vectors.shape == (5 * 16, 32)
    # Position vectors put back into maps give the CNN's own logits.
    assert torch.allclose(cnn_run_from_channel_vectors(cnn, vectors, 5), cnn(x), atol=1e-6)
    # The first 16 vectors belong to the first image: changing image 1 leaves them alone.
    x2 = x.clone()
    x2[1] = 0.0
    assert torch.equal(cnn_channel_vectors(cnn, x2)[:16], vectors[:16])


def test_cnn_learns(models):
    x, y = models.X[models.train], models.Y[models.train]
    cnn, history = victims.train_cnn(x, y, seed=0, epochs=5)
    assert history[-1] < history[0]
    assert victims.accuracy(cnn, x, y) > 0.9

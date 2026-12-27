"""Tests for the MNIST study. Tests that need the MNIST files are skipped when data/mnist/ is empty."""

import numpy as np
import pytest
import torch

from experiments import mnist_study
from src import attacks, mnist
from src.activations import get_activations, run_from_layer

needs_mnist = pytest.mark.skipif(not (mnist.DATA_DIR / "train-images-idx3-ubyte").exists(), reason="no MNIST files")


def test_read_idx(tmp_path):
    """A hand-made IDX file with two 2 x 3 images is read back exactly."""
    header = bytes([0, 0, 8, 3]) + b"".join(int(n).to_bytes(4, "big") for n in (2, 2, 3))
    (tmp_path / "images").write_bytes(header + bytes(range(12)))
    assert np.array_equal(mnist.read_idx(tmp_path / "images"), np.arange(12).reshape(2, 2, 3))


@needs_mnist
def test_parts_do_not_overlap():
    """Training and dev images are different parts of the training file; sizes and pixel range are right."""
    x_train, _ = mnist.load_images("train")
    x_dev, y_dev = mnist.load_images("dev")
    x_test, _ = mnist.load_images("test")
    assert len(x_train) == 50000 and len(x_dev) == 10000 and len(x_test) == 10000
    full = mnist.read_idx(mnist.DATA_DIR / "train-images-idx3-ubyte").reshape(60000, -1)
    assert torch.equal(x_dev[0], torch.tensor(full[50000].copy()).float() / 127.5 - 1)
    assert x_dev.min() == -1 and x_dev.max() == 1 and y_dev.max() == 9


def test_layer_split_gives_the_same_logits():
    """Stopping at h2 and running the rest gives the CNN's own logits, so feature resets act on the right layer."""
    cnn = mnist.make_mnist_cnn()
    x = torch.randn(4, 784)
    acts = get_activations(cnn, x, "h2")
    assert acts.shape == (4, 128)
    assert torch.allclose(run_from_layer(cnn, acts, "h2"), cnn(x))


def test_attacks_run_on_flat_mnist_images():
    """Both attacks keep the shape and the pixel range."""
    cnn, unet = mnist.make_mnist_cnn(), mnist.TinyUNet(8)
    x, target = torch.rand(3, 784) * 2 - 1, torch.tensor([1, 2, 3])
    for x_adv in [attacks.targeted_fgsm(x, target, 0.1, cnn),
                  mnist_study.diffusion_images(x, target, 3, 2, cnn, unet, seed=0, batch=2)]:
        assert x_adv.shape == x.shape and x_adv.abs().max() <= 1


def make_rows(**changes):
    """Measure rows that support all five predictions, with some intervals replaced."""
    intervals = {"H1 switched": (1, 2), "H1 switched - 2 x rescaled": (0.5, 1), "fgsm top2 - random_active": (0.1, 0.2),
                 "diffusion top2 - random_active": (0.1, 0.2), "fgsm top2 - projection": (-0.05, 0.05),
                 "diffusion top2 - projection": (-0.05, 0.05), "fgsm: cross - other_image": (0.1, 0.2),
                 "diffusion: cross - other_image": (0.1, 0.2), **changes}
    return [{"measure": name, "ci_low": low, "ci_high": high} for name, (low, high) in intervals.items()]


def test_decision_rules():
    """Each prediction follows its written rule."""
    assert set(mnist_study.predictions_table(make_rows()).values()) == {"supported"}
    # M2 needs M1.
    no_m1 = mnist_study.predictions_table(make_rows(**{"H1 switched": (-1, 1)}))
    assert no_m1["M1"] == no_m1["M2"] == "inconclusive"
    # M4 needs the whole interval inside the margin, for both attacks.
    assert mnist_study.predictions_table(make_rows(**{"fgsm top2 - projection": (0.05, 0.12)}))["M4"] == "inconclusive"
    assert mnist_study.predictions_table(make_rows(**{"fgsm top2 - projection": (0.11, 0.2)}))["M4"] == "contradicted"
    # M3 and M5 need both attacks.
    assert mnist_study.predictions_table(make_rows(**{"diffusion: cross - other_image": (-0.1, 0.1)}))["M5"] == "inconclusive"


def test_final_test_is_guarded(tmp_path):
    """Without a committed prereg_mnist.md the final test refuses to run."""
    assert any("prereg_mnist.md" in problem for problem in mnist_study.final_test_problems(tmp_path))
    # A gates file that lacks a victim does not count as passed.
    (tmp_path / "results" / "mnist" / "dev").mkdir(parents=True)
    (tmp_path / "results" / "mnist" / "dev" / "gates.csv").write_text("victim,passes\n0,True\n1,True\n2,True\n3,True\n")
    assert any("quality gates" in problem for problem in mnist_study.final_test_problems(tmp_path))

"""Tests for experiments/cnn_attack_features.py (needs the CNN checkpoints from `make cnn`)."""

import pytest
import torch
import yaml

from experiments import cnn_attack_features as cnn_features
from src import victims
from src.models import load_all

pytestmark = pytest.mark.skipif(not (victims.CHECKPOINT_DIR / "cnn_seed0.pt").exists(),
                                reason="CNN checkpoints missing: run `make cnn` first")


@pytest.fixture(scope="module")
def setup():
    config = yaml.safe_load(open(cnn_features.REPO_ROOT / "configs" / "cnn.yaml"))
    cnn, sae = cnn_features.load_cnn_and_sae(config)
    m = load_all()
    x, y, _ = m.get_batch(m.dev_idx[:20])
    return cnn, sae, x, y


def test_codes_have_16_positions(setup):
    cnn, sae, x, _ = setup
    codes = cnn_features.image_codes(cnn, sae, x)
    assert codes.shape == (len(x), 16 * sae.W_dec.shape[1])
    summed = cnn_features.summed_codes(codes, sae.W_dec.shape[1])
    assert torch.allclose(summed.sum(dim=1), codes.sum(dim=1), atol=1e-4)


def test_unattacked_images_count_as_recovered(setup):
    # With x_adv = x_clean nothing changed, so the prediction is the clean one for both resets.
    cnn, sae, x, _ = setup
    top, control = cnn_features.cnn_causal_recovery(cnn, sae, x, x, k=2)
    assert top.all() and control.all()


def test_targets_are_wrong_classes(setup):
    cnn, _, x, y = setup
    keep, target = cnn_features.cnn_targets(cnn, x, y)
    assert (target != y).all() and keep.dtype == torch.bool

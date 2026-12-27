"""Test for experiments/cnn_generality.py: resetting every changed value must undo the SAE's whole change."""

import torch

from experiments import cnn_generality as c
from src import victims
from src.sae import TopKSAE


def test_value_edit_and_recovers():
    torch.manual_seed(0)
    cnn, sae = victims.make_cnn().eval(), TopKSAE(32, 40, 4)
    x_clean, x_adv = torch.rand(3, 64), torch.rand(3, 64)
    a_clean, a_adv = c.activations(cnn, x_clean), c.activations(cnn, x_adv)
    assert a_clean.shape == (3, 16 * 32)
    z_clean, z_adv = c.encode(sae, a_clean), c.encode(sae, a_adv)
    every_value = torch.arange(16 * 40).repeat(3, 1)
    edit = c.value_edit(sae, z_adv, z_clean, every_value)
    decoded = [sae.decode(z.reshape(48, 40)).reshape(3, -1) for z in (z_clean, z_adv)]
    assert torch.allclose(edit, decoded[0] - decoded[1], atol=1e-5)
    # The clean activation gives the clean prediction back.
    assert c.recovers(cnn, a_clean, cnn(x_clean).argmax(dim=1)).tolist() == [1.0, 1.0, 1.0]

"""Activation capture, the TopK SAE and its quality checks."""

import torch

from src import sae as sae_lib
from src.activations import collect, get_activations, layer_width, run_from_layer


def test_activation_shapes_and_split(models):
    x = models.X[:7]
    h1 = get_activations(models.V, x, "h1")
    h2 = get_activations(models.V, x, "h2")
    assert h1.shape == (7, 96) and h2.shape == (7, 64)
    assert layer_width(models.V, "h1") == 96 and layer_width(models.V, "h2") == 64
    # Read after the ReLU, so never negative.
    assert (h1 >= 0).all() and (h2 >= 0).all()
    # Splitting the network and running the rest gives the victim's own logits.
    for layer, acts in [("h1", h1), ("h2", h2)]:
        assert torch.allclose(run_from_layer(models.V, acts, layer), models.victim(x))
    # Batch size can change the last float digits on some platforms (seen on Windows: 3e-6), so not torch.equal.
    batched = collect(models.V, models.X[:600], "h2", batch=256)
    assert torch.allclose(batched, get_activations(models.V, models.X[:600], "h2"), atol=1e-5)


def test_topk_encoding_is_sparse_and_nonnegative():
    torch.manual_seed(0)
    sae = sae_lib.TopKSAE(d=10, n_features=40, k=3)
    z = sae.encode(torch.randn(50, 10))
    assert z.shape == (50, 40)
    assert ((z != 0).sum(dim=1) <= 3).all()
    assert (z >= 0).all()
    a_hat = sae.decode(z)
    assert a_hat.shape == (50, 10)


def test_quality_metrics_hand_checked():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert sae_lib.variance_explained(a, a) == 1.0
    # Predicting the mean activation explains nothing.
    assert abs(sae_lib.variance_explained(a, a.mean(dim=0).expand_as(a))) < 1e-7
    z = torch.tensor([[0.0, 1.0, 0.0], [0.0, 2.0, 0.5]])
    assert torch.allclose(sae_lib.feature_frequency(z), torch.tensor([0.0, 1.0, 0.5]))
    assert abs(sae_lib.dead_fraction(z) - 1 / 3) < 1e-7


def test_sae_learns_synthetic_sparse_data():
    # Activations built from 8 unit directions in 6-D, 2 active at a time: a k = 2 SAE
    # with 16 features should reconstruct them almost perfectly.
    generator = torch.Generator().manual_seed(0)
    directions = torch.randn(8, 6, generator=generator)
    directions = directions / directions.norm(dim=1, keepdim=True)
    codes = torch.zeros(2000, 8)
    for row in range(2000):
        chosen = torch.randperm(8, generator=generator)[:2]
        codes[row, chosen] = torch.rand(2, generator=generator) + 0.5
    acts = codes @ directions
    sae, history = sae_lib.train_sae(acts, n_features=16, k=2, steps=3000, seed=0)
    a_hat, _ = sae(acts)
    assert sae_lib.variance_explained(acts, a_hat) > 0.95
    # Decoder columns stay unit length.
    assert torch.allclose(sae.W_dec.norm(dim=0), torch.ones(16), atol=1e-5)
    assert history[-1][1] < history[0][1]


def test_spliced_accuracy_sanity(models):
    acts = collect(models.V, models.X[models.train], "h2")
    sae, _ = sae_lib.train_sae(acts, n_features=128, k=8, steps=500, seed=0)
    x, y, _ = models.get_batch(models.dev_idx)
    result = sae_lib.spliced_accuracy(models.V, sae, x, y, "h2")
    # Adding the SAE's error back must give exactly the original accuracy.
    assert result["spliced_with_error"] == result["original"] == 1.0
    assert 0.0 <= result["spliced"] <= 1.0


def test_save_and_load_roundtrip(tmp_path):
    sae = sae_lib.TopKSAE(d=5, n_features=12, k=2)
    path = tmp_path / "sae.pt"
    sae_lib.save_sae(sae, path)
    loaded = sae_lib.load_sae(path)
    a = torch.randn(4, 5)
    assert torch.equal(sae.encode(a), loaded.encode(a))
    assert (loaded.d, loaded.n_features, loaded.k) == (5, 12, 2)

"""The feature browser's attack-explorer data (needs the default h2 SAE from `make sae`)."""

import importlib.util
from pathlib import Path

import pytest

from src import sae as sae_lib
from src.models import load_all


@pytest.mark.skipif(not sae_lib.checkpoint_path("h2", 8, 4, 0).exists(), reason="run `make sae` first")
def test_attack_examples_are_both_hit_dev_images():
    path = Path(__file__).resolve().parent.parent / "site" / "build.py"
    spec = importlib.util.spec_from_file_location("site_build", path)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    m = load_all()
    examples = build.attack_examples(m)
    assert 30 < len(examples) <= 200
    first = examples[0]
    assert first["index"] in set(m.dev_idx.tolist())
    assert first["target"] != first["label"] and len(first["images"]) == 3
    for name in ["fgsm", "diffusion"]:
        sizes = [abs(c["dz"]) for c in first["changed"][name]]
        assert sizes == sorted(sizes, reverse=True)  # largest change first

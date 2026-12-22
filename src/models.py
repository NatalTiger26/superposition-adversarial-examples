"""Data, split and the four pretrained models, reproduced exactly from the assigned notebook.

The notebook embeds its pretrained weights as a base64 string `WEIGHTS` in one
code cell. Instead of copying that 540 KB string into this file, we read it out
of the notebook file. Everything else (data scaling, split, architectures, SVM,
eligible images, dev/holdout split and targets) is the notebook's given code
from cells 2, 4, 6 and 8, unchanged. `tests/test_models.py` executes those cells
and checks that this module gives identical results.

Usage:
    from src.models import load_all
    m = load_all()
    x, y, target = m.get_batch(m.dev_idx)
"""

import base64
import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torch import nn

from src.diffusion import device, time_input

REPO_ROOT = Path(__file__).resolve().parent.parent
# The working copy is tracked in git, so it also exists on a fresh clone.
# Its given cells are identical to the original in reference/.
NOTEBOOK_PATH = REPO_ROOT / "notebook" / "project_notebook.ipynb"


def find_code_cell(notebook_path, marker):
    """Return the source of the first code cell that contains `marker`.

    We search by content rather than by cell number, so the lookup still works
    if cells are added to the working copy of the notebook.

    Args:
        notebook_path: path to a .ipynb file.
        marker: a string that appears in the wanted cell, e.g. "WEIGHTS = '".

    Returns:
        the cell source as one string.
    """
    notebook = json.loads(Path(notebook_path).read_text())
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and marker in source:
            return source
    raise ValueError(f"No code cell containing {marker!r} in {notebook_path}")


def read_weights(notebook_path=NOTEBOOK_PATH):
    """Decode the notebook's embedded weights.

    The string is a base64-encoded zip of .npy arrays named like `victim_0`
    (first weight matrix), `victim_1` (first bias), `victim_2`, ... and the same
    for `den` (denoiser) and `noisy` (noisy classifier).

    Args:
        notebook_path: path to the notebook that holds the WEIGHTS cell.

    Returns:
        dict mapping array name -> np.ndarray.
    """
    source = find_code_cell(notebook_path, "WEIGHTS = '")
    match = re.search(r"WEIGHTS = '([A-Za-z0-9+/=]+)'", source)
    checkpoint = np.load(io.BytesIO(base64.b64decode(match.group(1))))
    return {name: checkpoint[name] for name in checkpoint.files}


def mlp(widths):
    """The notebook's MLP: Linear layers with ReLU between them, none at the end (cell 4).

    Args:
        widths: list of layer sizes, e.g. [64, 96, 64, 10] for the victim.

    Returns:
        nn.Sequential, for the victim: Linear(64,96), ReLU, Linear(96,64), ReLU, Linear(64,10).
    """
    layers = []
    for i in range(len(widths) - 1):
        layers.append(nn.Linear(widths[i], widths[i + 1]))
        if i < len(widths) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def load_network(widths, weights, name):
    """Build an MLP and copy the notebook's weights into it (cell 6).

    The .npy matrices are stored as (in, out), so they are transposed into
    PyTorch's (out, in) layout, exactly as the notebook does.

    Args:
        widths: layer sizes, e.g. [64, 96, 64, 10].
        weights: dict from `read_weights`.
        name: "victim", "den" or "noisy".

    Returns:
        nn.Sequential in eval mode with frozen parameters (requires_grad=False).
        We take gradients with respect to images, never with respect to these weights.
    """
    network = mlp(widths)
    layers = [layer for layer in network if isinstance(layer, nn.Linear)]
    with torch.no_grad():
        for j, layer in enumerate(layers):
            layer.weight.copy_(torch.from_numpy(weights[f"{name}_{2 * j}"].T))
            layer.bias.copy_(torch.from_numpy(weights[f"{name}_{2 * j + 1}"].reshape(-1)))
    network.to(device).eval().requires_grad_(False)
    return network


def load_data():
    """Load sklearn digits, scale to [-1, 1] and split 75/25 as the notebook does (cell 2).

    Returns:
        X: float32 tensor (1797, 64), pixels in [-1, 1].
        Y: long tensor (1797,), digit labels 0..9.
        train: int array (1347,), indices of training images.
        test: int array (450,), indices of test images.
    """
    data = load_digits()
    X = torch.tensor(data.data / 8 - 1, dtype=torch.float32, device=device)  # pixel range [0,16] -> [-1,1]
    Y = torch.tensor(data.target, dtype=torch.long, device=device)
    train, test = train_test_split(np.arange(len(X)), test_size=.25,
                                   random_state=42, stratify=data.target)
    return X, Y, train, test


def accuracy(pred, y):
    """Fraction of predictions equal to the labels (notebook cell 8).

    Args:
        pred: long tensor (B,). y: long tensor (B,).

    Returns:
        Python float in [0, 1].
    """
    return (pred == y).float().mean().item()


@dataclass
class NotebookSetup:
    """Everything the notebook's given cells create, in one place.

    Attributes:
        X, Y: all images (1797, 64) and labels (1797,).
        train, test: index arrays (1347,) and (450,).
        D: denoiser network, input (B, 75) -> noise (B, 64).
        V: victim network, input (B, 64) -> logits (B, 10).
        C: noisy classifier network, input (B, 75) -> logits (B, 10).
        ref: sklearn SVC judge, trained on the clean training images. Evaluation only,
            never used for gradients or to choose targets.
        eligible: test indices that both the victim and the SVM classify correctly.
        dev_idx: 200 eligible indices for all exploration and tuning.
        holdout_idx: the remaining eligible indices. Confirmatory runs only.
    """
    X: torch.Tensor
    Y: torch.Tensor
    train: np.ndarray
    test: np.ndarray
    D: nn.Sequential
    V: nn.Sequential
    C: nn.Sequential
    ref: SVC
    eligible: np.ndarray = None
    dev_idx: np.ndarray = None
    holdout_idx: np.ndarray = None

    def denoiser(self, x, t):
        """Predicted noise (B, 64) for noisy images x (B, 64) at times t (B,)."""
        return self.D(time_input(x, t))

    def victim(self, x):
        """Victim logits (B, 10) for clean images x (B, 64)."""
        return self.V(x)

    def noisy_classifier(self, x, t):
        """Noisy-classifier logits (B, 10) for noisy images x (B, 64) at times t (B,)."""
        return self.C(time_input(x, t))

    @torch.no_grad()
    def predict_v(self, x):
        """Victim's predicted digit (B,) for images x (B, 64)."""
        return self.victim(x).argmax(1)

    def predict_ref(self, x):
        """SVM judge's predicted digit (B,) for images x (B, 64)."""
        return torch.tensor(self.ref.predict(x.detach().cpu().numpy()), device=device)

    def get_batch(self, indices):
        """Images, labels and fixed wrong targets for a set of indices (notebook cell 8).

        The target is the victim's highest-scoring class other than the true
        label, chosen before any attack.

        Args:
            indices: int array of image indices, shape (B,).

        Returns:
            x: images (B, 64). y: labels (B,). target: wrong target labels (B,).
        """
        x, y = self.X[indices], self.Y[indices]
        # Pick the highest-scoring incorrect label, BEFORE the attack.
        logits = self.victim(x).detach().clone()
        logits[torch.arange(len(y)), y] = -float('inf')
        target = logits.argmax(1)
        return x, y, target


def load_all(notebook_path=NOTEBOOK_PATH):
    """Reproduce the notebook's given setup (cells 2, 4, 6 and 8).

    Args:
        notebook_path: notebook to read the embedded weights from.

    Returns:
        NotebookSetup with data, split, the four models, `eligible`, `dev_idx`
        and `holdout_idx`.
    """
    X, Y, train, test = load_data()
    weights = read_weights(notebook_path)
    D = load_network([75, 192, 192, 64], weights, "den")
    V = load_network([64, 96, 64, 10], weights, "victim")
    C = load_network([75, 128, 96, 10], weights, "noisy")
    # Train the evaluator only on the training split. It is NOT used to steer images.
    ref = SVC(C=5, gamma='scale').fit(X[train].numpy(), Y[train].numpy())
    m = NotebookSetup(X=X, Y=Y, train=train, test=test, D=D, V=V, C=C, ref=ref)

    # Fair evaluation: attack only examples the victim and evaluator both get right initially.
    correct_v = m.predict_v(X[test]) == Y[test]
    correct_ref = m.predict_ref(X[test]) == Y[test]
    m.eligible = test[(correct_v & correct_ref).numpy()]
    m.dev_idx = np.random.default_rng(71).choice(m.eligible, 200, replace=False)
    m.holdout_idx = m.eligible[~np.isin(m.eligible, m.dev_idx)]
    return m

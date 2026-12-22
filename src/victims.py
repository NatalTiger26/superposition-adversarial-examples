"""Retrained MLP victims with controlled superposition (for H4 and H5).

Same architecture as the notebook victim, 64 -> 96 -> width -> 10 with ReLUs,
trained on the same training images. Two ways to change superposition at the
second hidden layer (h2):
  - its width: a narrow layer must pack features more tightly than a wide one;
  - an L1 penalty on its activations at the original width (64), which pushes
    activations to be sparse.
`train_victim` also accepts a function that makes adversarial examples, which
`experiments/adv_train.py` uses with Ajay's targeted FGSM for H5. No attack is
implemented here.

The original notebook victim's training recipe is not given, so these victims
use our own recipe (Adam, cross-entropy). They are compared with each other,
not with the notebook victim.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.models import mlp

WIDTHS = [32, 64, 128, 256, 512]
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "victims"


def make_victim(width):
    """An untrained MLP 64 -> 96 -> width -> 10 (nn.Sequential, same layout as the notebook victim)."""
    return mlp([64, 96, width, 10])


def train_victim(x, y, width, seed, l1=0.0, epochs=100, batch=64, lr=1e-3, make_adversarial=None):
    """Train one victim with Adam on cross-entropy, optionally with an L1 activation penalty or adversarial examples.

    Args:
        x: training images (N, 64). y: labels (N,).
        width: width of the second hidden layer h2.
        seed: seed for the initial weights and the batch order.
        l1: weight of the penalty l1 * mean(|h2 activations|). 0 turns it off.
        epochs: passes over the training images.
        batch: images per step.
        lr: Adam learning rate.
        make_adversarial: None for standard training. Otherwise a function
            (images (B, 64), targets (B,), model) -> adversarial images (B, 64). Each
            batch then trains on half clean and half adversarial loss. The target
            for each image is the model's current highest-scoring wrong class, the
            same rule the notebook uses to pick targets.

    Returns:
        (trained nn.Sequential in eval mode, list of mean training loss per epoch).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = make_victim(width)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            xb, yb = x[idx], y[idx]
            h2 = model[:4](xb)  # activations after the second ReLU, (B, width)
            logits = model[4:](h2)
            loss = F.cross_entropy(logits, yb) + l1 * h2.abs().mean()
            if make_adversarial is not None:
                with torch.no_grad():
                    wrong = logits.detach().clone()
                    wrong[torch.arange(len(yb)), yb] = -float("inf")
                    target = wrong.argmax(dim=1)
                x_adv = make_adversarial(xb, target, model).detach()
                loss = 0.5 * loss + 0.5 * F.cross_entropy(model(x_adv), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history.append(total / len(x))
    return model.eval(), history


@torch.no_grad()
def accuracy(model, x, y):
    """Fraction of images x (N, 64) that `model` labels correctly (labels y (N,)). Python float."""
    return (model(x).argmax(dim=1) == y).float().mean().item()


def victim_name(width, seed, l1=0.0, prefix="victim"):
    """File-name stem, e.g. 'victim_w64_seed0' or 'victim_l1_w64_seed0'."""
    tag = f"{prefix}_l1" if l1 > 0 else prefix
    return f"{tag}_w{width}_seed{seed}"


def save_victim(model, width, l1, path):
    """Save a victim's h2 width, L1 weight and parameters to `path` (.pt)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"width": width, "l1": l1, "state_dict": model.state_dict()}, path)


def load_victim(path):
    """Load a victim saved with `save_victim`. Returns (nn.Sequential in eval mode, width, l1)."""
    saved = torch.load(path, weights_only=True)
    model = make_victim(saved["width"])
    model.load_state_dict(saved["state_dict"])
    return model.eval(), saved["width"], saved["l1"]


# ---------------------------------------------------------------------------
# Stretch task S1: a small CNN victim on the same 8x8 digits (Sarthak owns the follow-up).
# ---------------------------------------------------------------------------

def make_cnn():
    """An untrained CNN that, like the MLP victims, takes flat images (B, 64) and returns logits (B, 10).

    Taking flat images means the attack functions in src/attacks.py work on it unchanged.

        index: 0          1                  2     3           4                   5     6        7
        module Unflatten  Conv(1->16, 3x3)   ReLU  MaxPool(2)  Conv(16->32, 3x3)   ReLU  Flatten  Linear(512 -> 10)
        shape  (B,1,8,8)  (B,16,8,8)               (B,16,4,4)  (B,32,4,4)                 (B,512)  (B,10)

    Padding 1 keeps the 3x3 convolutions from shrinking the image. The last conv
    layer's output (after module 5) has 32 channels at 4 x 4 = 16 positions.
    """
    return nn.Sequential(
        nn.Unflatten(1, (1, 8, 8)),
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 4 * 4, 10),
    )


def train_cnn(x, y, seed, epochs=60, batch=64, lr=1e-3):
    """Train the CNN with Adam on cross-entropy.

    Args:
        x: training images (N, 64). y: labels (N,).
        seed: seed for the initial weights and the batch order.
        epochs, batch, lr: training settings.

    Returns:
        (trained nn.Sequential in eval mode, list of mean training loss per epoch).
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = make_cnn()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        history.append(total / len(x))
    return model.eval(), history

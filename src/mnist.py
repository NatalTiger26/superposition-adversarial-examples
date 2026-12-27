"""MNIST versions of the data, victim and denoiser (28 x 28 images instead of 8 x 8).

Images stay flat, (B, 784), with pixels in [-1, 1], and the noise schedule is the project's own (src/diffusion.py).
So the attacks in src/attacks.py and the SAE code run on MNIST without changes.

The U-Net is the course's `TinyUNet` (Diffusions lecture notebook, cells 100 and 105), with a wrapper for flat images.
MNIST is not in the repo: put the four unzipped IDX files into data/mnist/ (see README.md).
"""

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src.diffusion import T, a, b

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mnist"
CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "mnist"
N_TRAIN = 50000  # the first 50,000 training images train everything; dev images come from the other 10,000


# --- Data ------------------------------------------------------------------------------------------------------------

def read_idx(path):
    """Read one MNIST file. The header holds the number of dimensions (byte 3), then each size as a 4-byte integer.

    Returns:
        uint8 array, (N, 28, 28) for images or (N,) for labels.
    """
    raw = Path(path).read_bytes()
    n_dims = raw[3]
    shape = np.frombuffer(raw, dtype=">i4", count=n_dims, offset=4)
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * n_dims).reshape(shape)


def load_images(part):
    """Images and labels of one part of MNIST.

    Args:
        part: "train" (first 50,000 training images), "dev" (the other 10,000) or "test" (the separate test file).

    Returns:
        x: float tensor (N, 784) in [-1, 1]. y: long tensor (N,).
    """
    prefix = "t10k" if part == "test" else "train"
    x = read_idx(DATA_DIR / f"{prefix}-images-idx3-ubyte")
    y = read_idx(DATA_DIR / f"{prefix}-labels-idx1-ubyte")
    if part == "train":
        x, y = x[:N_TRAIN], y[:N_TRAIN]
    elif part == "dev":
        x, y = x[N_TRAIN:], y[N_TRAIN:]
    x = torch.tensor(x.reshape(len(x), -1), dtype=torch.float32) / 127.5 - 1
    return x, torch.tensor(y, dtype=torch.long)


# --- Victim ----------------------------------------------------------------------------------------------------------

def make_mnist_cnn():
    """An untrained CNN: flat images (B, 784) -> logits (B, 10).

        index: 0           1        2                    3     4
        module conv block  Flatten  Linear(1568 -> 128)  ReLU  Linear(128 -> 10)

    The conv block takes (B, 784) to (B, 32, 7, 7). The 128 activations after index 3 are "h2", at the same index as in
    the MLP victims, so src/activations.py and the feature-reset code work on both.
    """
    conv_block = nn.Sequential(
        nn.Unflatten(1, (1, 28, 28)),
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
    return nn.Sequential(conv_block, nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10))


def train_mnist_cnn(x, y, seed, epochs, batch, lr, device):
    """Train one victim with Adam on cross-entropy.

    Args:
        x: training images (N, 784). y: labels (N,). seed: initial weights and batch order.
        epochs, batch, lr: training settings. device: where to train, e.g. "mps".

    Returns:
        the trained nn.Sequential, on the CPU, in eval mode.
    """
    torch.manual_seed(seed)
    model = make_mnist_cnn().to(device)
    x, y = x.to(device), y.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator).to(device)
        for start in range(0, len(x), batch):
            idx = order[start:start + batch]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model.cpu().eval()


# --- Denoiser (course code) ------------------------------------------------------------------------------------------

def unet_time_features(t):
    """The U-Net's 17 time features for time indices t (B,): t/T, then 8 sines and 8 cosines. Returns (B, 17)."""
    u = (t.float() / T).reshape(-1, 1)
    phase = 2 * math.pi * u * 2.0 ** torch.arange(8, device=t.device)
    return torch.cat([u, phase.sin(), phase.cos()], dim=1)


class ResBlock(nn.Module):
    """Two 3x3 convolutions with a skip connection; the time embedding is added between them (course code)."""

    def __init__(self, in_ch, out_ch, time_dim=64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, temb):
        """x (B, in_ch, H, W), temb (B, time_dim) -> (B, out_ch, H, W)."""
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.time_proj(temb)[:, :, None, None]
        h = self.norm2(self.conv2(F.silu(h)))
        return F.silu(h + self.skip(x))


class TinyUNet(nn.Module):
    """Predicts the noise in a noisy digit (course code, without the class labels, for flat images)."""

    def __init__(self, base):
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(17, 64), nn.SiLU(), nn.Linear(64, 64))
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)
        self.enc = ResBlock(base, base)
        self.down = nn.Conv2d(base, 2 * base, 4, stride=2, padding=1)
        self.low = ResBlock(2 * base, 2 * base)
        self.mid = ResBlock(2 * base, 2 * base)
        self.up = nn.Conv2d(2 * base, base, 3, padding=1)
        self.dec = ResBlock(2 * base, base)
        self.out = nn.Conv2d(base, 1, 3, padding=1)

    def forward(self, xt, t):
        """Noisy flat images xt (B, 784) at times t (B,) -> predicted noise (B, 784)."""
        temb = self.time_mlp(unet_time_features(t))
        high = self.enc(self.in_conv(xt.reshape(-1, 1, 28, 28)), temb)  # (B, base, 28, 28)
        low = self.mid(self.low(self.down(high), temb), temb)            # (B, 2 * base, 14, 14)
        up = self.up(F.interpolate(low, scale_factor=2, mode="nearest"))
        h = self.dec(torch.cat([up, high], dim=1), temb)
        return self.out(h).reshape(-1, 784)


def train_unet(x, base, steps, batch, lr, seed, device, ema_decay=0.995):
    """Train the denoiser to predict the noise that was added (mean squared error), as in the course notebook.

    Args:
        x: training images (N, 784). base: number of channels. steps, batch, lr: training settings.
        seed: initial weights, images, times and noise. device: where to train.
        ema_decay: the returned weights are a running average over steps, which is smoother than the last step.

    Returns:
        (the averaged TinyUNet on the CPU in eval mode, list of (step, mean loss of the last 500 steps)).
    """
    torch.manual_seed(seed)
    net = TinyUNet(base).to(device)
    ema = copy.deepcopy(net).requires_grad_(False)
    x = x.to(device)
    scale, noise_level = a.float().to(device), b.float().to(device)  # the schedule a_t, b_t
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    history, losses = [], []
    for step in range(1, steps + 1):
        x0 = x[torch.randint(0, len(x), (batch,), device=device)]
        t = torch.randint(1, T + 1, (batch,), device=device)
        eps = torch.randn_like(x0)
        xt = scale[t][:, None] * x0 + noise_level[t][:, None] * eps
        loss = F.mse_loss(net(xt, t), eps)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        decay = min(ema_decay, (1 + step) / (10 + step))  # forget the untrained start quickly
        with torch.no_grad():
            for average, current in zip(ema.parameters(), net.parameters()):
                average.mul_(decay).add_(current, alpha=1 - decay)
        losses.append(loss.detach())
        if step % 500 == 0:
            history.append((step, torch.stack(losses).mean().item()))
            losses = []
            print(f"U-Net step {step}: loss {history[-1][1]:.4f}", flush=True)
    return ema.cpu().eval(), history

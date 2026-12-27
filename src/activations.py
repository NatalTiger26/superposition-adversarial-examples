"""Read the victim's hidden activations, and run the victim from a hidden layer onwards.

The victim is an nn.Sequential:
    index:   0              1     2              3     4
    module:  Linear(64,96)  ReLU  Linear(96,64)  ReLU  Linear(64,10)
Layer "h1" is the output of module 1 (width 96), layer "h2" the output of
module 3 (width 64 for the notebook victim). Both are read after the ReLU.
Slicing the Sequential splits the network into "up to the layer" and "the
rest", which is simpler than forward hooks and lets us replace activations.
The retrained victims in src/victims.py have the same structure, with a
different width for h2.
"""

import torch
from torch import nn

# Number of modules up to and including the ReLU of each hidden layer.
LAYER_END = {"h1": 2, "h2": 4}


def layer_width(victim, layer):
    """Width of a hidden layer.

    Args:
        victim: nn.Sequential MLP as above.
        layer: "h1" or "h2".

    Returns:
        int, e.g. 96 for h1 and 64 for h2 of the notebook victim.
    """
    linear = victim[LAYER_END[layer] - 2]
    assert isinstance(linear, nn.Linear)
    return linear.out_features


def get_activations(victim, x, layer):
    """Hidden activations of the victim, after the ReLU.

    Args:
        victim: nn.Sequential MLP as above (for the notebook victim pass `m.V`,
            not the bound method `m.victim`).
        x: images (B, 64).
        layer: "h1" or "h2".

    Returns:
        activations (B, d_layer). Gradients flow back to x if x requires grad.
    """
    assert x.ndim == 2, f"expected flat images (B, pixels), got {tuple(x.shape)}"
    if isinstance(victim[0], nn.Linear):  # the MNIST victim starts with a conv block instead
        assert x.shape[1] == victim[0].in_features, f"expected {victim[0].in_features} pixels, got {x.shape[1]}"
    acts = victim[:LAYER_END[layer]](x)
    assert acts.shape == (len(x), layer_width(victim, layer))
    return acts


def run_from_layer(victim, acts, layer):
    """Run the rest of the victim on (possibly edited) hidden activations.

    Args:
        victim: nn.Sequential MLP as above.
        acts: activations (B, d_layer) at `layer`.
        layer: "h1" or "h2".

    Returns:
        logits (B, 10).
    """
    assert acts.ndim == 2 and acts.shape[1] == layer_width(victim, layer)
    return victim[LAYER_END[layer]:](acts)


@torch.no_grad()
def collect(victim, x, layer, batch=512):
    """`get_activations` without gradients, in chunks, for whole datasets.

    Args:
        victim: nn.Sequential MLP. x: images (N, 64). layer: "h1" or "h2".
        batch: chunk size.

    Returns:
        activations (N, d_layer).
    """
    return torch.cat([get_activations(victim, x[i:i + batch], layer) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------------------
# CNN victim (stretch task S1): per-position channel vectors of the last conv layer.
# ---------------------------------------------------------------------------

# Modules of src.victims.make_cnn() up to and including the ReLU after the last conv layer.
CNN_LAST_CONV_END = 6


def cnn_channel_vectors(cnn, x):
    """Split the last conv layer's feature maps into one channel vector per position.

    A conv layer applies the same filters at every position, so the natural SAE
    input is the C-channel vector at one position (a "conv SAE").

    Args:
        cnn: nn.Sequential from src.victims.make_cnn(). x: images (B, 64).

    Returns:
        vectors (B * H * W, C): for the default CNN (B * 16, 32), ordered image by image,
        then row by row, then column by column.
    """
    maps = cnn[:CNN_LAST_CONV_END](x)  # (B, C, H, W)
    channels = maps.shape[1]
    return maps.permute(0, 2, 3, 1).reshape(-1, channels)


def cnn_run_from_channel_vectors(cnn, vectors, n_images, height=4, width=4):
    """Put channel vectors back into feature maps and run the rest of the CNN.

    Args:
        cnn: nn.Sequential from make_cnn(). vectors: (n_images * height * width, C), in the
            order produced by `cnn_channel_vectors`. n_images: B.

    Returns:
        logits (B, 10).
    """
    channels = vectors.shape[1]
    maps = vectors.reshape(n_images, height, width, channels).permute(0, 3, 1, 2)  # (B, C, H, W)
    return cnn[CNN_LAST_CONV_END:](maps)

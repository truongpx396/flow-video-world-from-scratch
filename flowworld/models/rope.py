# Generated from chapters/ch05_video/main.py. Edit that file instead.
"""Library code explained in chapter 05."""

import torch


def turn_angles(positions, width):
    """The angle of each arrow. `positions` is [N, axes]. Two numbers make one arrow."""
    arrows, axes = width // 2, positions.shape[1]
    shares = [arrows // axes] * axes  # the axes share the arrows
    shares[0] += arrows - sum(shares)
    parts = []
    for axis, count in enumerate(shares):
        speeds = 100 ** -(torch.arange(count) / count)  # from 1 down to nearly 1/100
        parts.append(positions[:, axis, None] * speeds)
    return torch.cat(parts, dim=1)


def turn(x, angles):
    """Turn each pair of numbers in `x` [.., N, width] by its angle [N, width / 2]."""
    across, up = x[..., ::2], x[..., 1::2]
    turned = across * angles.cos() - up * angles.sin(), across * angles.sin() + up * angles.cos()
    return torch.stack(turned, dim=-1).flatten(-2)

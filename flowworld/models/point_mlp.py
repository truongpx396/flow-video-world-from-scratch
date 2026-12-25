# Generated from chapters/ch02_flow_points/main.py. Edit that file instead.
"""Library code explained in chapter 02."""

import torch
from torch import nn


class PointMLP(nn.Module):
    """Predict the velocity of 2D dots from their places and the flow time."""

    def __init__(self, width=128, depth=3, speeds=(2.0, 4.0)):
        super().__init__()
        self.speeds = speeds
        sizes = [3 + 3 * 2 * len(speeds)] + [width] * depth
        layers = []
        for before, after in zip(sizes, sizes[1:], strict=False):
            layers += [nn.Linear(before, after), nn.SiLU()]  # SiLU is a smooth bend
        self.layers = nn.Sequential(*layers, nn.Linear(width, 2))

    def forward(self, x_t, t):
        """`x_t` has shape [B, 2], and `t` has shape [B]."""
        inputs = torch.cat([x_t, t[:, None]], dim=1)
        waves = [wave(speed * inputs) for speed in self.speeds for wave in (torch.sin, torch.cos)]
        return self.layers(torch.cat([inputs, *waves], dim=1))

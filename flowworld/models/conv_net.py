# Generated from chapters/ch03_points_to_pictures/main.py. Edit that file instead.
"""Library code explained in chapter 03."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def waves(values, count=64):
    """Turn each number into `count` waves, from slow to fast. Adds one dimension at the end."""
    speeds = torch.logspace(0, 2, count // 2, device=values.device)  # from 1 to 100
    angles = math.pi / 2 * values[..., None] * speeds
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class ConvBlock(nn.Module):
    """Two convolutions. The condition is added between them."""

    def __init__(self, before, after, condition):
        super().__init__()
        self.first = nn.Conv2d(before, after, 3, padding=1)
        self.second = nn.Conv2d(after, after, 3, padding=1)
        self.norm_1, self.norm_2 = nn.GroupNorm(8, after), nn.GroupNorm(8, after)
        self.tell = nn.Linear(condition, after)
        self.short = nn.Conv2d(before, after, 1)

    def forward(self, x, condition):
        y = F.silu(self.norm_1(self.first(x)))
        y = y + self.tell(condition)[:, :, None, None]  # the same for every pixel
        y = F.silu(self.norm_2(self.second(y)))
        return self.short(x) + y


class ConvNet(nn.Module):
    """A small U-Net that predicts the velocity of pictures [B, 3, H, W]."""

    def __init__(self, width=32, labels=12):
        super().__init__()
        self.labels = labels  # this number itself means "no label"
        small, middle, large = width, 2 * width, 4 * width
        self.clock = nn.Sequential(nn.Linear(64, large), nn.SiLU(), nn.Linear(large, large))
        self.name = nn.Embedding(labels + 1, large)  # one list of numbers for each label
        self.down_1 = ConvBlock(3, small, large)
        self.down_2 = ConvBlock(small, middle, large)
        self.down_3 = ConvBlock(middle, large, large)
        self.bottom = ConvBlock(large, large, large)
        self.up_2 = ConvBlock(large + middle, middle, large)
        self.up_1 = ConvBlock(middle + small, small, large)
        self.out = nn.Conv2d(small, 3, 3, padding=1)

    def forward(self, x_t, t, label=None):
        if label is None:
            label = torch.full((len(x_t),), self.labels, device=x_t.device)
        condition = F.silu(self.clock(waves(t)) + self.name(label))
        a = self.down_1(x_t, condition)  # 32 x 32
        b = self.down_2(F.avg_pool2d(a, 2), condition)  # 16 x 16
        c = self.down_3(F.avg_pool2d(b, 2), condition)  # 8 x 8
        c = self.bottom(c, condition)
        b = self.up_2(torch.cat([F.interpolate(c, scale_factor=2), b], dim=1), condition)
        a = self.up_1(torch.cat([F.interpolate(b, scale_factor=2), a], dim=1), condition)
        return self.out(a)

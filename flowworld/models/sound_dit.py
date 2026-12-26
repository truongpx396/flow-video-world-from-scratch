# Generated from chapters/ch15_sound/main.py. Edit that file instead.
"""Library code explained in chapter 15."""

import torch
from torch import nn

from flowworld.models.conv_net import waves
from flowworld.models.dit import Block
from flowworld.models.video_dit import Turner


class SoundDiT(nn.Module):
    """A diffusion transformer that predicts the velocity of sound tokens [B, N, channels]."""

    def __init__(self, width=96, depth=4, heads=4, tokens=64, channels=8, labels=3):
        super().__init__()
        self.labels = labels  # this number itself means "no label"
        self.enter = nn.Linear(channels, width)
        self.clock = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.name = nn.Embedding(labels + 1, width)
        nn.init.normal_(self.name.weight, std=0.02)
        self.turn = Turner(torch.arange(tokens)[:, None], width // heads)  # positions in time
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, channels)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def describe(self, t, label=None):
        """The condition [B, 1, D]: the flow time and the label."""
        if label is None:
            label = torch.full_like(t, self.labels, dtype=torch.long)
        return (self.clock(waves(t)) + self.name(label))[:, None]

    def forward(self, x_t, t, label=None):
        condition, x = self.describe(t, label), self.enter(x_t)
        for block in self.blocks:
            x = block(x, condition, self.turn)
        return self.leave(self.norm(x))

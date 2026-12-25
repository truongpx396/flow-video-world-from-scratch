# Generated from chapters/ch06_measure/main.py. Edit that file instead.
"""Library code explained in chapter 06."""

import math

import torch
import torch.nn.functional as F
from torch import nn


def feature_distance(real, ours):
    """Compare the averages and spreads of two crowds of features [N, D]. 0 means equal."""
    real, ours = real.double().cpu(), ours.double().cpu()
    centers = (real.mean(0) - ours.mean(0)).square().sum()
    a, b = torch.atleast_2d(torch.cov(real.T)), torch.atleast_2d(torch.cov(ours.T))
    shared = torch.linalg.eigvals(a @ b).real.clamp(min=0).sqrt().sum()
    return (centers + a.trace() + b.trace() - 2 * shared).item()


class ClipReader(nn.Module):
    """A small network that names the object in a clip. Its last layer but one gives features."""

    def __init__(self, width=16, features=16, labels=12):
        super().__init__()
        self.look = nn.Sequential(  # each frame alone: 32 -> 16 -> 8 -> 4 pixels
            nn.Conv2d(3, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(2 * width, 4 * width, 3, stride=2, padding=1), nn.ReLU(),
        )  # fmt: skip
        self.join = nn.Conv3d(4 * width, features, 3, padding=1)  # neighbors in time and space
        self.name = nn.Linear(features, labels)

    def features(self, clips):
        """A short description [B, features] of clips [B, T, C, H, W]."""
        seen = self.look(clips.flatten(0, 1)).unflatten(0, clips.shape[:2])
        return F.relu(self.join(seen.transpose(1, 2))).mean(dim=(2, 3, 4))

    def forward(self, clips):
        return self.name(self.features(clips))


def by_luck(wins, games):
    """The chance to win at least this often if both models are equally good."""
    return sum(math.comb(games, k) for k in range(wins, games + 1)) / 2**games


def blind_order(pairs, seed=0):
    """For each pair: True if the first model is shown on the left. Keep it secret!"""
    return torch.rand(pairs, generator=torch.Generator().manual_seed(seed)) < 0.5


def honest_winner(a, b):
    """Compare the scores of two models over several seeds. Higher is better."""
    if min(len(a), len(b)) < 3:
        return "not enough seeds"
    if min(a) > max(b):
        return "the first"
    if min(b) > max(a):
        return "the second"
    return "no clear winner"

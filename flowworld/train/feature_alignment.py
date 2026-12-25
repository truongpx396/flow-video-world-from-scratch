# Generated from chapters/ch08_faster/main.py. Edit that file instead.
"""Library code explained in chapter 08."""

import torch
import torch.nn.functional as F
from torch import nn


def reader_features(reader):
    """What the small network of chapter 06 sees: [B, T, features, places, places]."""

    def look(clips):
        seen = reader.look(clips.flatten(0, 1)).unflatten(0, clips.shape[:2])
        return F.relu(reader.join(seen.transpose(1, 2))).transpose(1, 2)

    return look


class FeatureAlignment(nn.Module):
    """A second task: guess from our tokens what a trained network sees in the clean clip."""

    def __init__(self, model, look, block, width, features):
        super().__init__()
        self.look = look
        self.guess = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, features))
        model.blocks[block].register_forward_hook(self.remember)

    def remember(self, block, inputs, tokens):
        self.tokens = tokens  # [B, T, N, D] after a block for space

    def loss(self, clips):
        """0 if every guess points in the right direction, up to 2 if all are wrong."""
        with torch.no_grad():
            wanted = self.look(clips).flatten(0, 1)  # [B * T, features, places, places]
        tokens = self.tokens.flatten(0, 1).transpose(1, 2)
        side = round(tokens.shape[-1] ** 0.5)
        tokens = F.adaptive_avg_pool2d(tokens.unflatten(2, (side, side)), wanted.shape[-2:])
        guess = self.guess(tokens.movedim(1, -1))
        return 1 - F.cosine_similarity(guess, wanted.movedim(1, -1), dim=-1, eps=1e-6).mean()

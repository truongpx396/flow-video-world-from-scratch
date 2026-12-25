# Generated from chapters/ch04_transformer/main.py. Edit that file instead.
"""Library code explained in chapter 04."""

import torch
from torch import nn

from flowworld.models.attention import Attention
from flowworld.models.conv_net import waves


def to_patches(pictures, patch):
    """Cut pictures [B, C, H, W] into tokens [B, N, C * patch * patch]."""
    b, c, h, w = pictures.shape
    x = pictures.reshape(b, c, h // patch, patch, w // patch, patch)
    return x.permute(0, 2, 4, 1, 3, 5).flatten(3).flatten(1, 2)


def from_patches(tokens, patch, height, width):
    """Put the tokens back together. The exact reverse of `to_patches`."""
    b, rows, columns = len(tokens), height // patch, width // patch
    x = tokens.reshape(b, rows, columns, -1, patch, patch)
    return x.permute(0, 3, 1, 4, 2, 5).reshape(b, -1, height, width)


def places(rows, columns, width):
    """A pattern of `width` numbers for each place in the grid, with shape [N, width]."""
    row, column = torch.meshgrid(
        torch.arange(rows) / rows, torch.arange(columns) / columns, indexing="ij"
    )
    halves = [waves(row.flatten(), width // 2), waves(column.flatten(), width // 2)]
    return torch.cat(halves, dim=-1)


class Block(nn.Module):
    """Ask, then think. The condition sets scale, shift, and gate of both parts."""

    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)  # brings numbers to normal size
        self.ask = Attention(width, heads)
        self.think = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.adapt = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.adapt[1].weight)  # start as "do nothing"
        nn.init.zeros_(self.adapt[1].bias)

    def forward(self, x, condition, turn=None, mask=None):
        """`x` is [.., N, D], and `condition` is [.., 1, D] or [.., N, D]."""
        scale_1, shift_1, gate_1, scale_2, shift_2, gate_2 = self.adapt(condition).chunk(6, dim=-1)
        x = x + gate_1 * self.ask(self.norm(x) * (1 + scale_1) + shift_1, turn, mask)
        return x + gate_2 * self.think(self.norm(x) * (1 + scale_2) + shift_2)


class DiT(nn.Module):
    """A diffusion transformer that predicts the velocity of pictures [B, C, H, W]."""

    def __init__(self, width=128, depth=4, heads=4, patch=4, size=32, labels=12, positions=True,
                 channels=3):  # fmt: skip
        super().__init__()
        self.patch, self.labels = patch, labels  # the number `labels` means "no label"
        self.enter = nn.Linear(channels * patch**2, width)
        pattern = places(size // patch, size // patch, width) * positions
        self.places = nn.Parameter(pattern)  # training may improve the patterns
        self.clock = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        self.name = nn.Embedding(labels + 1, width)
        nn.init.normal_(self.name.weight, std=0.02)  # small, so the gates open slowly
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.leave = nn.Linear(width, channels * patch**2)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.places.requires_grad_(positions)

    def describe(self, t, label=None):
        """The condition: the flow time and the label, as one list of numbers."""
        if label is None:
            label = torch.full_like(t, self.labels, dtype=torch.long)
        return self.clock(waves(t)) + self.name(label)

    def forward(self, x_t, t, label=None):
        condition = self.describe(t, label)[:, None]  # one for all tokens
        x = self.enter(to_patches(x_t, self.patch)) + self.places
        for block in self.blocks:
            x = block(x, condition)
        return from_patches(self.leave(self.norm(x)), self.patch, *x_t.shape[-2:])

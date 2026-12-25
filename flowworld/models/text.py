# Generated from chapters/ch10_control/main.py. Edit that file instead.
"""Library code explained in chapter 10."""

import torch
from torch import nn

from flowworld.world.colors import COLORS
from flowworld.world.render import SHAPES

WORDS = ["(nothing)", "(start)", "a", "and", "slow", "fast", *COLORS, *SHAPES]


def read_words(prompts, length=12, device="cpu"):
    """Turn prompts into numbers [B, length]. Words that we do not know are an error."""
    rows = []
    for prompt in prompts:
        words = prompt.lower().replace(",", " ").split()
        unknown = [word for word in words if word not in WORDS[2:]]
        if unknown:
            raise ValueError(f"I do not know: {', '.join(unknown)}. I know: {', '.join(WORDS[2:])}")
        if len(words) >= length:
            raise ValueError(f"the prompt has {len(words)} words, but only {length - 1} fit")
        rows.append([1, *map(WORDS.index, words)] + [0] * (length - 1 - len(words)))
    return torch.tensor(rows, device=device)


class TextReader(nn.Module):
    """Reads prompts [B, L] as a whole, and returns tokens [B, L, D]."""

    def __init__(self, width, heads=4, depth=2, length=12):
        super().__init__()
        self.table = nn.Embedding(len(WORDS), width)
        self.places = nn.Parameter(0.02 * torch.randn(length, width))
        self.blocks = nn.Sequential(*[
            nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0, activation="gelu",
                                       batch_first=True, norm_first=True)
            for _ in range(depth)
        ])  # fmt: skip
        self.norm = nn.LayerNorm(width)

    def forward(self, words):
        return self.norm(self.blocks(self.table(words) + self.places[: words.shape[1]]))

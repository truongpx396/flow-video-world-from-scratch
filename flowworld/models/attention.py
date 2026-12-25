# Generated from chapters/ch04_transformer/main.py. Edit that file instead.
"""Library code explained in chapter 04."""

import math

import torch.nn.functional as F
from torch import nn


def simple_attention(query, key, value, mask=None):
    """Every query [.., N, D] looks at all keys. `mask` is True where looking is allowed."""
    fit = query @ key.transpose(-2, -1) / math.sqrt(query.shape[-1])
    if mask is not None:
        fit = fit.masked_fill(~mask, -math.inf)
    return fit.softmax(dim=-1) @ value


def fast_attention(query, key, value, mask=None):
    """The same answer from PyTorch. Its fast programs want exactly 4 dimensions."""
    parts = (x.flatten(0, -4) for x in (query, key, value))  # [rows, heads, N, D / heads]
    answer = F.scaled_dot_product_attention(*parts, mask)
    return answer.unflatten(0, query.shape[:-3])


class Attention(nn.Module):
    """All tokens [.., N, D] ask each other, with several heads."""

    def __init__(self, width, heads, simple=False):
        super().__init__()
        self.heads = heads
        self.ask = nn.Linear(width, 3 * width)  # query, key, and value in one go
        self.out = nn.Linear(width, width)
        self.look = simple_attention if simple else fast_attention

    def forward(self, x, turn=None, mask=None):
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))  # [.., N, 3, heads, D / heads]
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)  # each [.., heads, N, D / heads]
        if turn is not None:
            query, key = turn(query), turn(key)
        answer = self.look(query, key, value, mask)
        return self.out(answer.transpose(-3, -2).flatten(-2))

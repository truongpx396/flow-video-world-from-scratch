# Generated from chapters/ch17_scale/main.py. Edit that file instead.
"""Library code explained in chapter 17."""

import copy

import torch
from torch import nn


class ExpertLayer(nn.Module):
    """Several small networks. A router sends each token [.., D] to the `active` best ones."""

    def __init__(self, width, experts=4, active=1):
        super().__init__()
        self.router, self.active = nn.Linear(width, experts, bias=False), active
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))
            for _ in range(experts)
        )

    def forward(self, x):
        rows, count = x.flatten(0, -2), len(self.experts)
        trust = self.router(rows).softmax(dim=-1)
        best, who = trust.topk(self.active, dim=-1)
        answer = torch.zeros_like(rows)
        for number, expert in enumerate(self.experts):
            row, place = (who == number).nonzero(as_tuple=True)
            if len(row):  # an expert works only for its own tokens
                answer = answer.index_add(0, row, best[row, place, None] * expert(rows[row]))
        self.share = torch.bincount(who.flatten(), minlength=count) / who.numel()
        self.uneven = count * (self.share * trust.mean(dim=0)).sum()  # 1 is perfect
        return answer.view_as(x)


def use_experts(model, experts=4, active=1):
    """Replace the thinking part of each block. Returns the new layers."""
    layers = []
    for block in model.blocks:
        old = block.think[0].weight
        block.think = ExpertLayer(old.shape[1], experts, active).to(old.device)
        layers.append(block.think)
    return layers


class NoiseExperts(nn.Module):
    """Two models: `early` for noisy examples, and `late` for nearly finished ones."""

    def __init__(self, model, border=0.5):
        super().__init__()
        self.early, self.late, self.border = model, copy.deepcopy(model), border

    def forward(self, x_t, t, *more):
        """`t` is [B]. `more` are other facts per example, such as labels, or `None`."""
        answer = torch.zeros_like(x_t)
        for part, mine in ((self.early, t < self.border), (self.late, t >= self.border)):
            if mine.any():
                rest = (None if one is None else one[mine] for one in more)
                answer = answer.index_put((mine,), part(x_t[mine], t[mine], *rest))
        return answer

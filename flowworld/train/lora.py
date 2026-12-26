# Generated from chapters/ch19_finetune/main.py. Edit that file instead.
"""Library code explained in chapter 19."""

import torch
from torch import nn


class LoRALayer(nn.Module):
    """A finished layer that never changes, plus two small tables that learn."""

    def __init__(self, layer, rank):
        super().__init__()
        self.layer = layer.requires_grad_(False)
        self.down = nn.Linear(layer.in_features, rank, bias=False).to(layer.weight.device)
        self.up = nn.Linear(rank, layer.out_features, bias=False).to(layer.weight.device)
        nn.init.zeros_(self.up.weight)  # start as "do nothing"

    def forward(self, x):
        return self.layer(x) + self.up(self.down(x))

    @torch.no_grad()
    def merge(self):
        """Put the small tables into the large one. Returns a normal layer."""
        self.layer.weight += self.up.weight @ self.down.weight
        return self.layer


def add_lora(model, rank=4):
    """Freeze the model, and give each layer in its blocks two small tables."""
    model.requires_grad_(False)
    for block in model.blocks:
        for parent in list(block.modules()):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, nn.Linear):
                    setattr(parent, name, LoRALayer(layer, rank))
    return model


def merge_lora(model):
    """Make a normal model again. It is as fast as before the tuning."""
    for parent in list(model.modules()):
        for name, layer in list(parent.named_children()):
            if isinstance(layer, LoRALayer):
                setattr(parent, name, layer.merge())
    return model


def small_file(model):
    """Only the weights that learned something. This is all you need to save or share."""
    return {name: weights.detach() for name, weights in model.named_parameters()
            if weights.requires_grad}  # fmt: skip

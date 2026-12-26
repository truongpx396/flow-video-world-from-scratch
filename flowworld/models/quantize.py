# Generated from chapters/ch20_ship/main.py. Edit that file instead.
"""Library code explained in chapter 20."""

import copy

import torch
import torch.nn.functional as F
from torch import nn

SENSITIVE = ("enter", "leave", "clock")  # few weights, but everything goes through them
GROUP = 16  # weights that share one scale


class SmallLinear(nn.Module):
    """A finished linear layer with 8 or 4 bits per weight. It cannot learn any more."""

    def __init__(self, layer, bits):
        super().__init__()
        self.bits, self.inputs = bits, layer.in_features
        rows = F.pad(layer.weight.detach().float(), (0, -layer.in_features % GROUP))
        groups = rows.unflatten(1, (-1, GROUP))  # [outputs, groups, 16]
        largest = 2 ** (bits - 1) - 1  # 127 or 7
        scale = groups.abs().amax(dim=2, keepdim=True).clamp(min=1e-6) / largest
        self.register_buffer("scale", scale.half())
        numbers = (groups / self.scale.float()).round().clamp(-largest, largest).to(torch.int8)
        if bits == 4:  # two small numbers share one byte
            first, second = (numbers + 8).to(torch.uint8).unflatten(2, (-1, 2)).unbind(dim=3)
            numbers = first + 16 * second
        self.register_buffer("numbers", numbers)
        self.register_buffer("bias", None if layer.bias is None else layer.bias.detach().clone())

    def weight(self):
        """The old weights, nearly."""
        numbers = self.numbers
        if self.bits == 4:
            pair = torch.stack([numbers % 16, numbers // 16], dim=3)
            numbers = pair.flatten(2).to(torch.int8) - 8
        return (numbers * self.scale.float()).flatten(1)[:, : self.inputs]

    def forward(self, x):
        return F.linear(x, self.weight().to(x.dtype), self.bias)


def shrink(model, bits=8, keep=SENSITIVE):
    """A copy of the model with small weights. The parts in `keep` stay as they are."""
    model = copy.deepcopy(model).requires_grad_(False)
    for path, parent in list(model.named_modules()):
        for name, layer in list(parent.named_children()):
            part = f"{path}.{name}".strip(".").split(".")[0]
            if isinstance(layer, nn.Linear) and part not in keep:
                setattr(parent, name, SmallLinear(layer, bits))
    return model


def megabytes(model):
    """The memory for everything that must be loaded."""
    parts = [*model.parameters(), *model.buffers()]
    return sum(part.numel() * part.element_size() for part in parts) / 1e6

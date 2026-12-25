# Generated from chapters/ch14_few_steps/main.py. Edit that file instead.
"""Library code explained in chapter 14."""

import torch
from torch import nn

from flowworld.flow.paths import mix, pick_times
from flowworld.models.actions import ActionDiT

SIZES = 4  # 1/8 or less, 1/4, 1/2, and 1


def number_of(jump):
    """0 for a tiny step of 1/8 or less, 1 for 1/4, 2 for 1/2, and 3 for the whole way."""
    return (8 * jump).clamp(min=1).log2().round().long()


def shortcut_loss(model, steady, data, share=0.25, times="uniform"):
    """Tiny steps learn from the data, and jumps from two half jumps of `steady`.

    `steady` is the slow average of the model (chapter 08). Its answers do not shake so much.
    """
    count, device, noise = len(data), data.device, torch.randn_like(data)
    half = 0.5 ** torch.randint(1, 4, (count,), device=device)  # 1/2, 1/4, or 1/8
    start = (torch.rand(count, device=device) / (2 * half)).floor() * 2 * half  # on the grid
    jumps = torch.arange(count, device=device) < share * count
    t = torch.where(jumps, start, pick_times(count, times, device))
    x_t, velocity = mix(data, noise, t)
    wide = (-1, *[1] * (data.dim() - 1))
    with torch.no_grad():
        first = steady(x_t, t, jump=half)
        second = steady(x_t + half.view(wide) * first, t + half, jump=half)
    goal = torch.where(jumps.view(wide), (first + second) / 2, velocity)
    answer = model(x_t, t, jump=torch.where(jumps, 2 * half, 0.0))
    return (answer - goal).square().mean()


def jump_draw(model, noise, steps=2):
    """Draw with a few large jumps. The model knows their size."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        x = x + model(x, t, jump=torch.full_like(t, 1 / steps)) / steps
    return x


class ShortcutDiT(ActionDiT):
    """The world model of chapter 12. It also knows how far it will jump."""

    def __init__(self, width=192, *size, **options):
        super().__init__(width, *size, **options)
        self.length, self.jump = nn.Embedding(SIZES, width), None
        nn.init.zeros_(self.length.weight)  # at first, all jumps are the same

    def forward(self, x_t, t, *past, jump=None, **options):
        self.jump = jump
        return super().forward(x_t, t, *past, **options)

    def describe(self, t, hints=None):
        """One list of numbers per frame: flow time, button, and the size of the jump."""
        jump = torch.zeros_like(t) if self.jump is None else self.jump
        return super().describe(t, hints) + self.length(number_of(jump))

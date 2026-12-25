# Generated from chapters/ch12_actions/main.py. Edit that file instead.
"""Library code explained in chapter 12."""

import torch
from torch import nn

from flowworld.flow.rollout import World
from flowworld.models.causal_dit import CausalDiT

UNKNOWN = 5  # nobody knows which button was pressed


def led_by(actions):
    """Which button made each frame? `actions` [B, T] were pressed while seeing each frame."""
    first = torch.full_like(actions[:, :1], UNKNOWN)
    return torch.cat([first, actions[:, :-1]], dim=1)


class ActionDiT(CausalDiT):
    """The causal video model of chapter 11, with a button for each frame."""

    def __init__(self, width=192, *size, buttons=5, **options):
        super().__init__(width, *size, **options)
        self.button = nn.Embedding(buttons + 1, width)  # the last one means "nobody knows"
        nn.init.normal_(self.button.weight, std=0.02)  # start small, next to the flow time

    def describe(self, t, hints=None):
        """One list of numbers per frame. `hints` [B, T] are the buttons that made the frames."""
        if hints is None:
            hints = torch.full(t.shape, UNKNOWN, device=t.device)
        return super().describe(t) + self.button(hints)


ACTIONS = ("none", "up", "down", "left", "right")


class Game:
    """A world that you can steer."""

    def __init__(self, model, start, steps=5):
        """`start` [1, 1, C, H, W] is the first picture."""
        self.world, self.start = World(model, steps), start
        self.world.read(start)

    def press(self, button):
        """Draw the next frame [1, 1, C, H, W] after a button such as "up"."""
        hints = torch.full((1, 1), ACTIONS.index(button), device=self.start.device)
        frame = self.world.draw(torch.randn_like(self.start[:, 0]), hints)
        self.world.read(frame, hints)
        return frame

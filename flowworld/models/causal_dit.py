# Generated from chapters/ch11_causal/main.py. Edit that file instead.
"""Library code explained in chapter 11."""

import torch
from torch import nn

from flowworld.models.attention import Attention, fast_attention
from flowworld.models.rope import turn, turn_angles
from flowworld.models.video_dit import VideoDiT


class Recent:
    """A rule: each frame may look at itself and at the frames just before it."""

    def __init__(self, window):
        self.window = window

    def __call__(self, now, then):
        """May frame number `now` look at frame number `then`?"""
        return (then <= now) & (now - then < self.window)


class Past:
    """What the time layers remember about finished frames."""

    def __init__(self):
        self.frames = 0  # how many frames we have read
        self.keep = False  # are we reading right now?
        self.notes = {}  # for each time layer: keys, values, and their frame numbers


def use_notes(layer, past, key, value, numbers):
    """Join old and new keys and values, and say who may look at whom. Reading adds notes."""
    now, then = numbers[:, None], numbers
    look = layer.rule(now, then) if past.keep else now == then  # noisy frames stay alone
    if layer in past.notes:
        old_key, old_value, old = past.notes[layer]
        if past.keep:  # throw away what is too old for the new frame
            near = layer.rule(numbers[0], old)
            old_key, old_value, old = old_key[..., near, :], old_value[..., near, :], old[near]
        look = torch.cat([layer.earlier(now, old), look], dim=1)
        key, value = torch.cat([old_key, key], dim=-2), torch.cat([old_value, value], dim=-2)
        then = torch.cat([old, numbers])
    if past.keep:
        past.notes[layer] = key, value, then
    return key, value, then, look


class CausalAttention(Attention):
    """Attention over time [.., T, D] that never looks into the future."""

    def __init__(self, width, heads, rule):
        super().__init__(width, heads)
        self.rule = rule

    def earlier(self, now, then):
        """Which notes may a frame look at?"""
        return self.rule(now, then) & (then < now)

    def forward(self, x, numbers, past=None):
        """`numbers` says which frame of the video each of the T frames is."""
        parts = self.ask(x).unflatten(-1, (3, self.heads, -1))
        query, key, value = parts.movedim(-3, 0).transpose(-3, -2)  # each [.., heads, T, D / heads]
        then, look = numbers, self.rule(numbers[:, None], numbers)
        if past is not None:
            key, value, then, look = use_notes(self, past, key, value, numbers)
        query, key = self.turn(query, numbers), self.turn(key, then)
        answer = fast_attention(query, key, value, look.to(x.device))
        return self.out(answer.transpose(-3, -2).flatten(-2))

    def turn(self, x, numbers):
        """Rotary positions (chapter 05). Only the distance between two frames matters."""
        return turn(x, turn_angles(numbers[:, None], x.shape[-1]).to(x.device))


class CausalDiT(VideoDiT):
    """The video model of chapter 05, but it makes one frame after the other."""

    def __init__(self, width=192, depth=6, heads=6, patch=4, window=16, size=32, channels=3,
                 rule=None, first_guess=-1.0):  # fmt: skip
        super().__init__(width, depth, heads, patch, window, size, time_positions=False,
                         channels=channels)  # fmt: skip
        self.moments = nn.Parameter(torch.zeros(1, 1, width), requires_grad=False)
        for block in self.blocks[1::2]:  # the time layers
            block.ask = CausalAttention(width, heads, rule or Recent(window))
        nn.init.constant_(self.leave.bias, first_guess)  # black pixels, as in chapter 10

    def forward(self, x_t, t, past=None, first=None, keep=False, hints=None):
        """`first` is the number of the first frame in `x_t` [B, T, C, H, W]. `t` is [B, T].

        `keep` reads finished frames into the past. `hints` are extra facts for each frame.
        """
        if first is None:
            first = past.frames if past else 0
        self.numbers, self.past = first + torch.arange(x_t.shape[1]), past
        if past:
            past.keep = keep
        answer = super().forward(x_t, t, hints)
        if past and keep:
            past.frames = first + x_t.shape[1]
        return answer

    def one_block(self, number, block, x, condition):
        if number % 2 == 0:  # space: nothing new
            return super().one_block(number, block, x, condition)
        x = x.transpose(1, 2)  # time: the block hands the last two things on to its attention
        return block(x, condition[:, None], self.numbers, self.past).transpose(1, 2)

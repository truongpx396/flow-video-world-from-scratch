"""A small adapter: the open model Wan 2.1 with the habits of this course.

With it, the losses, the samplers, and the add-on tables of the chapters work on a real model.
"""

import torch
from diffusers.models.transformers.transformer_wan import WanAttnProcessor
from torch import nn

JOINED = 4  # the autoencoder joins 4 video frames in one latent frame. The first stays alone


class OpenVideoModel(nn.Module):
    """Wan 2.1, but with clips [B, T, C, H, W], and with the flow time 1 for finished videos."""

    def __init__(self, wan):
        super().__init__()
        self.wan = wan

    def forward(self, x_t, t, words, hints=None):
        """`t` is [B] or [B, T]. `words` are [B, L, D]. `hints` [B, T, 4] are buttons."""
        patches = x_t.shape[-2] * x_t.shape[-1] // 4  # Wan joins 2 x 2 places into one token
        for block in self.wan.blocks:
            block.attn1.processor.patches = patches
        if hints is not None:
            self.wan.condition_embedder.time_embedder.press(hints, patches)
        noise = 1000 * (1 - t)  # Wan counts the noise, from 1000 down to 0
        if t.dim() == 2:
            noise = noise.repeat_interleave(patches, dim=1)  # one time for each token
        answer = self.wan(x_t.transpose(1, 2), noise, words, return_dict=False)[0]
        return -answer.transpose(1, 2)  # Wan's arrow points to the noise, ours to the data


class LookBack(WanAttnProcessor):
    """Wan's own attention, but no frame may look at a later one."""

    def __call__(self, attn, x, words=None, mask=None, turn=None):
        frame = torch.arange(x.shape[1], device=x.device) // self.patches
        return super().__call__(attn, x, words, frame[:, None] >= frame, turn)


class TimeAndButtons(nn.Module):
    """Adds the numbers of the buttons to the numbers of the flow time, as in chapter 12."""

    def __init__(self, time, buttons, width):
        super().__init__()
        self.time, self.buttons, self.pressed = time, buttons, None
        self.table = nn.Embedding(JOINED * buttons, width)  # own numbers for each of the 4 places
        nn.init.zeros_(self.table.weight)  # start as "do nothing"

    def press(self, hints, patches):
        place = self.buttons * torch.arange(JOINED, device=hints.device)
        self.pressed = self.table(hints + place).sum(2).repeat_interleave(patches, dim=1)

    def forward(self, x):
        numbers = self.time(x)
        return numbers if self.pressed is None else numbers + self.pressed


def make_world(model, buttons):
    """Turn the video model into a world model: it looks only back, and it listens to buttons."""
    for block in model.wan.blocks:
        block.attn1.set_processor(LookBack())
    parts = model.wan.condition_embedder
    old = parts.time_embedder
    width = model.wan.scale_shift_table.shape[-1]
    parts.time_embedder = TimeAndButtons(old, buttons, width).to(model.wan.device)
    return model


def by_latent(buttons):
    """Buttons of the video frames [F] as rows of 4, one for each latent frame [T, 4]."""
    if (len(buttons) - 1) % JOINED:
        raise ValueError("a clip needs 1, 5, 9, 13, ... frames")
    first = buttons.new_zeros(JOINED - 1)  # the first latent frame holds only one video frame
    return torch.cat([first, buttons]).view(-1, JOINED)


def times(steps, strength=3.0):
    """Flow times from 0 to 1 with small steps at the start, where the large forms are decided."""
    even = torch.linspace(0, 1, steps + 1)
    return (even / (even + strength * (1 - even))).tolist()


@torch.no_grad()
def draw(model, noise, words, no_words, steps=30, guidance=5.0):
    """Turn noise into a whole clip. The text pulls the clip away from "no words"."""
    x, grid = noise, times(steps)
    for now, then in zip(grid, grid[1:], strict=False):
        t = torch.full((len(x),), now, device=x.device)
        with_words, without = model(x, t, words), model(x, t, no_words)
        x = x + (then - now) * (without + guidance * (with_words - without))
    return x


@torch.no_grad()
def next_frame(model, clip, words, hints, noise, steps=20):
    """Add one latent frame to `clip`. `hints` [B, T + 1, 4] also hold the newest buttons.

    It reads the whole past in every step. This is simple but slow. Chapter 11 keeps notes instead.
    """
    grid, frame = times(steps), noise
    for now, then in zip(grid, grid[1:], strict=False):
        t = torch.ones(len(clip), clip.shape[1] + 1, device=clip.device)  # the past is finished
        t[:, -1] = now
        arrow = model(torch.cat([clip, frame], dim=1), t, words, hints)[:, -1:]
        frame = frame + (then - now) * arrow
    return torch.cat([clip, frame], dim=1)

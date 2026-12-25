# Generated from chapters/ch11_causal/main.py. Edit that file instead.
"""Library code explained in chapter 11."""

import torch

from flowworld.flow.paths import mix, pick_times
from flowworld.flow.samplers import generate
from flowworld.models.causal_dit import Past


def true_past_loss(model, clips, hints=None, times="logit-normal"):
    """The flow matching loss for the next frame, after the true frames before it."""
    past = Past()
    finished = torch.ones(clips.shape[:2], device=clips.device)  # flow time 1
    model(clips, finished, past, keep=True, hints=hints)
    return next_frame_loss(model, clips, past, hints, times)


def next_frame_loss(model, clips, past, hints=None, times="logit-normal"):
    """Draw all frames [B, T, C, H, W], each one after the notes that `past` has about it."""
    shape, frames = clips.shape[:2], clips.flatten(0, 1)  # treat each frame as one example
    t = pick_times(len(frames), times, clips.device)
    x_t, velocity = mix(frames, torch.randn_like(frames), t)
    answer = model(x_t.unflatten(0, shape), t.unflatten(0, shape), past, first=0, hints=hints)
    return (answer - velocity.unflatten(0, shape))[:, 1:].square().mean()


class World:
    """A video that goes on, one frame at a time."""

    def __init__(self, model, steps=4):
        self.model, self.steps, self.past = model, steps, Past()

    @torch.no_grad()
    def read(self, frames, hints=None):
        """Remember finished frames [B, T, C, H, W]."""
        finished = torch.ones(frames.shape[:2], device=frames.device)
        self.model(frames, finished, self.past, keep=True, hints=hints)

    @torch.no_grad()
    def draw(self, noise, hints=None):
        """Turn noise [B, C, H, W] into the next frame [B, 1, C, H, W]."""

        def velocity(x, t):
            return self.model(x[:, None], t[:, None], self.past, hints=hints)[:, 0]

        return generate(velocity, noise, self.steps)[:, None].clamp(-1, 1)


def roll_out(model, start, frames, steps=4, hints=None, noise=None, cached=True):
    """Continue `start` [B, P, C, H, W] one frame at a time, until there are `frames` frames.

    `cached=False` reads the whole past again for each frame. It is slow, and only for tests.
    """
    given, clip, world = start.shape[1], start, World(model, steps)
    if noise is None:
        noise = torch.randn(len(start), frames - given, *start.shape[2:], device=start.device)

    def part(first, last):
        return None if hints is None else hints[:, first:last]

    if cached:
        world.read(start, part(0, given))
    for number in range(given, frames):
        if not cached:
            world = World(model, steps)
            world.read(clip, part(0, number))
        new = world.draw(noise[:, number - given], part(number, number + 1))
        clip = torch.cat([clip, new], dim=1)
        if cached and number + 1 < frames:
            world.read(new, part(number, number + 1))
    return clip

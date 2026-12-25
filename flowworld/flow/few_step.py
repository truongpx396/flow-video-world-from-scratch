# Generated from chapters/ch14_few_steps/main.py. Edit that file instead.
"""Library code explained in chapter 14."""

import torch

from flowworld.flow.paths import mix
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import Past


def guess(model, x_t, t):
    """Go to the end in one step: the best guess for the clean data."""
    left = 1 - t.view(-1, *[1] * (x_t.dim() - 1))
    return x_t + left * model(x_t, t)


def quick_draw(model, noise, steps=2, stop=None):
    """Guess the clean data, add new noise, and guess again. `stop` ends after this many steps.

    In the training, only the last step gets gradients.
    """
    x, stop = noise, stop or steps
    for i in range(stop):
        t = torch.full((len(x),), i / steps, device=x.device)
        with torch.set_grad_enabled(torch.is_grad_enabled() and i + 1 == stop):
            clean = guess(model, x, t)
        if i + 1 < stop:
            x, _ = mix(clean, torch.randn_like(x), t + 1 / steps)
    return clean


def after(model, past_clip, hints=None):
    """Read a clip as the past. Returns a model that draws its frames 1, 2, ... all at once.

    Each frame sees only the past before it. For this model, each frame is one example.
    """
    past, shape = Past(), (len(past_clip), past_clip.shape[1] - 1)
    finished = torch.ones(past_clip.shape[:2], device=past_clip.device)  # flow time 1
    model(past_clip, finished, past, keep=True, hints=hints)
    later = None if hints is None else hints[:, 1:]

    def velocity(x_t, t, **more):
        x_t, t = x_t.unflatten(0, shape), t.unflatten(0, shape)
        more = {name: value.unflatten(0, shape) for name, value in more.items()}
        return model(x_t, t, past, first=1, hints=later, **more).flatten(0, 1)

    return velocity


class FastWorld(World):
    """The world of chapter 11, but it draws each frame with another method."""

    def __init__(self, model, steps=2, method=quick_draw):
        super().__init__(model, steps)
        self.method = method

    @torch.no_grad()
    def draw(self, noise, hints=None):
        """Turn noise [B, C, H, W] into the next frame [B, 1, C, H, W]."""

        def velocity(x, t, **more):
            more = {name: value[:, None] for name, value in more.items()}
            return self.model(x[:, None], t[:, None], self.past, hints=hints, **more)[:, 0]

        return self.method(velocity, noise, self.steps)[:, None].clamp(-1, 1)


def go_on(world, start, frames, hints=None):
    """Continue `start` [B, P, C, H, W] in a new world, until there are `frames` frames."""
    clip, given = start, start.shape[1]

    def part(first, last):
        return None if hints is None else hints[:, first:last]

    world.read(start, part(0, given))
    for number in range(given, frames):
        now = part(number, number + 1)
        new = world.draw(torch.randn_like(start[:, 0]), now)
        clip = torch.cat([clip, new], dim=1)
        if number + 1 < frames:
            world.read(new, now)
    return clip

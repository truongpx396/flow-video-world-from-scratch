# Generated from chapters/ch13_long_worlds/main.py. Edit that file instead.
"""Library code explained in chapter 13."""

import torch

from flowworld.flow.paths import mix
from flowworld.flow.rollout import World
from flowworld.models.causal_dit import Past
from flowworld.train.diffusion_forcing import early_times


@torch.no_grad()
def redraw(model, clips, hints=None, given=2, strength=0.6):
    """An imperfect copy of `clips` [B, T, C, H, W]. Each frame is drawn after its own past."""
    world, copy = World(model), [clips[:, :given]]
    world.read(copy[0], None if hints is None else hints[:, :given])
    t = early_times(clips.shape[:2], strength, device=clips.device)  # below 1: only a little noise
    for number in range(given, clips.shape[1]):
        frame, now = clips[:, number], t[:, number]
        hint = None if hints is None else hints[:, number : number + 1]
        x_t, _ = mix(frame, torch.randn_like(frame), now)
        velocity = model(x_t[:, None], now[:, None], world.past, hints=hint)[:, 0]
        finished = x_t + (1 - now)[:, None, None, None] * velocity  # one step to the end
        copy.append(finished[:, None].clamp(-1, 1))
        world.read(copy[-1], hint)
    return torch.cat(copy, dim=1)


def loss_after(model, past_clips, clips, hints=None, given=2, strength=3.0, times="logit-normal"):
    """Read `past_clips` as the past, and learn to draw the frames of `clips` after it."""
    past, finished = Past(), torch.ones(clips.shape[:2], device=clips.device)
    model(past_clips, finished, past, keep=True, hints=hints)
    t, frames = early_times(clips.shape[:2], strength, times, clips.device), clips.flatten(0, 1)
    x_t, velocity = mix(frames, torch.randn_like(frames), t.flatten())
    answer = model(x_t.view_as(clips), t, past, first=0, hints=hints)
    return (answer - velocity.view_as(clips))[:, given:].square().mean()


def own_past_loss(model, clips, hints=None, given=2, **options):
    """Self-rollout training: the model repairs the mistakes in its own past."""
    return loss_after(model, redraw(model, clips, hints, given), clips, hints, given, **options)

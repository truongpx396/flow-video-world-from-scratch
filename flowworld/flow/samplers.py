# Generated from chapters/ch03_points_to_pictures/main.py. Edit that file instead.
"""Library code explained in chapter 03."""

import torch


def euler_step(model, x, t, size):
    """Follow the arrow at this place. One question to the model."""
    return x + size * model(x, t)


def heun_step(model, x, t, size):
    """Try the step, look at the arrow there, and use the average. Two questions."""
    here = model(x, t)
    there = model(x + size * here, t + size)
    return x + size * (here + there) / 2


@torch.no_grad()
def generate(model, noise, steps=20, step=heun_step, watch=None):
    """Go from noise (t = 0) to data (t = 1). `watch` is called with every moment."""
    x = noise
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        last = i + 1 == steps  # a second look at t = 1 would ask what was never practiced
        x = (euler_step if last else step)(model, x, t, 1 / steps)
        if watch:
            watch(x)
    return x

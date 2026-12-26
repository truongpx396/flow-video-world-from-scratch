# Generated from chapters/ch14_few_steps/main.py. Edit that file instead.
"""Library code explained in chapter 14."""

import torch

from flowworld.flow.few_step import guess, quick_draw
from flowworld.flow.paths import flow_loss, mix


@torch.no_grad()
def push(fake, teacher, critic):
    """Where should these results of the student move? The teacher's guess minus the critic's."""
    t = 0.02 + 0.96 * torch.rand(len(fake), device=fake.device)  # neither only noise nor clean
    x_t, _ = mix(fake, torch.randn_like(fake), t)
    return guess(teacher, x_t, t) - guess(critic, x_t, t)


def distill_loss(student, teacher, critic, noise, steps=2):
    """One lesson for the student, and one for the critic. Both learn from the same results."""
    stop = int(torch.randint(1, steps + 1, ()))  # each step of the student gets its turn
    fake = quick_draw(student, noise, steps, stop)
    direction = push(fake, teacher, critic)
    return -(fake * direction).flatten(1).sum(1).mean() + flow_loss(critic, fake.detach())

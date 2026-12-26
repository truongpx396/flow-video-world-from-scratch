# Generated from chapters/ch21_capstone/main.py. Edit that file instead.
"""Library code explained in chapter 21."""

import torch

from flowworld.flow.few_step import quick_draw
from flowworld.flow.paths import mix, pick_times
from flowworld.models.causal_dit import Past
from flowworld.models.world_with_sound import cut, glue
from flowworld.train.distill import push

SOUND = 32  # numbers of sound at the end of each row


def after_both(model, frames, tones, hints):
    """Read clips and their sound as the past. Returns a model that draws all later frames at once.

    As in chapter 14, each frame is one example. A row holds the frame, and then its sound.
    """
    past, group = Past(), (len(frames), frames.shape[1] - 1)
    finished = torch.ones(frames.shape[:2], device=frames.device)
    model(frames, tones, finished, past, keep=True, hints=hints)

    def velocity(both, t):
        parts = [part.unflatten(0, group) for part in (*cut(both, frames.shape[2:]), t)]
        answer = model(*parts, past, first=1, hints=hints[:, 1:])
        return glue(*(part.flatten(0, 1) for part in answer))

    return velocity


def even(numbers):
    """The average for the picture, plus the average for the sound. So both count the same."""
    return numbers[:, :-SOUND].mean() + numbers[:, -SOUND:].mean()


def joint_distill_loss(student, teacher, critic, noise, steps=2, times="logit-normal"):
    """One lesson for the student and one for the critic, for picture and sound together."""
    stop = int(torch.randint(1, steps + 1, ()))  # each step of the student gets its turn
    fake = quick_draw(student, noise, steps, stop)
    lesson = -even(fake * push(fake, teacher, critic))
    t = pick_times(len(fake), times, fake.device)
    x_t, way = mix(fake.detach(), torch.randn_like(fake), t)
    return lesson + even((critic(x_t, t) - way).square())

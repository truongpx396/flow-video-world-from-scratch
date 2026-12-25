"""A fast student learns two clips by heart, after the slow model has learned them."""

import copy

import numpy as np
import pytest
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.few_step import FastWorld, after, go_on, quick_draw
from flowworld.flow.rollout import true_past_loss
from flowworld.train.distill import distill_loss
from flowworld.train.shortcut import ShortcutDiT, jump_draw, shortcut_loss
from flowworld.world.batches import to_model
from flowworld.world.clip import make_clip


def practice(weights, steps, loss_of, lr, betas=(0.9, 0.99)):
    optimizer = torch.optim.AdamW(weights, lr=lr, betas=betas)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        optimizer.zero_grad()
        loss_of().backward()
        optimizer.step()


@pytest.fixture(scope="module")
def lesson():
    """Two clips, and a slow model that knows them by heart."""
    world = WorldSettings(size=16, frames=5)
    clips = to_model(np.stack([make_clip(seed, [], world).frames for seed in (3, 8)]))
    torch.manual_seed(1)
    slow = ShortcutDiT(width=96, depth=4, heads=4, window=5, size=16)
    batch = clips.repeat(4, 1, 1, 1, 1)
    practice(slow.parameters(), 200, lambda: true_past_loss(slow, batch), 3e-3)
    slow.past = None  # forget the last lesson, so that we can copy the model
    return clips, batch, slow.requires_grad_(False)


def check(world, clips):
    """Each start leads to its own clip."""
    made = go_on(world, clips[:, :1], frames=5)
    miss = (made[:, None] - clips[None]).square().mean((2, 3, 4, 5))
    assert miss.argmin(1).tolist() == [0, 1] and miss.diagonal().max() < 0.05


def test_a_student_with_a_teacher(lesson):
    clips, batch, slow = lesson
    student, critic = (copy.deepcopy(slow).requires_grad_(True) for _ in range(2))
    for model in (student, critic):
        model.moments.requires_grad_(False)

    def loss():
        past = go_on(FastWorld(student, 1), batch[:, :1], 5)  # its own past
        views = [after(model, past) for model in (student, slow, critic)]
        return distill_loss(*views, torch.randn(32, 3, 16, 16), steps=1)

    weights = [x for x in (*student.parameters(), *critic.parameters()) if x.requires_grad]
    practice(weights, 60, loss, 1e-4, betas=(0.0, 0.99))
    check(FastWorld(student, 1, quick_draw), clips)


def test_a_shortcut_model(lesson):
    clips, batch, slow = lesson
    model = copy.deepcopy(slow).requires_grad_(True)
    model.moments.requires_grad_(False)

    def loss():
        view = after(model, batch)
        return shortcut_loss(view, view, batch[:, 1:].flatten(0, 1))

    practice([x for x in model.parameters() if x.requires_grad], 100, loss, 1e-3)
    check(FastWorld(model, 1, jump_draw), clips)

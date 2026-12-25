# %% [markdown]
# # Chapter 14: solutions

# %%
import copy
import math

import torch

from flowworld.flow.few_step import quick_draw
from flowworld.flow.paths import flow_loss
from flowworld.flow.samplers import generate
from flowworld.models.point_mlp import PointMLP
from flowworld.train.distill import distill_loss

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. Four Heun steps with 2 questions, one Euler step, and one question to remember: 8 + 1 + 1 = 10.
# 2. With 2 steps: 2 + 1 = 3. With 1 step: 1 + 1 = 2.
# 3. The slow world draws 12.5 frames per second. The fast ones are 3.3 and 5 times faster.

# %%
for name, questions in (("slow", 4 * 2 + 1 + 1), ("2 steps", 2 + 1), ("1 step", 1 + 1)):
    print(f"{name}: {questions} questions, {1000 / (8 * questions):.1f} frames per second")

# %% [markdown]
# The question that remembers the frame stays the same. So from 2 steps to 1 step, we save less than
# you may think. From a certain point on, fewer steps do not help much.
#
# ## Solution 2 (core)


# %%
def ring(count):
    """Some spots on a ring."""
    angles = torch.arange(count) / count * 2 * math.pi
    return 1.5 * torch.stack([angles.cos(), angles.sin()], dim=1)


def dots(spots, count):
    return spots[torch.randint(len(spots), (count,))] + 0.08 * torch.randn(count, 2)


def check(dots, spots):
    """The share of dots near a spot, and how many spots get at least 3% of all dots."""
    far, spot = torch.cdist(dots, spots).min(dim=1)
    shares = torch.bincount(spot[far < 0.35], minlength=len(spots)) / len(dots)
    return shares.sum().item(), (shares > 0.03).sum().item()


def train_slow(spots, steps=1200, lr=3e-3):
    model = PointMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 4 * (1 - step / steps))
        optimizer.zero_grad()
        flow_loss(model, dots(spots, 256)).backward()
        optimizer.step()
    return model.requires_grad_(False)


torch.manual_seed(0)
noise, slow = torch.randn(2000, 2), {}
for count in (1, 2, 3, 6):
    slow[count] = train_slow(ring(count))
    many, one = (
        check(generate(slow[count], noise, steps), ring(count))[0] > 0.8 for steps in (20, 1)
    )
    print(f"{count} spots: good with 20 steps: {many}, good with 1 step: {one}")

# %% [markdown]
# With one spot, the average of all good answers is this spot. So one step is enough. With more
# spots, the average lies between them.
#
# A rolling ball on an empty floor has only one next place. So you do not need a fast student. Simply
# take fewer steps. But this changes when something new appears, for example when a door opens.
#
# ## Solution 3 (stretch)


# %%
def train_student(critic_rate, steps=800, lr=1e-3):
    """The student of the page, with another learning rate for the critic."""
    student, critic = (copy.deepcopy(slow[6]).requires_grad_(True) for _ in range(2))
    groups = [{"params": student.parameters()}, {"params": critic.parameters()}]
    optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.0, 0.99))
    for step in range(steps):
        size = lr * min(1, (step + 1) / 30, 4 * (1 - step / steps))
        for group, share in zip(optimizer.param_groups, (1, critic_rate), strict=True):
            group["lr"] = size * share
        optimizer.zero_grad()
        distill_loss(student, slow[6], critic, torch.randn(256, 2), steps=1).backward()
        optimizer.step()
    return check(quick_draw(student.requires_grad_(False), noise, steps=1), ring(6))


for rate in (0, 0.01, 1):
    torch.manual_seed(1)
    good, spots = train_student(rate)
    print(f"critic rate {rate}: many good dots: {good > 0.5}, all spots: {spots == 6}")

# %% [markdown]
# With the rate 0, the critic stays a copy of the teacher. Both always give the same answer, so the
# push is zero. The student learns nothing, and its dots stay in the middle.
#
# The lazy critic is the dangerous case. Many dots are good, maybe more than before. But the student
# has given up at least one spot. The critic does not notice in time that some spots get too many
# dots. If you look only at the share of good dots, you will never find this mistake.

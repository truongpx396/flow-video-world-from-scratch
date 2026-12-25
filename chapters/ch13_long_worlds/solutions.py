# %% [markdown]
# # Chapter 13: solutions

# %%
import math

import torch

from flowworld.flow.rollout import roll_out, true_past_loss
from flowworld.models.causal_dit import CausalDiT, Past, Recent
from flowworld.models.memory import KeyFrames
from flowworld.train.self_rollout import loss_after

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. After 35 frames: 0.98 multiplied with itself 34 times is still 0.503.
# 2. The last 4 frames are 18, 19, 20, and 21. Of the older ones, 8, 12, and 16 can be divided by 4 and
#    are less than 16 frames old. Frame 4 is 17 frames old, so it is gone.

# %%
print("less than half after", math.ceil(math.log(0.5) / math.log(0.98)), "frames")
numbers = torch.arange(30)
print("frame 21 looks at", numbers[KeyFrames(4, 4, 16)(torch.tensor(21), numbers)].tolist())

# %% [markdown]
# ## Solution 2 (core)


# %%
@torch.no_grad()
def notes_after(rule, frames=60):
    """How many frames are in the notes after reading?"""
    model, past = CausalDiT(width=48, depth=2, heads=4, size=8, rule=rule), Past()
    for _ in range(frames):
        model(torch.randn(1, 1, 3, 8, 8), torch.ones(1, 1), past, keep=True)
    (numbers,) = {tuple(numbers.tolist()) for _, _, numbers in past.notes.values()}
    return len(numbers)


def never_returns(rule, frames=100):
    """Does the rule never ask for a frame that it has already thrown away?"""
    numbers = torch.arange(frames)
    look = rule(numbers[:, None], numbers)  # one row for each frame that looks
    gone = (~look & (numbers < numbers[:, None])).cummax(dim=0).values
    return not (look & gone).any().item()


print("notes:", notes_after(Recent(32)), "and", notes_after(KeyFrames(8, 4, 32)))
print("never asks again:", never_returns(Recent(32)), never_returns(KeyFrames(8, 4, 32)))
print("a bad rule:", never_returns(lambda now, then: (then <= now) & ((now - then) % 4 == 0)))

# %% [markdown]
# The bad rule looks at the frames that are 0, 4, 8, ... frames old. At frame 9, it does not want
# frame 4. So the notes of frame 4 are thrown away. But at frame 12, it wants them back. In the
# training, all frames are there, so nobody notices. In a rollout, the notes are gone.
#
# `KeyFrames` asks for the **number** of the frame, and not for its age. So a key frame stays a key
# frame.
#
# ## Solution 3 (stretch)


# %%
def pictures(angles, size=8):
    """The dot world of the page."""
    middle, line = (size - 1) / 2, torch.arange(size)
    across = line - (middle + 0.28 * size * angles.cos())[..., None]
    down = line - (middle + 0.28 * size * angles.sin())[..., None]
    far = down[..., :, None] ** 2 + across[..., None, :] ** 2
    return (2 * torch.exp(-far) - 1).unsqueeze(-3).expand(*angles.shape, 3, size, size)


def dots(count, frames):
    speed = (0.25 + 0.25 * torch.rand(count, 1)) * (2 * torch.randint(2, (count, 1)) - 1)
    return pictures(2 * math.pi * torch.rand(count, 1) + speed * torch.arange(frames))


def practice(model, steps, loss_of, lr):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        loss = loss_of(model, dots(16, 8))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def lost_at_the_end(model):
    """The share of lost pictures in the last 64 of 128 new frames."""
    torch.manual_seed(99)
    made, clean = roll_out(model, dots(24, 2), 130), pictures(torch.arange(96) / 96 * 2 * math.pi)
    distance = (made[:, -64:, None] - clean).square().mean((3, 4, 5)).amin(2)
    return (distance > 0.3 * (clean + 1).square().mean()).float().mean().item()


def faded_past_loss(model, clips):
    """Our own mistakes: each past picture has another brightness."""
    brightness = 0.6 + 0.6 * torch.rand(*clips.shape[:2], 1, 1, 1)
    return loss_after(model, (clips + 1) * brightness - 1, clips)


torch.manual_seed(0)
model = CausalDiT(width=64, depth=4, heads=4, window=8, size=8)
practice(model, 300, true_past_loss, lr=3e-3)
before = lost_at_the_end(model)
practice(model, 200, faded_past_loss, lr=2e-3)
after = lost_at_the_end(model)
print("fewer lost pictures:", after < before - 0.1, "- most are clean:", after < 0.2)

# %% [markdown]
# It works very well here, because we looked at the videos and knew the typical mistake. In real
# videos, there are thousands of different mistakes: hands with six fingers, doors that move, colors
# that change. Nobody can write them all down. With its own past, the model finds them by itself.

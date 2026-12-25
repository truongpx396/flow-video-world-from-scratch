# %% [markdown]
# # Chapter 12: solutions

# %%
from dataclasses import replace

import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, led_by
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.world.clip import MOVES, YOUR_SPEED, make_clip

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. Nobody knows, none, left, left, down. The last button belongs to a frame that is not there.
# 2. 0.2 / (0.2 + 4 · 0.8) = 0.06, then 0.5 / (0.5 + 4 · 0.5) = 0.2, and 0.8 / (0.8 + 4 · 0.2) = 0.5.

# %%
print("frames were made by", led_by(torch.tensor([[0, 3, 3, 2, 0]])).tolist()[0])
print("flow times:", [round(t / (t + 4 * (1 - t)), 2) for t in (0.2, 0.5, 0.8)])

# %% [markdown]
# ## Solution 2 (core)


# %%
def fit(steps, actions, late):
    """The share of steps that match the action from `late` frames earlier."""
    wanted = YOUR_SPEED * MOVES[actions[: len(steps) - late]]
    return (np.linalg.norm(steps[late:] - wanted, axis=-1) <= 0.8).mean()


def delay_of(clips):
    """By how many frames do these worlds answer late?"""
    shares = []
    for late in range(4):
        shares.append(
            np.mean([fit(np.diff(c.positions[:, -1], axis=0), c.actions, late) for c in clips])
        )
    return int(np.argmax(shares))


world = WorldSettings(features=["actions"])
clips = [make_clip(seed, world.features, world) for seed in range(20)]
shifted = [replace(clip, actions=np.append(clip.actions[1:], 0)) for clip in clips]
print("delay of real clips:", delay_of(clips), "- of shifted clips:", delay_of(shifted))

# %% [markdown]
# The steps near the edge match no delay at all. They make every share smaller, but not more for one
# delay than for the others. So the best delay stays the best.
#
# ## Solution 3 (stretch)


# %%
def piano(count, size, frames=6):
    """The piano from the page."""
    pressed = torch.randint(4, (count, frames))
    light = 2 * torch.nn.functional.one_hot(pressed, 4).float() - 1
    light = torch.cat([-torch.ones(count, 1, 4), light[:, :-1]], dim=1)
    keys = light.repeat_interleave(size // 4, dim=-1)[:, :, None, None]
    return keys.expand(-1, -1, 3, size, -1), pressed


def right_keys(size, strength, steps=200):
    """Train a small model, and return the share of right keys."""
    torch.manual_seed(0)
    model = ActionDiT(width=64, depth=2, heads=4, window=8, size=size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        clips, pressed = piano(16, size)
        loss = noisy_past_loss(model, clips, led_by(pressed), strength=strength)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    clips, pressed = piano(64, size)
    made = roll_out(model, clips[:, :1], clips.shape[1], hints=led_by(pressed))
    played = made.mean((2, 3)).unflatten(-1, (4, -1)).mean(-1)[:, 1:].argmax(-1)
    return (played == pressed[:, :-1]).float().mean().item()


shares = {(size, strength): right_keys(size, strength) for size in (8, 16) for strength in (1, 3)}
gains = {size: shares[size, 3] - shares[size, 1] for size in (8, 16)}
print("the larger strength helps the large picture more:", gains[16] > gains[8] + 0.2)

# %% [markdown]
# The large picture has four times as many pixels. All pixels of a key say the same thing, like people
# in a crowd who whisper the same word. So the model hears the answer earlier, through more noise. The
# moments in which it still needs the button become fewer. Real videos are much larger, so they need
# an even larger strength.

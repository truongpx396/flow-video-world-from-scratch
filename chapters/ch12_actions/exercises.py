# %% [markdown]
# # Chapter 12: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import numpy as np
import torch

from flowworld.models.actions import ActionDiT, led_by
from flowworld.train.diffusion_forcing import early_times, noisy_past_loss
from flowworld.world.clip import MOVES, YOUR_SPEED, make_clip

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper.
#
# 1. A player presses: none, left, left, down, none. Which button belongs to each of the 5 frames?
# 2. The strength is 4. What becomes of the flow times 0.2, 0.5, and 0.8?
#
# Then check the first answer with `led_by`.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Build a detector for late buttons. A clip of our world has `positions` [T, K, 2] and `actions` [T].
# The white ball is the last object. An action moves it by `YOUR_SPEED * MOVES[action]` pixels.
#
# 1. Write `fit(steps, actions, late)`. It returns the share of steps that match the action from
#    `late` frames earlier. Allow a mistake of 0.8 pixels.
# 2. Write `delay_of(clips)`. It returns the delay (0, 1, 2, or 3) that fits best.
# 3. Try it on 20 real clips. Then shift their actions by one frame, and try again.
#
# Near the edge of the picture, the ball cannot move freely. Why does the detector still work?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Is it true that larger pictures need more practice in the early moments? Use the piano from the
# page. Train a model with `width=64, depth=2` for 200 steps, for each of these cases:
#
# 1. pictures with 8 pixels per side, with the strengths 1 and 3,
# 2. pictures with 16 pixels per side, with the strengths 1 and 3.
#
# Which case needs the larger strength? Can you explain it with the crowd that whispers?

# %%
# Your code here.

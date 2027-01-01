# %% [markdown]
# # Chapter 00: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.cli.clip import draw_clips, first_model
from flowworld.flow.samplers import generate
from flowworld.world.batches import LABELS, grid, to_frames
from flowworld.world.scores import score_asked

# %% [markdown]
# ## Exercise 1 (easy)
#
# Do this in the terminal.
#
# 1. Make a white triangle with the seeds 1, 2, and 3.
# 2. Which one looks best? Which mistakes can you see, also in that one?
# 3. Make the best one again, and compare it with the first time.
#
# Hint: `uv run flowworld clip --help` lists all options.

# %% [markdown]
# ## Exercise 2 (core)
#
# How many steps are enough?
#
# 1. Make all 12 things in `LABELS` with 1, 2, 4, 10, and 20 steps. Always use the seed 0.
# 2. Score each group with `score_asked(clips, range(12))`, and print `shape` and `motion`.
# 3. From how many steps on do the scores hardly change?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# What does the model draw if you do not say what you want?
#
# 1. Make noise for 12 clips: `torch.randn(12, 16, 3, 32, 32)`.
# 2. Call `generate(model, noise, steps=10)` directly. Without `guided`, the model gets no label.
# 3. Look at the clips. Are they all the same? Are they clean?

# %%
# Your code here.

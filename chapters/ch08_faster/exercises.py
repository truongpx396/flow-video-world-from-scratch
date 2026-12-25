# %% [markdown]
# # Chapter 08: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import flow_loss
from flowworld.models.video_dit import VideoDiT
from flowworld.train.optimizers import equal_directions
from flowworld.train.speed import kept_megabytes, save_memory
from flowworld.world.batches import clip_batch

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. A training step takes 100 milliseconds: 70 for the model, 20 for making
# clips, and 10 for the optimizer.
#
# 1. The model becomes twice as fast. How long does a step take now?
# 2. Now making clips becomes free. How long does a step take?
# 3. How many times faster is the step than at the start?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# How does the kept memory grow with the depth of the model?
#
# 1. Build a `VideoDiT` with 2, 4, and 8 blocks. Use a width of 48.
# 2. Measure `kept_megabytes` for one `flow_loss`, without and with `save_memory`.
# 3. Which of the two grows faster with the depth?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# How well does Muon's formula work?
#
# 1. Make a random matrix with 64 × 64 numbers.
# 2. Use `torch.linalg.svdvals` to see how strong its directions are, before and after
#    `equal_directions`.
# 3. Try 1, 3, 5, and 10 rounds. How many directions have a strength between 0.6 and 1.3?

# %%
# Your code here.

# %% [markdown]
# # Chapter 02: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import matplotlib.pyplot as plt
import torch

from flowworld.flow.paths import flow_loss, mix, sample
from flowworld.models.point_mlp import PointMLP

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper first. The noise is -1, the data is 3, and `t` is 0.5.
#
# 1. Where is the point `x_t`?
# 2. What is the velocity?
# 3. Start at the noise and take 2 Euler steps with this velocity. Which places do you visit?
#
# Then check your answers with `mix` and `sample`.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Teach the model a new shape: the outline of a square, with corners at -1.5 and 1.5.
#
# 1. Write `square_points(count)`. It returns random dots on the outline, with shape [count, 2].
# 2. Train a `PointMLP` on them for 2,000 steps with `flow_loss`.
# 3. Turn 2,000 noise dots into a square, and draw the result.
#
# Hint: every dot on the outline has one coordinate at -1.5 or 1.5. The other one is free.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Which flow times are better for your square: `uniform` or `logit-normal`?
#
# 1. Write a score: the share of new dots that are closer than 0.1 to the outline.
# 2. Train with both choices, and with the seeds 0, 1, and 2. Change nothing else.
# 3. Write down the lowest and the highest score of each choice.
#
# Do the two ranges overlap? If they do, what can you honestly say?

# %%
# Your code here.

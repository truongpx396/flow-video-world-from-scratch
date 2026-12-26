# %% [markdown]
# # Chapter 19: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.models.dit import DiT
from flowworld.train.lora import add_lora
from flowworld.train.preference import follow_the_judge, pair_up, preference_loss

# %% [markdown]
# ## Exercise 1 (easy)
#
# 1. A table has 4,096 × 4,096 weights. How many weights do the small tables have with rank 16? How
#    many percent is this?
# 2. A pair has these errors. Better clip: 0.20 now, 0.20 before. Worse clip: 0.36 now, 0.30 before.
#    The strength is 100. Calculate the loss, and check it with `preference_loss`.
# 3. The error on the better clip did not change at all. Is the loss still below 0.693? Why is this a
#    risk?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# The page says: "If all triangles were red, the model would learn that triangles are red." Test it.
#
# 1. Copy `practice` and `error` from the page, and train a first model without triangles.
# 2. Tune it with 64 triangles of all colors, and a copy with 64 **red** triangles.
# 3. Compare the errors on triangles that are not red.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Build the smallest possible case of a fooled judge. A "clip" is only two numbers: its speed (from 0
# to 1), and its shaking (half of the speed, plus some noise).
#
# 1. Train a small network to make such pairs of numbers with flow matching.
# 2. Tune it for 10 rounds with `follow_the_judge`. The judge dislikes shaking (no
#    matter if it is positive or negative), the strength is 300, and the pairs are random. What happens to the speed?
# 3. Try two ways to protect the speed: fair pairs, and a judge that also likes speed.

# %%
# Your code here.

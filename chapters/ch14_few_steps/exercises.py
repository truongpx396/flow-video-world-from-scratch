# %% [markdown]
# # Chapter 14: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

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
# ## Exercise 1 (easy)
#
# Work this out on paper, or with a calculator. One question to the model takes 8 milliseconds.
#
# 1. The slow world draws a frame with 5 Heun steps. The last step is an Euler step. How many
#    questions does one frame need? Do not forget the one that remembers the finished frame.
# 2. The fast world takes 2 steps, or only 1. How many questions are this?
# 3. How many frames per second can each world draw? How many times faster are the fast ones?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# The page says: if there is only one good answer, one step is enough. Check it.
#
# 1. Train one slow model for each number of spots on the ring: 1, 2, 3, and 6.
# 2. Draw with 20 steps, and with 1 step. Which share of the dots is good?
# 3. Your ball rolls over an empty floor, and you have seen it for a second. Do you need a fast
#    student for this world?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# The critic must follow the student. What happens if it is too lazy?
#
# Train the student of the page three more times. In each training, the critic learns with another
# learning rate: 0, 1/100 of the usual one, and the usual one. Compare the share of good dots, and
# the number of spots.
#
# Tip: `torch.optim.AdamW` accepts a list of groups, each with its own `lr`.

# %%
# Your code here.

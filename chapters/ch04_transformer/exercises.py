# %% [markdown]
# # Chapter 04: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.core.estimate import seconds_per_step
from flowworld.models.attention import Attention, simple_attention
from flowworld.models.dit import DiT, to_patches

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work both out on paper first.
#
# 1. A color picture has 64 × 64 pixels, and a patch has 8 × 8 pixels. How many tokens are there,
#    and how many numbers does each token hold?
# 2. A query is 1. The keys are 0 and 0. The values are 6 and 12. What is the answer of attention?
#
# Then check your answers with `to_patches` and `simple_attention`.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Some models may only look back, never ahead: token 5 may look at the tokens 0 to 5, but not at 6.
# You will need this for world models in part III.
#
# 1. Make a mask of shape [N, N] that is True where looking is allowed.
# 2. Give it to `Attention`. Then change the last token, and check that all other answers stay
#    exactly the same.
#
# Hint: `torch.ones(3, 3).tril()` keeps only the lower left triangle of a table.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# What does the size of a patch cost?
#
# 1. Build a `DiT` with patches of 2, 4, and 8 pixels. How many tokens does each one have?
# 2. Measure the time of one answer for 8 pictures with `seconds_per_step`.
# 3. The table of fits grows with the square of the tokens. Does the time grow as fast?
# 4. What do you lose with large patches?

# %%
# Your code here.

# %% [markdown]
# # Chapter 20: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch
from torch import nn

from flowworld.flow.step_cache import StepCache
from flowworld.models.quantize import SmallLinear, megabytes

# %% [markdown]
# ## Exercise 1 (easy)
#
# An open video model has 14,000 million weights. Your graphics card has 24 GB, and you need 8 GB of
# them for the tokens.
#
# 1. How many GB do the weights need with 16, 8, and 4 bits? Count the scales, too: 1 bit per weight
#    for 8 and 4 bits.
# 2. Which format fits?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# One large weight spoils its whole group. Show it.
#
# 1. Make a layer with 256 inputs and 256 outputs. Multiply 1% of its weights by 10.
# 2. Shrink it to 4 bits, and measure the average mistake of the weights, compared with their average
#    size.
# 3. Now use one scale for each whole row of 256 weights. Tip: write your own small function, with the
#    size of a group as an argument. Also try 8, 16, and 64.
# 4. How many bits per weight does each choice need?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Our step cache reuses the last result without any change. But we know more: the last **two** full
# steps show a direction. So continue the line.
#
# 1. Copy the training from section 1 of the page.
# 2. Write a class `LineCache(StepCache)`. It remembers the time and the `rest` of the last two full
#    steps. When it reuses, it first moves `rest` further along the line between them.
# 3. Compare three ways that need the same number of full steps: `StepCache`, `LineCache`, and simply
#    fewer steps. Which one comes closest to the original videos?

# %%
# Your code here.

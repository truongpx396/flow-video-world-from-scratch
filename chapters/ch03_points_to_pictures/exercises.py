# %% [markdown]
# # Chapter 03: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.flow.guidance import guided
from flowworld.flow.samplers import euler_step, generate, heun_step

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work both out on paper first.
#
# 1. The row is `1 3 5`, and the window is `0.5 0.5`. What comes out? What does this window do?
# 2. Without a label, the arrow is 1. With the label, it is 3. What is it with a guidance of 3?
#
# Then check your answers with `torch.nn.functional.conv1d` and `guided`.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# There is another careful step, the **midpoint step**. It walks only half of the way, looks at the
# arrow there, and uses this arrow for the whole step.
#
# 1. Write `midpoint_step(model, x, t, size)` with the same inputs as `heun_step`.
# 2. Check it with the example of the chapter: the arrow is as long as the number itself, we start
#    at 1, and the size is 1. Calculate the answer by hand first.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# How fast do Euler and Heun improve with more steps? For this we need a case with a known answer.
#
# If the data is a round cloud with a spread of 0.3, then noise `x` must end exactly at `0.3 * x`.
# The perfect arrow for this case is
# `x * (t * 0.09 - (1 - t)) / ((1 - t) ** 2 + t ** 2 * 0.09)`.
#
# 1. Measure the largest error of both methods with 5, 10, 20, and 40 steps.
# 2. Compare them with the same number of questions to the model, not with the same number of steps.
# 3. What happens to the error when you double the steps?

# %%
# Your code here.

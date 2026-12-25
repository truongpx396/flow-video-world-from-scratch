# %% [markdown]
# # Chapter 01: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper first. The weight is 2, `x` is 3, and the right answer is 9.
#
# 1. What is the guess, and what is the loss?
# 2. What is the gradient? Use the rule from section 3.
# 3. The learning rate is 0.05. What is the new weight?
#
# Then check your answers with PyTorch.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Teach a network another picture: a red ball on black.
#
# 1. Make a picture with shape [32, 32, 3]. Pixels closer than 0.5 to the center are red.
# 2. Write the four steps of the training loop yourself, without looking at the chapter.
# 3. Show the goal and the result side by side.
#
# Hint: `torch.linspace(-1, 1, 32)` gives the places of one row.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Which learning rate is best for your red ball: 0.0005, 0.005, or 0.5?
#
# 1. Train with each one for 300 steps, and with the seeds 0, 1, and 2.
# 2. Write down the lowest and the highest final loss of each learning rate.
# 3. Which one is too low, and which one is too high? How do you see the difference?

# %%
# Your code here.

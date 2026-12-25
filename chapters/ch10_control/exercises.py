# %% [markdown]
# # Chapter 10: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.models.conditioning import PromptDiT, make_clips, prompt_loss
from flowworld.models.text import read_words

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. For one number of a clip, the model answers 0.2 without a prompt, and 0.5
# with the prompt "a red ball".
#
# 1. What is the final answer with a guidance of 1, 2, and 5?
# 2. What is it with a guidance of 0? What does that mean?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Compare the three ways to feed in the words.
#
# 1. Build a `PromptDiT` with each way, a width of 96, 4 blocks, and 4 frames. Count the weights.
# 2. Measure the time of 5 training steps with `prompt_loss` and random clips.
# 3. Which way needs the most weights? Which one is the fastest?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Our model can continue from the first frame. Could it also end with a given picture?
#
# 1. Write `end_with(model, noise, picture)`. It is like `make_clips`, but the **last** frame is
#    finished.
# 2. The model must practice this. Write a loss in which the first or the last frame is finished.
# 3. Let a small model learn one clip by heart, and check that the last frame is kept.

# %%
# Your code here.

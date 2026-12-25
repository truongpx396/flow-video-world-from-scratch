# %% [markdown]
# # Chapter 11: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.flow.rollout import roll_out, true_past_loss
from flowworld.models.causal_dit import CausalDiT, Recent

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. A model has a window of 4 frames. We make a video with 10 frames, starting
# from one picture.
#
# 1. At which frames does frame 9 look?
# 2. How many frames does the model read in total, with notes and without notes? Without notes, it
#    reads the whole past again for each new frame.
#
# Then check your answer to the first question with `Recent`.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Write your own test for the future. Do not copy ours.
#
# 1. Write `earliest_change(model, clip, number)`. It changes one frame of a clip, and returns the
#    number of the first answer that changes.
# 2. Try it with a `CausalDiT`, and with the `VideoDiT` of chapter 05. What do you expect?
#
# A new model answers "black" to everything, because its last layer starts at 0. So fill all layers
# that are 0 with small random numbers first.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Some models keep the very first frames in their notes forever, and throw away the ones in the
# middle. So they never forget how the video started.
#
# 1. Write a rule `KeepFirst(window, first)`. A frame may look at the last `window` frames, and
#    always at the first `first` frames.
# 2. Build a `CausalDiT` with this rule, and make a video with 12 frames.
# 3. Which frame numbers are in the notes after reading 12 frames one by one, with a window of 4 and
#    2 first frames?

# %%
# Your code here.

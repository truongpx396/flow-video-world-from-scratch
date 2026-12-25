# %% [markdown]
# # Chapter 06: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import numpy as np
import torch

from flowworld.train.evaluate import by_luck, feature_distance
from flowworld.world.clip import make_clip
from flowworld.world.scores import look_at, score

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work both out on paper first.
#
# 1. The features of the real clips are 2, 4, and 6. Those of your model are -1, 1, and 3. What is
#    the distance? Hint: look at the averages and at the spreads.
# 2. Your model wins 4 of 4 blind comparisons. How often does this happen by luck?
#
# Then check your answers with `feature_distance` and `by_luck`.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Write a new known-answer score: `same_color(frames)`. It returns the share of frames in which the
# object has the same color as in the first frame.
#
# 1. `look_at(frames)["color"]` gives the number of the color in each frame.
# 2. Test your score on a real clip first. It must return 1.
# 3. Then break the clip: make the object red in the first half and blue in the second half. What
#    should your score return?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Play a clip backward, and score it.
#
# 1. Which score notices it?
# 2. Is that a bug in the scores? Think about our world: what is different when time runs backward?
# 3. Find an example from the real world where a score should notice it.

# %%
# Your code here.

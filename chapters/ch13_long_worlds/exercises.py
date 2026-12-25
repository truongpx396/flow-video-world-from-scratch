# %% [markdown]
# # Chapter 13: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.models.causal_dit import CausalDiT, Past, Recent
from flowworld.models.memory import KeyFrames
from flowworld.train.self_rollout import loss_after, own_past_loss

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper, or with a calculator.
#
# 1. Each new frame keeps 98% of the quality. After how many frames is less than half of it left?
# 2. The rule is `KeyFrames(recent=4, every=4, reach=16)`. At which frames does frame 21 look?
#
# Then check the second answer with the rule.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# How much does a memory cost? And can the model really throw old notes away?
#
# 1. A model reads 60 frames, one by one. Look into `past.notes` after each frame. How many frames
#    are in the notes at the end, for `Recent(32)` and for `KeyFrames(8, 4, 32)`?
# 2. A rule must never ask for a frame that it has already thrown away. Write `never_returns(rule)`.
#    It checks this for all frames from 0 to 99.
# 3. Invent a rule that breaks this. What would go wrong?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Do we need the model to make its own mistakes? Maybe we can make mistakes for it.
#
# In the dot world of the page, the dots often fade away. So give each past picture another random
# brightness, between 0.6 and 1.2 times the real one. Ask for the real frames, as always. You can use
# `loss_after` for this.
#
# 1. Train the base from section 1 for 200 steps with your loss.
# 2. How many pictures are lost at the end of a long video, before and after?
# 3. Why do large models not simply do this?

# %%
# Your code here.

# %% [markdown]
# # Chapter 05: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.models.attention import Attention
from flowworld.models.conv_net import waves
from flowworld.models.rope import turn, turn_angles

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. A clip has 8 frames with 64 × 64 pixels, and a patch has 8 × 8 pixels.
#
# 1. How many tokens does the clip have?
# 2. How many pairs does full attention compare?
# 3. How many pairs does split attention compare?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Many large models join several frames into one token. Build it.
#
# 1. Write `to_blocks(clips, frames, patch)`. It cuts clips [B, T, C, H, W] into tokens
#    [B, N, C * frames * patch * patch].
# 2. Write `from_blocks`, which puts them back together.
# 3. Test the way there and back with a clip of 16 frames, 2 frames per block, and patches of 4.
#
# Hint: `to_patches` in chapter 04 does the same for height and width. Now there is one more pair.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Turned arrows feel only distances. Fixed patterns feel the place. Show the difference.
#
# 1. Make one row of 6 random tokens. Run `Attention` with arrows turned for the frames 0 to 5, and
#    again for the frames 3 to 8. Is the answer the same?
# 2. Do it again, but now add `waves(frame / 16, 32)` to the tokens instead of turning arrows.
# 3. When is it good that a model does not notice such a shift? When is it bad?

# %%
# Your code here.

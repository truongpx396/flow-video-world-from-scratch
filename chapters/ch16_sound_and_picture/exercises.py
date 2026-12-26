# %% [markdown]
# # Chapter 16: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import numpy as np
import torch

from flowworld.models.joint_dit import JointDiT, joint_loss, make_both
from flowworld.models.text import read_words

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. A film has 24 frames per second. Its sound has 75 tokens per second.
#
# 1. At which second does frame 36 come?
# 2. Which sound token contains this moment?
# 3. Somebody counts positions in steps. Which frame would this sound token look at, and how many
#    seconds away is it?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Write the timing error yourself, as in the example of the page.
#
# 1. `timing_error(seen, heard)` gets two lists of seconds. The closest pair of impact and tone
#    belongs together. Then comes the closest pair of the others, and so on.
# 2. Whatever stays alone counts as 500 ms. Return the average over all impacts and all tones.
# 3. Test it with the example of the page: impacts at 0.30 and 0.80, and tones at 0.32, 0.75, and
#    1.20. The answer is 128.
# 4. A lazy model plays a tone every 0.05 seconds. The clip lasts 1.6 seconds, with impacts at 0.33
#    and 0.81. What is its error? And how far is the closest tone from each impact?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Do we need links in both directions? Take the flash and the beep from the page.
#
# 1. Copy `flash_and_beep`, `in_time`, and `practice` from the page.
# 2. Freeze only the links `hear`. Now the sound sees the picture, but the picture hears nothing.
#    Train.
# 3. Then freeze only the links `see`, and train again. Which direction works?
# 4. Can you explain the difference? Hint: a flash has 192 numbers, and a beep has 8. Both get the
#    same noise. Which one can you recognize first?

# %%
# Your code here.

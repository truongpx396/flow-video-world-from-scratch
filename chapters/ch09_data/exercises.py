# %% [markdown]
# # Chapter 09: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import numpy as np

from flowworld.data.clean import changes, difference, find_cuts, fingerprint
from flowworld.world.clip import make_clip

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. A video has 60 frames per second and lasts 4 seconds. We read it with 10
# frames per second. There is a cut after 1.5 seconds, and a clip needs 16 frames.
#
# 1. How many frames do we read?
# 2. How many frames does each of the two parts have?
# 3. How many clips do we get, and how many frames are left over?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Our rule for cuts misses fades, where one part slowly turns into the next.
#
# 1. Make two clips with 20 frames. Mix them: frames 0 to 7 come from the first clip, frames 12 to 19
#    from the second, and in between, the first one fades out while the second one fades in.
# 2. Check that `find_cuts` finds nothing.
# 3. Write `find_change(frames, apart=6)`. It compares frames that are `apart` frames away from each
#    other, and tells whether two such frames have nearly nothing in common.
#
# Hint: a slow object also moves a little in 6 frames. Compare colors, not places.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Somebody uploads the same video again, but without the first 3 frames.
#
# 1. Show that the fingerprints of the two versions are different.
# 2. Write `is_shifted_copy(a, b, most=5)`, which tries several shifts.
# 3. What does this cost if you have a million clips?

# %%
# Your code here.

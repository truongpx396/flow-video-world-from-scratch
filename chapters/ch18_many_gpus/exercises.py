# %% [markdown]
# # Chapter 18: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell. If you run it as a
# script, put each call of `together` below a line `if __name__ == "__main__":`. Otherwise, each
# new worker would run the script again, and start more workers.

# %%
import torch

from flowworld.models.dit import DiT
from flowworld.train.multi_gpu import average, together

# %% [markdown]
# ## Exercise 1 (easy)
#
# A model has 1,000 million weights. Its gradients have 2 bytes each. One card calculates a step in
# 1,000 ms. The connection moves 50,000 MB per second, and we count one trip.
#
# 1. How long do the workers talk in each step?
# 2. How large is the scaling efficiency for 2, 4, and 8 cards that share the same batch?
# 3. And if each card gets the full batch, so that it calculates for 1,000 ms?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Our rule says: all parts must have the same size. What if they do not?
#
# 1. Four pictures want to change a weight by 2, 4, 6, and 8. Worker 0 gets three of them (2, 4, 6),
#    and worker 1 gets one (8). What does the simple average of the workers say?
# 2. Find a way to get the right answer, 5. Use `together(average, [..])` twice. Tip: let the workers
#    first agree on a sum, and then on a count.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# An optimizer needs memory, too. AdamW stores two more numbers for each weight. FSDP and similar
# methods split them between the workers.
#
# 1. Take a small `DiT`, and put all gradients into one long list. Cut it into two halves.
# 2. Give each half its own AdamW, which knows only this half of the weights. Make 3 steps.
# 3. Show that the weights are the same as with one AdamW for everything. You can do this in one
#    program, without `together`.
# 4. How many numbers does each half store?

# %%
# Your code here.

# %% [markdown]
# # Chapter 17: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.core.budget import GPUS, Clips, hours_for, make_plan
from flowworld.models.moe import ExpertLayer

# %% [markdown]
# ## Exercise 1 (easy)
#
# You have 24 hours on an RTX 4090.
#
# 1. Make a plan with `make_plan(24, GPUS["rtx4090"])`. How many million weights does it suggest?
# 2. Now your clips have 4 times as many tokens per frame: `Clips(patches=256)`. What changes?
# 3. You measure that the card reaches only half of the speed that we assumed (`share=0.15`). How
#    many million weights are left?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# How large may the balancing loss be? Take this toy: tokens come from 4 groups, and each group
# needs another answer. One expert per group would be perfect.
#
# 1. Make 512 tokens: `group = torch.randint(4, (512,))`, and `x = centers[group]` plus a little
#    noise. `centers` is a random table [4, 16]. The goal is `targets[group]`, another random table.
# 2. Now change the groups: group 0 gets 70% of all tokens.
# 3. Train one `ExpertLayer(16, experts=4)` with balancing 0, 0.01, and 100. Print the shares and the
#    error for each of them.
# 4. Is an equal share always the best goal?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Find the best size for a fixed budget, with small experiments.
#
# 1. Copy `small_model`, `practice`, and `error` from the page.
# 2. Take three widths: 16, 48, and 128. Give all of them the same amount of work. The work of a
#    step grows roughly with width². So width 128 gets 30 steps, width 48 gets 30 × (128 / 48)² =
#    213, and width 16 gets 1,920.
# 3. Which width has the lowest error? Why do the small and the large one lose?

# %%
# Your code here.

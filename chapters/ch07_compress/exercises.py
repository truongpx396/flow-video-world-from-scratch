# %% [markdown]
# # Chapter 07: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.models.frame_autoencoder import FrameAutoencoder
from flowworld.world.batches import caption_batch

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. An autoencoder joins 16 × 16 pixels and 4 frames, and it uses 48 numbers
# per place. The first frame stays alone. A clip has 81 frames with 704 × 1,280 pixels and 3 colors.
#
# 1. How many numbers does the clip have?
# 2. How many numbers does its latent have?
# 3. How many times smaller is the latent?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Our autoencoder should be better than the simplest way to shrink a frame.
#
# 1. Write `average_only(frames)`. It replaces each square of 4 × 4 pixels with its average color,
#    and repeats it 16 times. That keeps 3 numbers per place.
# 2. Measure the average squared difference to the original frames.
# 3. Train a small `FrameAutoencoder` for 400 steps, as on the page, and compare.
#
# Hint: `torch.nn.functional.avg_pool2d` takes the average, and `repeat_interleave` repeats.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Why did we add noise to the latent during training? Find out.
#
# 1. Train two small autoencoders for 400 steps: one with `noise=0.05`, and one with `noise=0`.
#    You need your own training loop with `rebuild_loss`.
# 2. Shrink some frames, bring the latents to a normal range, and add noise with a spread of 0.3.
#    This stands for the mistakes of a video model.
# 3. Decode both. Which one suffers more? Try other values for the noise in training.

# %%
# Your code here.

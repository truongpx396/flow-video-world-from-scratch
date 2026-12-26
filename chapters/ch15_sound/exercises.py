# %% [markdown]
# # Chapter 15: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import numpy as np
import torch

from flowworld.models.sound_autoencoder import SoundAutoencoder, train_sound_autoencoder
from flowworld.world.batches import tone_batch
from flowworld.world.render import SHAPES
from flowworld.world.sound import score_tones

# %% [markdown]
# ## Exercise 1 (easy)
#
# Work this out on paper. A codec for music uses 48,000 numbers per second. Its layers take steps
# of 2, 4, 8, and 10 numbers. Each token has 32 values.
#
# 1. How many numbers become one token?
# 2. How many tokens does one second need?
# 3. How many times fewer numbers are there than before?
# 4. A video has 24 frames per second. How many tokens belong to one frame, on average?
#
# Then write a few lines that calculate the same.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Find a pitch without a spectrogram. Count how often the waveform goes from below 0 to above 0.
# Each vibration does this once.
#
# 1. Write `count_pitch(sound, rate)`. It returns the vibrations per second.
# 2. Test it with sine waves of 200, 440, and 880 hertz.
# 3. Add a little noise with a spread of 0.3. What happens to your answer, and why?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Is `Snake` really worth it? Find out.
#
# 1. Make a `SoundAutoencoder` and replace each `Snake` with `torch.nn.SiLU()`.
# 2. Train both kinds for 150 steps, with the seeds 0, 1 and 2. This takes about a minute.
# 3. Compare `clean` from `score_tones` for the rebuilt sounds. Look at each seed, and at the average.
#
# Hint: `model.shrink` and `model.rebuild` are lists of layers. You can assign to `model.shrink[1]`.

# %%
# Your code here.

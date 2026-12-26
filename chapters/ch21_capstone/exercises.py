# %% [markdown]
# # Chapter 21: exercises
#
# Try each one before you open `solutions.py`. Run this file cell by cell, or as a script.

# %%
import torch

from flowworld.models.world_with_sound import LoudWorld, WorldWithSound, both_loss, go_on_loud

# %% [markdown]
# ## Exercise 1 (easy)
#
# A friend shows you two report cards of the laptop tier.
#
# | | Card A | Card B |
# |---|---|---|
# | `action` | 0.95 | 0.97 |
# | `sync_ms` | 90 | 140 |
# | `sync_ms` with the sound of another clip | 95 | 380 |
# | frames per second | 24 | 7 |
#
# 1. Which world has learned that sound belongs to the picture?
# 2. Which one can you play in real time? The world needs 10 frames per second.
# 3. A frame takes 1 / 24 of a second in world A. At 10 frames per second, how long do you wait
#    after a key, on average? First comes half a frame of waiting, and then the time of the model.
#
# Write a few lines that calculate the answers.

# %%
# Your code here.

# %% [markdown]
# ## Exercise 2 (core)
#
# Show that the shift of the sound matters. Take a lamp that you can hear.
#
# 1. Copy `lamp` from the page. Make a second version in which each frame gets the sound of the
#    step **after** it: `tones.roll(-1, dims=1)`, with silence for the last frame.
# 2. Train one small model on each version for 300 steps, as in `practice` on the page.
# 3. Press random buttons in 300 games, and draw with 8 careful steps, as on the page. Look only at
#    the frames that should have a beep. In how many of them do you hear one?
# 4. Explain the result of the second model. What could it know, and what not?

# %%
# Your code here.

# %% [markdown]
# ## Exercise 3 (stretch)
#
# Write your own small stage runner.
#
# 1. A stage is a name, a function, and the name of the stage before it. The function gets the
#    result of the stage before, and returns a text.
# 2. Keep a dictionary with the result of each stage, and with the fingerprint of what it was made
#    from. Python's `hashlib.sha256(text.encode()).hexdigest()` makes a fingerprint of a text.
# 3. `run()` skips every stage that is still valid. Print which stages really work.
# 4. Test three things: a second start does nothing. After you change the result of the first stage
#    by hand, all stages after it run again. What happens if a stage runs again, but its result is
#    the same as before?

# %%
# Your code here.

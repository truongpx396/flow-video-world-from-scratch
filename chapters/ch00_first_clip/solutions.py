# %% [markdown]
# # Chapter 00: solutions

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch

from flowworld.cli.clip import draw_clips, first_model
from flowworld.flow.samplers import generate
from flowworld.world.batches import LABELS, grid, to_frames
from flowworld.world.scores import score_asked

model = first_model()

# %% [markdown]
# ## Solution 1 (easy)
#
# ```bash
# uv run flowworld clip white triangle --seed 1
# uv run flowworld clip white triangle --seed 2
# uv run flowworld clip white triangle --seed 3
# ```
#
# With the seeds 1 and 3, the triangle shrinks to almost nothing and goes on at another place. With
# the seed 2, it keeps its size and never jumps, so this clip looks best. But look again: it flies
# in a curve. Real objects in this world fly straight, until they hit a wall. Mistakes in the motion
# are easy to miss, and that is why we also measure it. The same seed always gives the same clip.

# %%
triangles = np.stack([draw_clips(model, ["white triangle"], seed=seed)[0] for seed in (1, 2, 3)])
plt.figure(figsize=(12, 3))
plt.imshow(np.concatenate([grid(clip, columns=16) for clip in triangles]))
plt.axis("off")
plt.show()

# %% [markdown]
# ## Solution 2 (core)
#
# Everything stays the same, except for the number of steps.

# %%
scores = {}
for steps in (1, 2, 4, 10, 20):
    clips = draw_clips(model, LABELS, steps=steps, seed=0)
    scores[steps] = score_asked(clips, range(len(LABELS)))
    print(
        f"{steps:2} steps: shape {scores[steps]['shape']:.2f}, motion {scores[steps]['motion']:.2f}"
    )

# %% [markdown]
# With 1 or 2 steps there is hardly any object. With 4 steps, many shapes are right. From 10 steps
# on, the scores hardly change, so 20 steps only cost twice the time. The motion stays far below 1
# however many steps we take. That mistake is in the model itself: it needs more training.
#
# ## Solution 3 (stretch)
#
# Without a label, the model chooses by itself.

# %%
noise = torch.randn(12, 16, 3, 32, 32, generator=torch.Generator().manual_seed(0))
free = to_frames(generate(model, noise, steps=10))
plt.figure(figsize=(8, 2))
plt.imshow(grid(free[:, 8], columns=12))
plt.axis("off")
plt.show()

# %% [markdown]
# The clips show different shapes and colors, because the noise now decides everything. Many edges
# look torn, and a few objects are only specks. So the label does two jobs: it says what to draw,
# and it makes the drawing cleaner. Chapter 03 uses this effect and makes it stronger.

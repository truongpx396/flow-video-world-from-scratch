# %% [markdown]
# # Chapter 08: solutions

# %%
from functools import partial

import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import flow_loss
from flowworld.models.video_dit import VideoDiT
from flowworld.train.optimizers import equal_directions
from flowworld.train.speed import kept_megabytes, save_memory
from flowworld.world.batches import clip_batch

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. 35 + 20 + 10 = 65 milliseconds.
# 2. 35 + 0 + 10 = 45 milliseconds.
# 3. 100 / 45 = 2.2 times faster.

# %%
first = 70 / 2 + 20 + 10
second = 70 / 2 + 0 + 10
print(f"{first:.0f}, then {second:.0f} milliseconds: {100 / second:.1f} times faster")

# %% [markdown]
# ## Solution 2 (core)

# %%
torch.manual_seed(0)
clips = clip_batch(2, WorldSettings(frames=8))[0]
kept = {"normal": [], "saving": []}
for depth in (2, 4, 8):
    model = VideoDiT(width=48, depth=depth, heads=2, frames=8)
    kept["normal"].append(kept_megabytes(model, partial(flow_loss, model, clips)))
    save_memory(model)
    kept["saving"].append(kept_megabytes(model, partial(flow_loss, model, clips)))
for name, sizes in kept.items():
    print(f"{name}: " + ", ".join(f"{size:.1f}" for size in sizes), "MB")
growth = {name: sizes[-1] - sizes[0] for name, sizes in kept.items()}
print("the normal model grows much faster:", growth["normal"] > 10 * growth["saving"])

# %% [markdown]
# Without saving, every block adds all its intermediate results. With saving, a block adds only
# its input. So the difference gets larger with every block.
#
# ## Solution 3 (stretch)

# %%
torch.manual_seed(0)
matrix = torch.randn(64, 64)


def near_one(rounds):
    """How many of the 64 directions have a strength near 1?"""
    strength = torch.linalg.svdvals(equal_directions(matrix, rounds))
    return int(((strength > 0.6) & (strength < 1.3)).sum())


counts = {rounds: near_one(rounds) for rounds in (1, 3, 5, 10)}
print(counts)
print("5 rounds are enough for nearly all directions:", counts[5] >= 58)

# %% [markdown]
# After one round, most directions are still too weak. After 5 rounds, only the very weakest ones
# are left. More rounds hardly change anything, but each one costs time.

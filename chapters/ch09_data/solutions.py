# %% [markdown]
# # Chapter 09: solutions

# %%
import numpy as np

from flowworld.core.config import WorldSettings
from flowworld.data.clean import difference, find_cuts, fingerprint
from flowworld.world.clip import make_clip

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. 4 seconds with 10 frames each: 40 frames.
# 2. 15 frames before the cut, and 25 after it.
# 3. The first part is too short. The second one gives 1 clip, and 9 frames are left over.

# %%
frames, cut, length = 4 * 10, 15, 16
parts = [cut, frames - cut]
print("frames:", frames, "| parts:", parts, "| clips:", [part // length for part in parts])

# %% [markdown]
# ## Solution 2 (core)

# %%
world = WorldSettings(frames=20)
first, second = make_clip(3, [], world), make_clip(8, [], world)  # a red and a blue triangle
share = np.clip((np.arange(20) - 7) / 5, 0, 1)[:, None, None, None]
fade = np.rint(first.frames * (1 - share) + second.frames * share).astype(np.uint8)
print("cuts found in the fade:", find_cuts(fade))


def find_change(frames, apart=6):
    """Do two frames, `apart` frames away from each other, have quite different colors?"""
    colors = frames.astype(float).sum((1, 2))  # how much red, green, and blue is in each frame
    colors /= np.maximum(colors.sum(1, keepdims=True), 1e-6)
    return bool((np.abs(colors[apart:] - colors[:-apart]).sum(1) / 2 > 0.2).any())


print("change found in the fade:", find_change(fade))
print("change found in a normal clip:", find_change(first.frames))

# %% [markdown]
# This rule fails if both parts have the same colors. Real tools join several rules.
#
# ## Solution 3 (stretch)

# %%
video = make_clip(5, [], WorldSettings(frames=24)).frames
original, late = video[:16], video[3:19]
print("looks like a copy:", bool(difference(fingerprint(original), fingerprint(late)) < 0.15))


def is_shifted_copy(a, b, most=5):
    """Compare the parts that both clips would share, for each shift."""
    for shift in range(-most, most + 1):
        ours = a[max(0, shift) : len(a) + min(0, shift)]
        other = b[max(0, -shift) : len(b) + min(0, -shift)]
        if difference(fingerprint(ours), fingerprint(other)) < 0.15:
            return True
    return False


another = make_clip(6, [], WorldSettings(frames=16)).frames
print("shifted copy found:", is_shifted_copy(original, late))
print("another clip is a copy:", is_shifted_copy(original, another))

# %% [markdown]
# We need 11 times more work for each pair, and a million clips have about 500 billion pairs. So
# large projects first use a search index to find a few similar clips, and compare only those.

# %% [markdown]
# # Chapter 06: solutions

# %%
import numpy as np
import torch

from flowworld.train.evaluate import by_luck, feature_distance
from flowworld.world.clip import make_clip
from flowworld.world.scores import look_at, score

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. The averages are 4 and 1, and both spreads are 2. So the distance is (4 - 1)² + (2 - 2)² = 9.
# 2. 1/2 × 1/2 × 1/2 × 1/2 = 1/16, which is 6.25%. That is still more than 5%, so 4 wins of 4 are
#    not enough.

# %%
real, ours = torch.tensor([[2.0], [4.0], [6.0]]), torch.tensor([[-1.0], [1.0], [3.0]])
print("distance:", round(feature_distance(real, ours), 2))
print(f"by luck: {100 * by_luck(4, 4)}%")

# %% [markdown]
# ## Solution 2 (core)
#
# To break the clip, we use its brightness and paint it again in two colors. The score must be 0.5,
# because half of the frames have the color of the first frame.


# %%
def same_color(frames):
    """Share of frames in which the object has the color of the first frame."""
    color = look_at(frames)["color"]
    return float((color == color[0]).mean())


clip = make_clip(0)
light = clip.frames.max(axis=-1, keepdims=True) / clip.frames.max()
red, blue = np.array([230, 60, 50]), np.array([60, 110, 255])
half = np.where(np.arange(16)[:, None, None, None] < 8, red, blue)
changing = (light * half).astype(np.uint8)
print(f"real clip: {same_color(clip.frames)}, clip that changes its color: {same_color(changing)}")

# %% [markdown]
# ## Solution 3 (stretch)

# %%
backward = score(clip.frames[::-1], clip)
print(f"a clip played backward: motion {backward['motion']}, shape {backward['shape']}")

# %% [markdown]
# No score notices it, and that is right! In our world, objects never slow down. A ball that flies
# to the left is as good as one that flies to the right. So a clip played backward is also a
# perfect clip of our world.
#
# In the real world, many things run only one way: smoke rises and spreads, a glass breaks, and a
# rolling ball slows down. A score for real videos should notice if these run backward. A score is
# always made for one world, and you must know its rules.

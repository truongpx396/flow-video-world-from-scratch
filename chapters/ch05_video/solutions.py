# %% [markdown]
# # Chapter 05: solutions

# %%
import torch

from flowworld.models.attention import Attention
from flowworld.models.conv_net import waves
from flowworld.models.rope import turn, turn_angles

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. Each frame has 8 × 8 = 64 patches, so the clip has 8 × 64 = 512 tokens.
# 2. Full attention compares 512 × 512 = 262,144 pairs.
# 3. In split attention, each token looks at 64 tokens in its frame and at 8 tokens at its place:
#    512 × (64 + 8) = 36,864 pairs. That is about 7 times fewer.

# %%
frames, patches = 8, (64 // 8) ** 2
tokens = frames * patches
print(f"tokens: {tokens}, full: {tokens**2}, split: {tokens * (patches + frames)}")

# %% [markdown]
# ## Solution 2 (core)
#
# We split three directions into "which block" and "where inside the block". Then we sort: first all
# numbers that say which block, then all numbers inside.


# %%
def to_blocks(clips, frames, patch):
    """Cut clips [B, T, C, H, W] into tokens [B, N, C * frames * patch * patch]."""
    b, t, c, h, w = clips.shape
    x = clips.reshape(b, t // frames, frames, c, h // patch, patch, w // patch, patch)
    return x.permute(0, 1, 4, 6, 3, 2, 5, 7).flatten(4).flatten(1, 3)


def from_blocks(tokens, frames, patch, shape):
    """Put the tokens back together. The exact reverse of `to_blocks`."""
    b, t, c, h, w = shape
    x = tokens.reshape(b, t // frames, h // patch, w // patch, c, frames, patch, patch)
    return x.permute(0, 1, 5, 4, 2, 6, 3, 7).reshape(shape)


clip = torch.randn(1, 16, 3, 32, 32)
blocks = to_blocks(clip, frames=2, patch=4)
back = from_blocks(blocks, frames=2, patch=4, shape=clip.shape)
print(f"blocks: {list(blocks.shape)}, nothing is lost: {torch.equal(back, clip)}")

# %% [markdown]
# There are only 512 tokens instead of 1,024, and each one holds twice as many numbers.
#
# ## Solution 3 (stretch)

# %%
torch.manual_seed(0)
layer, x = Attention(32, heads=2), torch.randn(1, 6, 32)
early, late = torch.arange(0, 6), torch.arange(3, 9)


def with_arrows(frame):
    """Turn queries and keys by the frame number. Each of the 2 heads has 16 numbers."""
    angles = turn_angles(frame[:, None], 16)
    return layer(x, turn=lambda q: turn(q, angles))


def with_patterns(frame):
    """Add a fixed pattern for the frame number to each token."""
    return layer(x + waves(frame / 16, 32))


print("the same after a shift, arrows only:",
      torch.allclose(with_arrows(early), with_arrows(late), atol=1e-5))  # fmt: skip
print("the same after a shift, with patterns:",
      torch.allclose(with_patterns(early), with_patterns(late), atol=1e-5))  # fmt: skip

# %% [markdown]
# Not noticing a shift is good for motion. A ball that flies from left to right does so at any
# moment, and the model must learn this rule only once.
#
# It is bad when the place itself matters. Our walls are always at the same place. A model that
# feels only distances has a hard time to find out where a wall is. That is why our model uses both.

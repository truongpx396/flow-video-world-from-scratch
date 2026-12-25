# %% [markdown]
# # Chapter 04: solutions

# %%
import torch

from flowworld.core.estimate import seconds_per_step
from flowworld.models.attention import Attention, simple_attention
from flowworld.models.dit import DiT, to_patches

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. There are 64 / 8 = 8 patches in each row, and 8 rows, so 64 tokens. Each one holds
#    8 × 8 × 3 = 192 numbers.
# 2. Both keys fit equally well, so each value gets half: 0.5 × 6 + 0.5 × 12 = 9.

# %%
_, count, numbers = to_patches(torch.zeros(1, 3, 64, 64), patch=8).shape
print(f"tokens: {count}, numbers per token: {numbers}")
query, key, value = torch.ones(1, 1), torch.zeros(2, 1), torch.tensor([[6.0], [12.0]])
print("answer:", simple_attention(query, key, value).item())

# %% [markdown]
# ## Solution 2 (core)
#
# Row 5 of the mask says what token 5 may look at. The lower left triangle is exactly "myself and
# everything before me".

# %%
torch.manual_seed(0)
layer, x = Attention(32, heads=4), torch.randn(1, 10, 32)
mask = torch.ones(10, 10, dtype=torch.bool).tril()
changed = x.clone()
changed[:, -1] += 1
before, after = layer(x, mask=mask), layer(changed, mask=mask)
same, last_moved = torch.equal(before[:, :-1], after[:, :-1]), not torch.equal(before, after)
print("only the past matters:", same and last_moved)

# %% [markdown]
# ## Solution 3 (stretch)
#
# Half the patch size gives four times as many tokens.

# %%
tokens = {}
for patch in (2, 4, 8):
    model = DiT(width=96, depth=2, patch=patch)
    pictures, t = torch.randn(8, 3, 32, 32), torch.rand(8)
    tokens[patch] = len(model.places)
    with torch.no_grad():
        seconds = seconds_per_step(lambda model=model: model(pictures, t))  # noqa: B023
    print(f"patch {patch}: {tokens[patch]:3} tokens, {1000 * seconds:.1f} ms")

# %% [markdown]
# With 16 times more tokens, the table of fits is 256 times larger. But the time grows much less,
# because "ask" is only one part of the work. The "think" part grows only with the number of tokens.
# For much longer lists, the table wins, and then the time grows with the square.
#
# Large patches are cheap, but each token must describe more. Here a patch of 8 has 192 numbers, and
# the model has only 96 per token. So details get lost on the way.

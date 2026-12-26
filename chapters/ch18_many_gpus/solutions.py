# %% [markdown]
# # Chapter 18: solutions

# %%
import copy

import torch

from flowworld.models.dit import DiT
from flowworld.train.multi_gpu import average, together

# %% [markdown]
# ## Solution 1 (easy)

# %%
talk_ms = 1000e6 * 2 / 50_000e6 * 1000
print(f"talking: {talk_ms:.0f} ms")
for cards in (2, 4, 8):
    shared = 1000 / (1000 / cards + talk_ms) / cards
    full = 1000 / (1000 + talk_ms)
    print(f"{cards} cards: {shared:.0%} with a shared batch, {full:.0%} with a full batch each")

# %% [markdown]
# With a full batch each, the efficiency does not depend on the number of cards here. In reality,
# more cards also need more trips.
#
# ## Solution 2 (core)
#
# The averages of the workers are 4 and 8, and their average is 6. This is wrong: the picture of
# worker 1 counts three times as much as each other picture.


# %%
def right_average():
    """Average the sums and the counts, and then divide."""
    sums = together(average, [2 + 4 + 6, 8])[0]
    counts = together(average, [3, 1])[0]
    return sums / counts


if __name__ == "__main__":
    print("simple:", together(average, [4, 8])[0], "| right:", right_average())

# %% [markdown]
# This matters at the end of a dataset, when the last batch is not full. Most projects simply drop
# this last batch.
#
# ## Solution 3 (stretch)

# %%
torch.manual_seed(0)
whole = DiT(width=32, depth=2, heads=2, patch=4, size=16)
split = copy.deepcopy(whole)
one = torch.optim.AdamW(whole.parameters(), lr=1e-3)

flat = torch.cat([weights.detach().flatten() for weights in split.parameters()])
halves = [half.clone().requires_grad_() for half in flat.chunk(2)]
two = [torch.optim.AdamW([half], lr=1e-3) for half in halves]  # one for each worker

for _ in range(3):
    gradient = torch.randn_like(flat)  # any gradient will do for this test
    start = 0
    for weights in whole.parameters():
        weights.grad = gradient[start : start + weights.numel()].view_as(weights).clone()
        start += weights.numel()
    one.step()
    for half, part, optimizer in zip(halves, gradient.chunk(2), two, strict=True):
        half.grad = part.clone()
        optimizer.step()

result = torch.cat([weights.detach().flatten() for weights in whole.parameters()])
print("the same weights:", torch.allclose(result, torch.cat(halves).detach(), atol=1e-7))
print("stored numbers:", 2 * len(flat), "or", 2 * len(halves[0]), "for each half")

# %% [markdown]
# AdamW looks at each weight alone. So it does not matter which worker takes care of which weight.
# After the step, the workers show each other their new weights.

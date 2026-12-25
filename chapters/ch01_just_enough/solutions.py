# %% [markdown]
# # Chapter 01: solutions

# %%
import matplotlib.pyplot as plt
import torch
from torch import nn

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. The guess is 2 × 3 = 6. The mistake is 6 - 9 = -3, so the loss is 9.
# 2. The gradient is 2 × (-3) × 3 = -18.
# 3. The new weight is 2 - 0.05 × (-18) = 2.9. That is close to 3, the right weight.

# %%
weight = torch.tensor(2.0, requires_grad=True)
guess = weight * 3
loss = (guess - 9) ** 2
loss.backward()
new = weight.item() - 0.05 * weight.grad.item()
print(f"guess: {guess.item()} loss: {loss.item()} gradient: {weight.grad.item()} new weight: {new}")

# %% [markdown]
# ## Solution 2 (core)
#
# The picture is one question per pixel: is it closer than 0.5 to the center?

# %%
line = torch.linspace(-1, 1, 32)
places = torch.cartesian_prod(line, line)
inside = places.square().sum(dim=1).sqrt() < 0.5
colors = inside[:, None] * torch.tensor([0.9, 0.2, 0.2])


def train_ball(learning_rate=5e-3, seed=0, steps=600):
    """The four steps, again and again. Returns the network and its last loss."""
    torch.manual_seed(seed)
    network = nn.Sequential(
        nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3)
    )
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate)
    for _ in range(steps):
        guess = network(places)  # 1. guess
        loss = ((guess - colors) ** 2).mean()  # 2. how wrong?
        optimizer.zero_grad()
        loss.backward()  # 3. which way?
        optimizer.step()  # 4. change the weights
    return network, loss.item()


network, loss_of_ball = train_ball()
figure, axes = plt.subplots(1, 2, figsize=(6, 3))
for axis, picture in zip(axes, (colors, network(places).detach()), strict=True):
    axis.imshow(picture.view(32, 32, 3).clamp(0, 1))
    axis.axis("off")
plt.show()

# %% [markdown]
# ## Solution 3 (stretch)
#
# Change only the learning rate and the seed. Everything else stays the same.

# %%
ranges = {}
for learning_rate in (5e-4, 5e-3, 5e-1):
    ranges[learning_rate] = [train_ball(learning_rate, seed, steps=300)[1] for seed in range(3)]
    low, high = min(ranges[learning_rate]), max(ranges[learning_rate])
    print(f"learning rate {learning_rate}: lowest {low:.4f}, highest {high:.4f}")

# %% [markdown]
# With 0.0005, the loss is still falling at the end: the steps are too small. With 0.5, the loss
# is stuck at a high value, because each step jumps too far. You see the difference in the curve:
# "too low" goes down slowly and smoothly, "too high" jumps or stays flat from the start.

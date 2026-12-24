# %% [markdown]
# # Chapter 02: solutions

# %%
import matplotlib.pyplot as plt
import torch

from flowworld.flow.paths import flow_loss, mix, sample
from flowworld.models.point_mlp import PointMLP

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. The point is 0.5 × (-1) + 0.5 × 3 = 1.
# 2. The velocity is 3 - (-1) = 4.
# 3. Each of the 2 steps covers half of the flow time, so it moves 4 × 0.5 = 2: from -1 to 1 to 3.

# %%
noise, data = torch.tensor([[-1.0]]), torch.tensor([[3.0]])
x_t, velocity = mix(data, noise, torch.tensor([0.5]))
print("point:", x_t.item(), "velocity:", velocity.item())
moments = sample(lambda x, t: torch.full_like(x, 4.0), noise, steps=2)
print("places:", [moment.item() for moment in moments])


# %% [markdown]
# ## Solution 2 (core)
#
# We draw one free coordinate and one that is -1.5 or 1.5. Then we swap them for half of the dots.
# Only the data changes. The path, the loss, the model, and the sampling stay the same.


# %%
def square_points(count):
    """Random dots on the outline of a square, with shape [count, 2]."""
    free = 3 * torch.rand(count) - 1.5
    fixed = 3 * torch.rand(count).round() - 1.5
    dots = torch.stack([free, fixed], dim=1)
    swap = torch.rand(count, 1) < 0.5
    return torch.where(swap, dots.flip(1), dots)


def train_on_square(times="uniform", seed=0, steps=2000):
    """The short training loop of the chapter, with other data."""
    torch.manual_seed(seed)
    model = PointMLP()
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 4e-3 * min(1, 5 * (1 - step / steps))
        loss = flow_loss(model, square_points(512), times)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


start = torch.randn(2000, 2, generator=torch.Generator().manual_seed(0))
dots = sample(train_on_square(), start)[-1]
plt.figure(figsize=(4, 4))
plt.scatter(dots[:, 0], dots[:, 1], s=2, color="#009E73")
plt.title("a square made from noise")
plt.show()

# %% [markdown]
# ## Solution 3 (stretch)
#
# A dot is near the outline if its larger coordinate is close to 1.5, counted without the sign.
# This small rule is not exact outside the corners, but that is good enough here.
#
# Change one thing at a time: the seeds, the model, and the number of steps are the same for both.


# %%
def near_outline(dots):
    """Share of dots that are closer than 0.1 to the outline."""
    return ((dots.abs().amax(dim=1) - 1.5).abs() < 0.1).float().mean().item()


for times in ("uniform", "logit-normal"):
    scores = [near_outline(sample(train_on_square(times, seed), start)[-1]) for seed in range(3)]
    print(f"{times:12} lowest {min(scores):.2f}, highest {max(scores):.2f}")

# %% [markdown]
# If the ranges overlap, three seeds do not show a clear winner, and the honest answer is "no clear
# difference here". If they do not overlap, you may say which one was better **for this shape and
# this model**. A video model can give another answer, so we will measure again there.

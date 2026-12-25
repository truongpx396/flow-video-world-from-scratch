# %% [markdown]
# # Chapter 03: solutions

# %%
import torch

from flowworld.flow.guidance import guided
from flowworld.flow.samplers import euler_step, generate, heun_step

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. The window gives 0.5 × 1 + 0.5 × 3 = 2, and then 0.5 × 3 + 0.5 × 5 = 4. It calculates the
#    average of two neighbors, so it makes a picture softer.
# 2. The wish is 3 - 1 = 2. With a guidance of 3, the arrow is 1 + 3 × 2 = 7.

# %%
row, window = torch.tensor([[[1.0, 3.0, 5.0]]]), torch.tensor([[[0.5, 0.5]]])
print(torch.nn.functional.conv1d(row, window).flatten().tolist())


def stand_in(x_t, t, label=None):
    """The arrow is 1, or 3 with a label."""
    return torch.full_like(x_t, 1.0 if label is None else 3.0)


print("guidance 3:", guided(stand_in, label=0, guidance=3)(torch.zeros(1), None).item())

# %% [markdown]
# ## Solution 2 (core)
#
# By hand: half a step from 1 leads to 1.5. The arrow there is 1.5. We go back to the start and use
# it for the whole step: 1 + 1.5 = 2.5. For this example, that is the same answer as Heun's.


# %%
def midpoint_step(model, x, t, size):
    """Walk half of the way, look at the arrow there, and use it for the whole step."""
    half = x + size / 2 * model(x, t)
    return x + size * model(half, t + size / 2)


print("midpoint:", midpoint_step(lambda x, t: x, torch.tensor([1.0]), t=0, size=1).item())

# %% [markdown]
# This step never asks at the end of the path, so it needs no exception for the last step.
#
# ## Solution 3 (stretch)
#
# Heun with n steps asks 2 × n - 1 questions. So Euler may take 2 × n - 1 steps.


# %%
def perfect(x, t):
    """The exact arrow when the data is a round cloud with a spread of 0.3."""
    t = t[:, None]
    return x * (t * 0.09 - (1 - t)) / ((1 - t) ** 2 + t**2 * 0.09)


noise = torch.randn(200, 2, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
errors = {"Euler": [], "Heun": []}
for steps in (5, 10, 20, 40):
    for name, step, count in (("Euler", euler_step, 2 * steps - 1), ("Heun", heun_step, steps)):
        error = (generate(perfect, noise, count, step) - 0.3 * noise).abs().max().item()
        errors[name].append(error)
    print(
        f"{2 * steps - 1:3} questions: Euler {errors['Euler'][-1]:.4f}, Heun {errors['Heun'][-1]:.4f}"
    )

# %% [markdown]
# With twice as many steps, the error of Euler is about half as large. The error of Heun falls
# faster. But our plain step at the end limits it, because this last step is an Euler step.
#
# With a trained model, there is another limit: the arrows themselves are not perfect. Then more
# steps stop helping at some point.

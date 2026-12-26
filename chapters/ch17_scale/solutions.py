# %% [markdown]
# # Chapter 17: solutions

# %%
import torch

from flowworld.core.budget import GPUS, Clips, make_plan
from flowworld.flow.paths import mix
from flowworld.models.dit import DiT
from flowworld.models.moe import ExpertLayer
from flowworld.world.batches import picture_batch

# %% [markdown]
# ## Solution 1 (easy)

# %%
card = GPUS["rtx4090"]
for name, plan in (
    ("normal", make_plan(24, card)),
    ("4 times as many tokens", make_plan(24, card, Clips(patches=256))),
    ("half of the speed", make_plan(24, card, share=0.15)),
):
    print(f"{name}: {plan.weights / 1e6:.0f} million weights, {plan.different_clips} clips")

# %% [markdown]
# With more tokens per frame, the size stays the same, but the plan has 4 times fewer clips. Each
# clip now gives 4 times as many tokens to learn from. Is that really as good? Only a test can say.
#
# With half of the speed, the work is halved. The best size shrinks with the square root of the
# work: about 0.7 times as many weights. Our sizes have steps, so the plan takes the next lower one.
#
# ## Solution 2 (core)

# %%
torch.manual_seed(0)
centers, targets = torch.randn(4, 16), torch.randn(4, 16)
often = torch.tensor([0.7, 0.1, 0.1, 0.1])


def train_experts(balance, steps=300):
    """Returns the shares, the largest one first, and the error."""
    torch.manual_seed(1)
    layer = ExpertLayer(16, experts=4)
    optimizer = torch.optim.AdamW(layer.parameters(), lr=3e-3)
    for _ in range(steps):
        group = torch.multinomial(often, 512, replacement=True)
        x = centers[group] + 0.1 * torch.randn(512, 16)
        error = (layer(x) - targets[group]).square().mean()
        optimizer.zero_grad()
        (error + balance * layer.uneven).backward()
        optimizer.step()
    return layer.share.sort(descending=True).values, error.item()


for balance in (0, 0.01, 100):
    share, error = train_experts(balance)
    print(f"balancing {balance}: shares {[round(x, 2) for x in share.tolist()]}, error {error:.4f}")

# %% [markdown]
# An equal share is not natural here, because 70% of the tokens belong together. Without balancing,
# one expert takes the large group. The weight 0.01 is too weak to change that here. With the weight
# 100, the shares are nearly equal, but the router must cut the large group into pieces. In our run,
# the error was larger then.
#
# So there is no weight that is right for every task. Log the shares **and** the error.
#
# ## Solution 3 (stretch)

# %%
torch.manual_seed(0)
pictures, labels = picture_batch(1024, size=16)
new_pictures, new_labels = picture_batch(256, size=16)
noise, times = torch.randn_like(new_pictures), torch.rand(256)


def error_after(width, steps, lr=2e-3):
    """Train one small model on pictures, and test it on new ones."""
    torch.manual_seed(0)
    model = DiT(width, depth=2, heads=4, patch=4, size=16)
    torch.nn.init.constant_(model.leave.bias, -1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        some, t = torch.randint(1024, (32,)), torch.rand(32)
        x_t, way = mix(pictures[some], torch.randn(32, 3, 16, 16), t)
        loss = (model(x_t, t, labels[some]) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        x_t, way = mix(new_pictures, noise, times)
        return (model(x_t, times, new_labels) - way).square().mean().item()


errors = {width: error_after(width, round(30 * (128 / width) ** 2)) for width in (16, 48, 128)}
print("the errors:", {width: round(error, 2) for width, error in errors.items()})
print("the best width:", min(errors, key=errors.get))

# %% [markdown]
# The smallest model has reached its limit long before the end. A token of one patch has 48 numbers,
# and they do not even fit into a width of 16. The largest model has not seen enough examples in 30
# steps. With a larger budget, the best width would move up.

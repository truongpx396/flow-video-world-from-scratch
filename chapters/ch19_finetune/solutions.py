# %% [markdown]
# # Chapter 19: solutions

# %%
import copy

import torch
from torch import nn

from flowworld.flow.paths import mix
from flowworld.flow.samplers import euler_step, generate
from flowworld.models.dit import DiT
from flowworld.train.lora import add_lora
from flowworld.train.preference import follow_the_judge, pair_up, preference_loss
from flowworld.world.batches import LABELS, picture_batch

# %% [markdown]
# ## Solution 1 (easy)

# %%
small = 2 * 4096 * 16
print(f"{small} weights, {small / 4096**2:.1%}")
errors = [torch.tensor([x]) for x in (0.20, 0.36, 0.20, 0.30)]
print(f"loss: {preference_loss(*errors, strength=100).item():.3f}")

# %% [markdown]
# The change on the better clip is 0, and on the worse one 0.06. The difference is −0.06, and times
# −½ × 100 this is 3. The loss is −log sigmoid(3) = 0.049.
#
# So the loss is low, although the model became no better at the good clip. It only became worse at
# the bad one. This is the risk: a model can lower the loss by breaking things. The frozen copy and a
# small learning rate keep it near the place where it still works.
#
# ## Solution 2 (core)


# %%
def practice(model, examples, steps, lr=2e-3):
    """Train all weights that are not frozen."""
    learning = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer = torch.optim.AdamW(learning, lr=lr, weight_decay=0)
    pictures, labels = examples
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 30, 3 * (1 - step / steps))
        some, t = torch.randint(len(pictures), (32,)), torch.rand(32)
        x_t, way = mix(pictures[some], torch.randn(32, 3, 16, 16), t)
        loss = (model(x_t, t, labels[some]) - way).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.no_grad()
def error(model, examples):
    """The error on pictures that no model has seen. The noise is always the same."""
    dice = torch.Generator().manual_seed(9)
    pictures, labels = examples
    noise = torch.randn(pictures.shape, generator=dice)
    t = torch.rand(len(pictures), generator=dice)
    x_t, way = mix(pictures, noise, t)
    return (model(x_t, t, labels) - way).square().mean().item()


torch.manual_seed(0)
pictures, labels = picture_batch(2000, size=16)
triangle = torch.tensor(["triangle" in LABELS[label] for label in labels])
red = torch.tensor(["red" in LABELS[label] for label in labels])
first = DiT(width=64, depth=2, heads=4, patch=4, size=16)
nn.init.constant_(first.leave.bias, -1.0)
practice(first, (pictures[~triangle], labels[~triangle]), 1000)

test = tuple(part[triangle & ~red][200:] for part in (pictures, labels))
for name, chosen in (("all colors", triangle), ("only red", triangle & red)):
    torch.manual_seed(1)
    model = add_lora(copy.deepcopy(first), rank=4)
    model.name.requires_grad_(True)
    practice(model, (pictures[chosen][:64], labels[chosen][:64]), 300)
    print(f"tuned with {name}: error {error(model, test):.2f} on triangles that are not red")

# %% [markdown]
# The model that saw only red triangles is clearly worse with all others. Nobody told it that the
# color should stay free.
#
# ## Solution 3 (stretch)


# %%
class Tiny(nn.Module):
    """Predicts the velocity of two numbers [B, 2]."""

    def __init__(self):
        super().__init__()
        self.think = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(),
                                   nn.Linear(64, 2))  # fmt: skip

    def forward(self, x_t, t):
        return self.think(torch.cat([x_t, t[:, None]], dim=1))


def real(count):
    speed = torch.rand(count)
    return torch.stack([speed, 0.5 * speed + 0.1 * torch.randn(count)], dim=1)


torch.manual_seed(0)
model = Tiny()
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
for _ in range(1500):
    clips, t = real(256), torch.rand(256)
    x_t, way = mix(clips, torch.randn_like(clips), t)
    loss = (model(x_t, t) - way).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

ways = {
    "random pairs": (lambda x: -x[:, 1].abs(), False),
    "fair pairs": (lambda x: -x[:, 1].abs(), True),
    "a judge that also likes speed": (lambda x: 0.5 * x[:, 0] - x[:, 1].abs(), False),
}
speeds = {}
for name, (judge, fair) in ways.items():
    torch.manual_seed(1)
    tuned = copy.deepcopy(model)
    for _ in range(10):
        clips = generate(tuned, torch.randn(2048, 2), 20, euler_step)
        pairs = pair_up(judge(clips), alike=clips[:, 0] if fair else None)
        follow_the_judge(tuned, clips, pairs, 100, 256, lr=3e-4, strength=300)
    speed, shaking = generate(tuned, torch.randn(4096, 2), 20, euler_step).mean(dim=0).tolist()
    speeds[name] = speed if 0 < shaking < 0.25 else float("nan")  # did the tuning work at all?
    print(f"{name}: speed {speed:.2f}, shaking {shaking:.2f}")
print("random pairs are the slowest:", min(speeds, key=speeds.get) == "random pairs")

# %% [markdown]
# Before the tuning, the speed is 0.5, and the shaking is 0.25. With random pairs, both fall. Fair
# pairs keep more of the speed. The judge with two wishes even makes the clips faster than the real
# ones, and leaves more shaking. Such a judge needs a good balance between its wishes, and this is
# often hard to find.
#
# With a much smaller strength, such as 30, the numbers run away and mean nothing. Then the frozen
# copy is too weak to hold the model. Try it.

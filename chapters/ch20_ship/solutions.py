# %% [markdown]
# # Chapter 20: solutions

# %%
import torch
from torch import nn

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import mix
from flowworld.flow.samplers import euler_step, generate
from flowworld.flow.step_cache import StepCache
from flowworld.models.quantize import SmallLinear
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import clip_batch

# %% [markdown]
# ## Solution 1 (easy)

# %%
for bits, scales in ((16, 0), (8, 1), (4, 1)):
    gigabytes = 14_000e6 * (bits + scales) / 8 / 1e9
    print(f"{bits} bits: {gigabytes:.1f} GB, fits: {gigabytes + 8 <= 24}")

# %% [markdown]
# With 8 bits, it fits only just. If your computer also shows a desktop on this card, there may be too
# little left.
#
# ## Solution 2 (core)


# %%
def mistake(weights, group):
    """The average mistake with 4 bits, compared with the average size of a weight."""
    groups = weights.unflatten(1, (-1, group))
    scale = groups.abs().amax(dim=2, keepdim=True) / 7
    back = (groups / scale).round() * scale
    return ((back - groups).abs().mean() / groups.abs().mean()).item()


torch.manual_seed(0)
layer = nn.Linear(256, 256)
layer.weight.data[torch.rand(256, 256) < 0.01] *= 10
for group in (8, 16, 64, 256):
    print(f"groups of {group}: {4 + 16 / group:.2f} bits, {mistake(layer.weight, group):.0%} mistake")

ours = SmallLinear(layer, 4).weight()
same = (ours - layer.weight).abs().mean() / layer.weight.abs().mean()
print("SmallLinear agrees with groups of 16:", abs(same.item() - mistake(layer.weight, 16)) < 0.01)

# %% [markdown]
# Smaller groups are more exact, but they need more scales. With one scale per row, nearly every row
# has a large weight, and most of the others become 0.
#
# ## Solution 3 (stretch)

# %%
torch.manual_seed(0)
clips, labels = clip_batch(600, WorldSettings(size=16, frames=8))
model = VideoDiT(width=64, depth=4, heads=4, patch=4, frames=8, size=16)
nn.init.constant_(model.leave.bias, -1.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
for step in range(500):
    optimizer.param_groups[0]["lr"] = 2e-3 * min(1, (step + 1) / 30, 3 * (1 - step / 500))
    some, t = torch.randint(500, (16,)), torch.rand(16)
    x_t, way = mix(clips[some], torch.randn(16, 8, 3, 16, 16), t)
    loss = (model(x_t, t, labels[some]) - way).square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


class LineCache(StepCache):
    """Continues the line through the last two full steps."""

    def start_again(self):
        super().start_again()
        self.known = []  # (time, rest) of the last two full steps

    def __call__(self, x_t, t, label=None):
        now = t.max().item()
        if now == 0:
            self.start_again()
        if len(self.known) == 2:
            (time_1, rest_1), (time_2, rest_2) = self.known
            self.rest = rest_2 + (rest_2 - rest_1) * (now - time_2) / (time_2 - time_1)
        full = self.full
        answer = super().__call__(x_t, t, label)
        if self.full > full:  # this was a full step, so `rest` is exact
            self.known = [*self.known, (now, self.rest)][-2:]
        return answer


@torch.no_grad()
def videos(ask, steps=20):
    return generate(lambda x, t: ask(x, t, labels[500:532]), noise, steps, euler_step)


noise = torch.randn(32, 8, 3, 16, 16)
original, far = videos(model), {}
for kind in (StepCache, LineCache):
    cache = kind(model, limit=0.05)
    far[kind.__name__] = (videos(cache) - original).abs().mean().item()
far["fewer steps"] = (videos(model, steps=cache.full) - original).abs().mean().item()
print("closest to the original:", min(far, key=far.get))

# %% [markdown]
# Now the cache beats fewer steps. The work is the same, but we use what we know about the direction.
# This is a good example for real projects: a trick that fails in its first form may win after a small
# change. Only a fair comparison shows it.

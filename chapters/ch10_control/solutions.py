# %% [markdown]
# # Chapter 10: solutions

# %%
import time

import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import mix
from flowworld.flow.samplers import generate
from flowworld.models.conditioning import PromptDiT, prompt_loss
from flowworld.models.text import read_words
from flowworld.world.batches import caption_batch

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. 0.2 + 1 × 0.3 = 0.5, then 0.2 + 2 × 0.3 = 0.8, and 0.2 + 5 × 0.3 = 1.7.
# 2. With 0 it is 0.2: the model ignores the prompt.

# %%
without, with_prompt = 0.2, 0.5
for guidance in (0, 1, 2, 5):
    print(f"guidance {guidance}: {without + guidance * (with_prompt - without):.1f}")

# %% [markdown]
# ## Solution 2 (core)

# %%
torch.manual_seed(0)
clips, prompts = caption_batch(4, WorldSettings(features=["collisions"], frames=4))
words, sizes = read_words(prompts), {}
for way in ("add", "cross", "row"):
    model = PromptDiT(width=96, depth=4, heads=4, frames=4, way=way)
    sizes[way] = sum(weights.numel() for weights in model.parameters())
    start = time.perf_counter()
    for _ in range(5):
        prompt_loss(model, clips, words).backward()
    print(f"{way}: {sizes[way]:,} weights, {time.perf_counter() - start:.2f} seconds")
print("cross-attention has the most weights:", max(sizes, key=sizes.get) == "cross")

# %% [markdown]
# Cross-attention adds a layer to each block, so it needs the most weights. "In the row" needs none
# at all, but it makes each row longer. "Add" is usually the fastest. On a busy computer, the times
# jump up and down, so measure more than once.
#
# ## Solution 3 (stretch)


# %%
def one_end_loss(model, clips):
    """The loss when the first or the last frame is finished, by chance."""
    count, frames = clips.shape[:2]
    end = (torch.rand(count) < 0.5) * (frames - 1)  # 0 or the last number
    finished = torch.arange(frames) == end[:, None]
    t = torch.sigmoid(torch.randn(count))
    x_t, velocity = mix(clips, torch.randn_like(clips), t)
    x_t = torch.where(finished[..., None, None, None], clips, x_t)
    miss = (model(x_t, torch.where(finished, 1.0, t[:, None])) - velocity).square()
    return miss.mean((2, 3, 4))[~finished].mean()


def end_with(model, noise, picture, steps=10):
    """New clips whose last frame is the picture."""

    def velocity(x_t, t):
        t = t[:, None].repeat(1, x_t.shape[1])
        t[:, -1] = 1
        answer = model(x_t, t)
        answer[:, -1] = 0
        return answer

    return generate(velocity, torch.cat([noise[:, :-1], picture[:, None]], dim=1), steps)


clip = clips[:1]
model = PromptDiT(width=96, depth=2, heads=4, frames=4)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
for step in range(400):
    optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / 400))
    loss = one_end_loss(model, clip.expand(8, -1, -1, -1, -1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
made = end_with(model, torch.randn(1, 4, 3, 32, 32), clip[:, -1])
print("the last frame is kept:", torch.equal(made[:, -1], clip[:, -1]))
print("the clip leads there:", bool((made - clip).square().mean() < 0.05))

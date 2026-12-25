# %% [markdown]
# # Chapter 11: solutions

# %%
import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.causal_dit import CausalDiT, Past, Recent
from flowworld.models.video_dit import VideoDiT

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. At the frames 6, 7, 8, and 9.
# 2. Nine new frames are drawn. With notes, the model reads the start and all new frames except the
#    last one: 1 + 8 = 9 frames. Without notes, it reads 1 + 2 + ... + 9 = 45 frames.

# %%
numbers = torch.arange(10)
print("frame 9 looks at", numbers[Recent(4)(torch.tensor(9), numbers)].tolist())
print("with notes:", 1 + 8, "- without notes:", sum(range(1, 10)))

# %% [markdown]
# ## Solution 2 (core)


# %%
def wake_up(model):
    """Fill the layers that start at 0 with small random numbers."""
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model


@torch.no_grad()
def earliest_change(model, clip, number):
    """Change one frame. Which answer is the first one to change?"""
    t, other = torch.full(clip.shape[:2], 0.5), clip.clone()
    other[:, number] = torch.randn_like(other[:, number])
    change = (model(clip, t) - model(other, t)).abs().amax((0, 2, 3, 4))
    return change.nonzero().min().item()


torch.manual_seed(0)
clip = torch.randn(1, 8, 3, 16, 16)
causal = wake_up(CausalDiT(width=48, depth=2, heads=4, window=8, size=16))
whole = wake_up(VideoDiT(width=48, depth=2, heads=4, frames=8, size=16))
print("causal model:", [earliest_change(causal, clip, number) for number in range(8)])
print("chapter 05:  ", [earliest_change(whole, clip, number) for number in range(8)])

# %% [markdown]
# In the causal model, the first change is always the changed frame itself. In the model of chapter
# 05, every change reaches frame 0.
#
# ## Solution 3 (stretch)


# %%
class KeepFirst:
    """A frame looks at the last frames, and always at the first ones."""

    def __init__(self, window, first):
        self.recent, self.first = Recent(window), first

    def __call__(self, now, then):
        return self.recent(now, then) | ((then < self.first) & (then <= now))


model = wake_up(CausalDiT(width=48, depth=2, heads=4, window=4, size=16, rule=KeepFirst(4, 2)))
clip = roll_out(model, torch.randn(1, 1, 3, 16, 16), frames=12, steps=2)
past = Past()
with torch.no_grad():
    for frame in clip.split(1, dim=1):
        model(frame, torch.ones(1, 1), past, keep=True)
(notes,) = {tuple(numbers.tolist()) for _, _, numbers in past.notes.values()}
print("frames in the notes:", list(notes))

# %% [markdown]
# When the model read frame 11, it kept the notes that frame 11 may look at: 8, 9, and 10, and the
# first frames 0 and 1. Nothing else had to change, because the model asks only the rule.

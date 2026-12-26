# %% [markdown]
# # Chapter 21: solutions

# %%
import hashlib

import torch

from flowworld.flow.samplers import generate
from flowworld.models.world_with_sound import LoudWorld, WorldWithSound, both_loss, go_on_loud

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. World B. Its timing gets much worse with a wrong sound: 380 instead of 140. In world A, the
#    right sound is hardly better than a wrong one. Its low number is mostly luck.
# 2. Only world A. World B runs in slow motion.
# 3. Half a frame of waiting is 50 ms. The model needs 1000 / 24 = 42 ms. Together, this is 92 ms.

# %%
gain = {"A": 95 / 90, "B": 380 / 140}
print("a wrong sound is worse by the factor", {name: round(x, 2) for name, x in gain.items()})
print("average wait in world A:", round(1000 / 10 / 2 + 1000 / 24), "ms")

# %% [markdown]
# ## Solution 2 (core)


# %%
def lamp(count, too_early=False, frames=4):
    """A lamp that shines and beeps after "up". With `too_early`, the beep belongs to the next step."""
    hints, red = torch.randint(5, (count, frames)), torch.rand(count, frames) < 0.5
    clips, tones = -torch.ones(count, frames, 3, 8, 8), torch.zeros(count, frames, 4, 8)
    for color, one, beep in ((0, red, 1.0), (2, ~red, -1.0)):
        shines = (hints == 1) & one
        clips[:, :, color][shines] = 1
        tones[shines] = beep
    if too_early:
        tones = tones.roll(-1, dims=1)
        tones[:, -1] = 0
    return clips, tones, hints


def share_of_right_beeps(too_early, steps=300, lr=3e-3):
    """Train a small model, and play 300 games with random buttons."""
    torch.manual_seed(0)
    model = WorldWithSound(width=48, depth=2, heads=4, window=4, size=8, sound_width=48)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        loss = sum(both_loss(model, *lamp(32, too_early)))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    clips, right, hints = lamp(300, too_early)
    made = go_on_loud(LoudWorld(model, 8, generate), clips[:, :1], right[:, :1], 4, hints)[1]
    loud, should = made.mean((2, 3)).abs() > 0.5, right.mean((2, 3)).abs() > 0.5
    pressed = should[:, 1:3]  # look only at the beeps that should be there
    return (loud[:, 1:3] & pressed).sum().item() / pressed.sum().item()


print("the sound of the step before: most beeps are there:", share_of_right_beeps(False) > 0.6)
print("the sound of the step after: most beeps are there:", share_of_right_beeps(True) > 0.6)

# %% [markdown]
# The second model cannot know the next button. It has only learned how often there is a beep: in one
# of five cases. So it beeps at random, or stays quiet. No longer training can help, because the
# information is not there.
#
# ## Solution 3 (stretch)


# %%
class Runner:
    """Stages that depend on each other. `results` holds a text for each finished stage."""

    def __init__(self, stages):
        self.stages, self.results, self.made_from = stages, {}, {}

    def fingerprint(self, before):
        """Of the result that a stage reads. The first stage reads nothing."""
        return hashlib.sha256(self.results.get(before, "").encode()).hexdigest()

    def run(self):
        """Do what is missing or out of date. Returns the names of the stages that worked."""
        worked = []
        for name, (function, before) in self.stages.items():
            if name in self.results and self.made_from[name] == self.fingerprint(before):
                continue
            self.made_from[name] = self.fingerprint(before)
            self.results[name] = function(self.results.get(before, ""))
            worked.append(name)
        return worked


runner = Runner(
    {
        "clips": (lambda _: "ball, square", None),
        "model": (lambda clips: f"knows {clips}", "clips"),
        "card": (lambda model: f"score of a model that {model[:5]}", "model"),
    }
)
print("first start:", runner.run())
print("second start:", runner.run())
runner.results["clips"] = "ball, square, triangle"
print("other clips:", runner.run())

# %% [markdown]
# The new clips change the model, and the new model needs a new card. So both run again.
#
# Now suppose that `model` runs again, but its result is the same text as before. Then the
# fingerprint is the same, too, and `card` stays valid. It has nothing new to read. The date of a
# file could not tell you this: the file is new, but nothing in it has changed.

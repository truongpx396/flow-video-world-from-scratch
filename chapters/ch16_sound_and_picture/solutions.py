# %% [markdown]
# # Chapter 16: solutions

# %%
import numpy as np
import torch

from flowworld.models.joint_dit import JointDiT, joint_loss, make_both
from flowworld.models.text import read_words

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. 36 / 24 = 1.5 seconds.
# 2. 1.5 × 75 = 112.5. So token 112 contains this moment. It lasts from 1.493 to 1.507 seconds.
# 3. With positions in steps, token 112 looks at frame 112. This frame comes at 112 / 24 = 4.67
#    seconds, which is more than 3 seconds too late.

# %%
moment = 36 / 24
token = int(moment * 75)
print(f"frame 36 comes at {moment} s, in sound token {token}")
print(f"in steps, this token looks {token / 24 - moment:.2f} s too late")

# %% [markdown]
# ## Solution 2 (core)


# %%
def timing_error(seen, heard):
    """Each impact gets one tone of its own. Whatever stays alone counts as 500 ms."""
    distance = 1000 * abs(np.array(seen)[:, None] - np.array(heard))
    pairs = []
    while np.isfinite(distance.min()):
        impact, tone = np.unravel_index(distance.argmin(), distance.shape)
        pairs.append(distance[impact, tone])
        distance[impact], distance[:, tone] = np.inf, np.inf  # both are taken
    alone = len(seen) + len(heard) - 2 * len(pairs)
    return (2 * sum(pairs) + 500 * alone) / (len(seen) + len(heard))


print("the example:", round(timing_error([0.30, 0.80], [0.32, 0.75, 1.20])), "ms")
impacts, tones = [0.33, 0.81], np.arange(32) * 0.05
print("the lazy model:", round(timing_error(impacts, tones)), "ms")
print("its closest tones:", [round(1000 * min(abs(tones - one))) for one in impacts], "ms")

# %% [markdown]
# A tone is always near, so the closest tones look excellent. But 30 of the 32 tones have no impact,
# and each of them costs 500 ms.
#
# ## Solution 3 (stretch)


# %%
def flash_and_beep(count, frames=8):
    """Tiny clips with one white frame, and one loud sound token at the same moment."""
    row, frame = torch.arange(count), torch.randint(frames, (count,))
    clips, tones = -torch.ones(count, frames, 3, 8, 8), -torch.ones(count, 4 * frames, 8)
    clips[row, frame] = 1
    tones[row, 4 * frame] = 1
    return clips, tones


def practice(frozen, steps=500, lr=3e-3):
    """Train with some frozen links. Returns the share of clips that are in time."""
    torch.manual_seed(0)
    model = JointDiT(width=48, depth=2, heads=4, frames=8, size=8, sound_width=48)
    for name in frozen:
        getattr(model, name).requires_grad_(False)
    learners = [weights for weights in model.parameters() if weights.requires_grad]
    optimizer, words = torch.optim.AdamW(learners, lr=lr), read_words([""] * 32)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = lr * min(1, (step + 1) / 20, 3 * (1 - step / steps))
        loss = sum(joint_loss(model, *flash_and_beep(32), words))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    clips, tones = make_both(model, torch.randn(200, 8, 3, 8, 8), torch.randn(200, 32, 8), steps=8)
    flash, beep = clips.mean((2, 3, 4)).argmax(1), tones.mean(2).argmax(1)
    return (beep == 4 * flash).float().mean().item()


print("only the sound sees: most are in time:", practice(["hear"]) > 0.5)
print("only the picture hears: most are in time:", practice(["see"]) > 0.5)

# %% [markdown]
# One direction works, and the other one does not. Both the flash and the beep start as noise. The
# flash has 192 numbers, so it can be recognized early. The sound sees it, and follows. The beep has
# only 8 numbers, so it becomes clear late. By then, the picture has chosen its moment already.
#
# So the part that becomes clear first leads, and the other one must be able to look at it. In a real
# clip, we do not know which part that is. So we use links in both directions. For a video that is
# already finished, `see` is enough, because the picture must not change any more.

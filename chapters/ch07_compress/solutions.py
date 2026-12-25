# %% [markdown]
# # Chapter 07: solutions

# %%
import torch
import torch.nn.functional as F

from flowworld.core.config import WorldSettings
from flowworld.models.frame_autoencoder import FrameAutoencoder, rebuild_loss, set_normal_range
from flowworld.world.batches import caption_batch

# %% [markdown]
# ## Solution 1 (easy)
#
# 1. The clip has 81 × 704 × 1,280 × 3 = 218,972,160 numbers.
# 2. The latent has 1 + 80 / 4 = 21 frames with 44 × 80 places: 21 × 44 × 80 × 48 = 3,548,160.
# 3. That is about 62 times smaller.

# %%
clip = 81 * 704 * 1280 * 3
latent = (1 + 80 // 4) * (704 // 16) * (1280 // 16) * 48
print(f"clip: {clip}, latent: {latent}, about {round(clip / latent)} times smaller")

# %% [markdown]
# ## Solution 2 (core)


# %%
def average_only(frames):
    """Replace each square of 4 x 4 pixels with its average color."""
    small = F.avg_pool2d(frames, 4)
    return small.repeat_interleave(4, dim=2).repeat_interleave(4, dim=3)


def make_frames():
    """32 fresh frames."""
    return caption_batch(8, WorldSettings(features=["collisions"], frames=4))[0].flatten(0, 1)


def train(noise, steps=400):
    """The loop of the page, with a free choice of the noise."""
    torch.manual_seed(0)
    model = FrameAutoencoder(width=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(steps):
        optimizer.param_groups[0]["lr"] = 2e-3 * min(1, (step + 1) / 20, 5 * (1 - step / steps))
        loss = rebuild_loss(model, make_frames(), noise=noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    set_normal_range(model, make_frames())
    return model.requires_grad_(False)


model = train(noise=0.05)
torch.manual_seed(7)
frames = make_frames()
ours = (model.decode(model.encode(frames)) - frames).square().mean()
simple = (average_only(frames) - frames).square().mean()
print("the trained network loses less:", bool(ours < simple))

# %% [markdown]
# Both keep about the same number of values, 4 or 3 per place. But the network can use them freely,
# for example to say where exactly an edge is.
#
# ## Solution 3 (stretch)

# %%
careless = train(noise=0)


def after_mistakes(model):
    """How far is the rebuilt frame from the original if the latent has small mistakes?"""
    latents = model.encode(frames)
    mistakes = 0.3 * torch.randn(latents.shape, generator=torch.Generator().manual_seed(0))
    return (model.decode(latents + mistakes) - frames).square().mean().item()


for name, network in (("with noise", model), ("without noise", careless)):
    print(f"{name}: {after_mistakes(network):.4f}")

# %% [markdown]
# Compare the two numbers. A decoder that has never seen a wrong latent may turn a small mistake
# into a visible one. With much more noise in training, the picture changes again: then the latent
# cannot hold fine details any more, and even a perfect latent gives soft edges.
#
# If both numbers are close in your run, train longer. In a short training, both networks still
# have larger problems than noise.

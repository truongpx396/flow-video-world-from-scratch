"""A correct model can learn a few examples by heart. If it cannot, there is a bug."""

import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import mix
from flowworld.models.frame_autoencoder import FrameAutoencoder, rebuild_loss
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import caption_batch


def test_the_autoencoder_memorizes_a_few_frames():
    torch.manual_seed(0)
    clips = caption_batch(2, WorldSettings(features=["collisions"], frames=4))[0]
    frames, model = clips.flatten(0, 1), FrameAutoencoder(width=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 2e-3 * min(1, (step + 1) / 20, 3 * (1 - step / 300))
        loss = rebuild_loss(model, frames)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        miss = (model.decode(model.encode(frames)) - frames).square().mean().item()
    assert miss < 0.02  # black frames would give about 0.2


def test_the_video_model_memorizes_one_clip_of_latents():
    torch.manual_seed(0)
    latents = torch.randn(1, 8, 4, 8, 8).expand(4, -1, -1, -1, -1)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    model = VideoDiT(width=96, depth=2, heads=4, patch=2, frames=8, size=8, channels=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 300))
        x_t, velocity = mix(latents, torch.randn_like(latents), t)
        loss = ((model(x_t, t) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.2  # it starts at 2

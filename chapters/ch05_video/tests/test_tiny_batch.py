"""A correct model can learn one clip by heart. If it cannot, there is a bug."""

import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import mix
from flowworld.models.video_dit import VideoDiT
from flowworld.world.batches import clip_batch


def test_model_memorizes_one_clip():
    torch.manual_seed(0)
    clip, label = clip_batch(1, WorldSettings(frames=8))
    clips, label = clip.expand(4, -1, -1, -1, -1), label.expand(4)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    model = VideoDiT(width=96, depth=2, heads=4, frames=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 300))
        x_t, velocity = mix(clips, torch.randn_like(clips), t)
        loss = ((model(x_t, t, label) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.1  # it starts at 2

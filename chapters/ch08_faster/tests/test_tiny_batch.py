"""A correct training can learn one clip by heart, with every technique of this chapter."""

import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.paths import mix
from flowworld.models.video_dit import VideoDiT
from flowworld.train.optimizers import MuonAdamW, WeightAverage
from flowworld.train.speed import save_memory
from flowworld.world.batches import clip_batch


def test_one_clip_with_muon_and_the_average():
    torch.manual_seed(0)
    clip = clip_batch(1, WorldSettings(frames=4))[0].expand(4, -1, -1, -1, -1)
    model = save_memory(VideoDiT(width=64, depth=2, heads=2, frames=4))
    optimizer, average = MuonAdamW(model, lr=2e-3), WeightAverage(model, keep=0.98)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])

    def loss_of(network):
        x_t, velocity = mix(clip, torch.randn_like(clip), t)
        return ((network(x_t, t) - velocity) ** 2).mean()

    for step in range(250):
        for group in optimizer.param_groups:
            group["lr"] = 2e-3 * min(1, (step + 1) / 20, 3 * (1 - step / 250))
        loss = loss_of(model)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        average.update(model)
    with torch.no_grad():
        assert loss_of(model) < 0.25  # it starts above 1
        assert loss_of(average.model) < 0.25

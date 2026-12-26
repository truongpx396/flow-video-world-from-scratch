"""A model with experts and one with a window can both memorize one clip."""

import pytest
import torch

from flowworld.flow.paths import mix
from flowworld.models.moe import use_experts
from flowworld.models.video_dit import VideoDiT
from flowworld.models.window_attention import use_windows
from flowworld.world.batches import clip_batch


@pytest.mark.parametrize("kind", ["experts", "window"])
def test_one_clip_can_be_memorized(kind):
    torch.manual_seed(0)
    from flowworld.core.config import WorldSettings

    clip, _ = clip_batch(1, WorldSettings(size=16, frames=4))
    model = VideoDiT(64, 2, 4, 4, 4, 16, attention="full")
    layers = use_experts(model) if kind == "experts" else []
    if kind == "window":
        use_windows(model, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for _ in range(200):
        t = torch.rand(8)
        x_t, way = mix(clip.expand(8, -1, -1, -1, -1), torch.randn(8, *clip.shape[1:]), t)
        loss = (model(x_t, t) - way).square().mean()
        optimizer.zero_grad()
        (loss + 0.1 * sum(layer.uneven for layer in layers)).backward()
        optimizer.step()
        first = first or loss.item()
    assert loss.item() < 0.2 * first

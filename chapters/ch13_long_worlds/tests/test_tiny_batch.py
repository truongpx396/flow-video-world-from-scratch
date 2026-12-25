"""A correct model learns two clips by heart from its own past."""

import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.rollout import roll_out
from flowworld.models.causal_dit import CausalDiT
from flowworld.models.memory import KeyFrames
from flowworld.train.self_rollout import loss_after, own_past_loss
from flowworld.world.batches import to_model
from flowworld.world.clip import make_clip


def test_two_starts_give_their_two_clips():
    world = WorldSettings(size=16, frames=6)
    clips = to_model(np.stack([make_clip(seed, [], world).frames for seed in (3, 8)]))
    batch = clips.repeat(4, 1, 1, 1, 1)
    torch.manual_seed(1)
    model = CausalDiT(width=96, depth=4, heads=4, size=16, rule=KeyFrames(2, 2, 6))
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / 300))
        warm = step < 200  # first the true past, as in the chapter
        loss = loss_after(model, batch, batch) if warm else own_past_loss(model, batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    made = roll_out(model, clips[:, :2], frames=6)
    miss = (made[:, None] - clips[None]).square().mean((2, 3, 4, 5))
    assert miss.argmin(1).tolist() == [0, 1]
    assert miss.diagonal().max() < 0.05

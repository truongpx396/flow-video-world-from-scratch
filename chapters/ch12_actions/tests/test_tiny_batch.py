"""A correct model learns four clips by heart that differ only in the button."""

import numpy as np
import torch

from flowworld.core.config import WorldSettings
from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, led_by
from flowworld.train.diffusion_forcing import noisy_past_loss
from flowworld.world.batches import to_model
from flowworld.world.clip import make_clip


def test_each_button_leads_to_its_own_clip():
    world = WorldSettings(size=16, frames=6, features=["actions"])
    four = [make_clip(4, world.features, world, np.full(6, number)) for number in range(1, 5)]
    clips = to_model(np.stack([clip.frames for clip in four]))
    assert (clips[:, 0] == clips[:1, 0]).all()  # one starting picture
    buttons = led_by(torch.as_tensor(np.stack([clip.actions for clip in four])))
    torch.manual_seed(1)
    model = ActionDiT(width=96, depth=4, heads=4, window=6, size=16)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(300):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, (step + 1) / 30, 3 * (1 - step / 300))
        loss = noisy_past_loss(model, clips.repeat(4, 1, 1, 1, 1), buttons.repeat(4, 1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    made = roll_out(model, clips[:, :1], frames=6, hints=buttons)
    miss = (made[:, None] - clips[None]).square().mean((2, 3, 4, 5))
    assert miss.argmin(1).tolist() == [0, 1, 2, 3]
    assert miss.diagonal().max() < 0.05

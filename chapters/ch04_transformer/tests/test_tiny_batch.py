"""A correct model can learn a few pictures by heart. If it cannot, there is a bug."""

import torch

from flowworld.flow.paths import mix
from flowworld.models.dit import DiT
from flowworld.world.batches import picture_batch


def test_model_memorizes_four_pictures():
    torch.manual_seed(0)
    pictures, label = picture_batch(4)
    t = torch.tensor([0.2, 0.4, 0.6, 0.8])
    x_t, velocity = mix(pictures, torch.randn_like(pictures), t)
    model = DiT(width=96, depth=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for step in range(400):
        optimizer.param_groups[0]["lr"] = 3e-3 * min(1, step / 30, 3 * (1 - step / 400))
        loss = ((model(x_t, t, label) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05  # it starts above 1

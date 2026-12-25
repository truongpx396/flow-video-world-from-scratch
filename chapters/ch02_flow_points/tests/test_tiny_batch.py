"""A correct model can learn 8 examples by heart. If it cannot, there is a bug."""

import torch

from flowworld.flow.paths import mix
from flowworld.models.point_mlp import PointMLP


def test_model_memorizes_eight_examples():
    torch.manual_seed(0)
    x_t, velocity = mix(torch.randn(8, 2), torch.randn(8, 2), t := torch.rand(8))
    model = PointMLP(width=64, depth=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(600):
        loss = ((model(x_t, t) - velocity) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-3

"""A correct model can learn a few examples by heart. If it cannot, there is a bug."""

import torch

from flowworld.models.my_topic import MyModel


def test_model_memorizes_a_small_batch():
    torch.manual_seed(0)
    x, model = torch.rand(8, 1), MyModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    for _ in range(500):
        loss = ((model(x) - 2 * x) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 1e-3

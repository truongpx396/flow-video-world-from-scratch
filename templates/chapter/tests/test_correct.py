"""Compare each new part with values worked out by hand, or with PyTorch."""

import torch

from flowworld.models.my_topic import MyModel


def test_the_example_worked_out_by_hand():
    model = MyModel()
    with torch.no_grad():
        model.layer.weight.fill_(2)
        model.layer.bias.zero_()
    assert model(torch.tensor([[3.0]])).item() == 6

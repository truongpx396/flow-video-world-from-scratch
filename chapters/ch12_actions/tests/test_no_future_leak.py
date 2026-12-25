"""Later buttons, later noise, and later flow times never change an earlier frame."""

import pytest
import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.actions import ActionDiT, led_by


def make_model():
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = ActionDiT(width=48, depth=4, heads=4, window=8, size=16)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


def changed(one, other):
    """The numbers of the frames that differ."""
    return (one != other).flatten(2).any(-1).any(0).nonzero().flatten().tolist()


@pytest.fixture
def inputs():
    torch.manual_seed(1)
    return torch.randn(2, 8, 3, 16, 16), torch.rand(2, 8), torch.randint(5, (2, 8))


@pytest.mark.parametrize("number", range(8))
def test_buttons(number, inputs):
    model, (x, t, hints) = make_model(), inputs
    other = hints.clone()
    other[:, number] = (hints[:, number] + 1) % 5
    assert changed(model(x, t, hints=hints), model(x, t, hints=other)) == list(range(number, 8))


@pytest.mark.parametrize("number", range(8))
def test_flow_times(number, inputs):
    model, (x, t, hints) = make_model(), inputs
    other = t.clone()
    other[:, number] = 1 - t[:, number]
    assert changed(model(x, t, hints=hints), model(x, other, hints=hints)) == list(range(number, 8))


@pytest.mark.parametrize("number", range(8))
def test_noise(number, inputs):
    model, (x, t, hints) = make_model(), inputs
    other = x.clone()
    other[:, number] = torch.randn(2, 3, 16, 16)
    assert changed(model(x, t, hints=hints), model(other, t, hints=hints)) == list(range(number, 8))


@pytest.mark.parametrize("number", range(8))
def test_a_button_changes_only_what_comes_after_it(number, inputs):
    """In use: the button that you press while seeing frame 3 changes frame 4."""
    model, (noise, _, actions) = make_model(), inputs
    other = actions.clone()
    other[:, number] = (actions[:, number] + 1) % 5
    start = torch.zeros(2, 1, 3, 16, 16)
    one, two = (
        roll_out(model, start, 8, steps=2, hints=led_by(a), noise=noise[:, 1:])
        for a in (actions, other)
    )
    assert changed(one, two) == list(range(number + 1, 8))

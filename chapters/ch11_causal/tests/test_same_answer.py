"""The notes save work, but they never change the answer."""

import pytest
import torch

from flowworld.flow.rollout import roll_out
from flowworld.models.causal_dit import CausalDiT, Past


def make_model(window=6):
    torch.manual_seed(0)
    model = CausalDiT(width=48, depth=4, heads=4, window=window, size=16)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


@pytest.mark.parametrize("window", [2, 6, 20])
@pytest.mark.parametrize("given", [1, 3])
def test_with_and_without_notes(window, given):
    model, noise = make_model(window), torch.randn(2, 12 - given, 3, 16, 16)
    start = torch.randn(2, given, 3, 16, 16)
    fast, slow = (roll_out(model, start, 12, 2, noise=noise, cached=c) for c in (True, False))
    assert fast.shape == (2, 12, 3, 16, 16) and torch.equal(fast[:, :given], start)
    assert torch.allclose(fast, slow, atol=1e-5)


def test_reading_at_once_or_in_pieces():
    """The notes differ in length, but the next frame sees the same."""
    model, clip = make_model(), torch.randn(1, 9, 3, 16, 16)
    whole, pieces, new = Past(), Past(), torch.randn(1, 1, 3, 16, 16)
    model(clip, torch.ones(1, 9), whole, keep=True)
    for part in clip.split((2, 1, 4, 2), dim=1):
        model(part, torch.ones(part.shape[:2]), pieces, keep=True)
    assert whole.frames == pieces.frames == 9
    assert {len(notes[2]) for notes in whole.notes.values()} == {9}
    assert {len(notes[2]) for notes in pieces.notes.values()} == {7}
    one, two = (model(new, torch.tensor([[0.5]]), past) for past in (whole, pieces))
    assert torch.allclose(one, two, atol=1e-5)


def test_drawing_does_not_write_notes():
    model, past = make_model(), Past()
    model(torch.randn(1, 3, 3, 16, 16), torch.ones(1, 3), past, keep=True)
    before = {layer: notes[0].clone() for layer, notes in past.notes.items()}
    model(torch.randn(1, 1, 3, 16, 16), torch.rand(1, 1), past)
    assert past.frames == 3
    assert all(torch.equal(before[layer], notes[0]) for layer, notes in past.notes.items())

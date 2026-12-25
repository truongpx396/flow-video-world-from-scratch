"""Also with few steps, no frame knows a later one, and no frame sees its own answer."""

import pytest
import torch

from flowworld.flow.few_step import FastWorld, after, go_on, quick_draw
from flowworld.train.shortcut import ShortcutDiT, jump_draw


def make_model():
    """A model whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = ShortcutDiT(width=48, depth=4, heads=4, window=8, size=8)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


def changed(one, other):
    """The numbers of the frames that differ."""
    return (one != other).flatten(2).any(-1).any(0).nonzero().flatten().tolist()


@pytest.mark.parametrize("method", [quick_draw, jump_draw])
@pytest.mark.parametrize("number", range(6))
def test_a_frame_never_sees_its_own_answer_or_a_later_one(number, method):
    model, clip = make_model(), torch.randn(2, 6, 3, 8, 8)
    noise, hints = torch.randn(10, 3, 8, 8), torch.randint(5, (2, 6))
    other, results = clip.clone(), []
    other[:, number] += 1
    for past in (clip, other):
        torch.manual_seed(1)  # the same noise in the second step
        drawn = method(after(model, past, hints), noise, steps=2)
        results.append(drawn.unflatten(0, (2, 5)))  # the frames 1 to 5
    assert [frame + 1 for frame in changed(*results)] == list(range(number + 1, 6))


@pytest.mark.parametrize("number", range(1, 6))
def test_a_button_changes_only_its_own_frame_and_later_ones(number):
    model, start, hints = make_model(), torch.randn(2, 1, 3, 8, 8), torch.randint(5, (2, 6))
    other, clips = hints.clone(), []
    other[:, number] = (hints[:, number] + 1) % 5
    for buttons in (hints, other):
        torch.manual_seed(1)
        clips.append(go_on(FastWorld(model, 2), start, 6, buttons))
    assert changed(*clips) == list(range(number, 6))

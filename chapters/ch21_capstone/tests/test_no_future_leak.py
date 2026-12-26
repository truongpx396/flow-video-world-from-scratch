"""Neither picture nor sound knows a later frame, in the training and while playing."""

import pytest
import torch

from flowworld.models.memory import KeyFrames
from flowworld.models.world_with_sound import LoudWorld, WorldWithSound, go_on_loud
from flowworld.train.joint_few_step import after_both

FRAMES = 6


def make_model(rule=None):
    """A model in which every part has an effect."""
    torch.manual_seed(0)
    model = WorldWithSound(width=48, depth=4, heads=4, window=8, size=8, rule=rule)
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


def example():
    shape = (2, FRAMES)
    return torch.randn(*shape, 3, 8, 8), torch.randn(*shape, 4, 8), torch.randint(5, shape)


def changed(one, other):
    """The numbers of the frames that differ."""
    return (one - other).flatten(2).abs().amax((0, 2)).gt(1e-6).nonzero().flatten().tolist()


@pytest.mark.parametrize("number", range(FRAMES))
@pytest.mark.parametrize("part", ["picture", "sound", "button"])
def test_a_change_never_reaches_an_earlier_frame(part, number):
    model, (frames, tones, hints) = make_model(), example()
    t, other = torch.rand(2, FRAMES), [frames.clone(), tones.clone(), hints.clone()]
    which = ("picture", "sound", "button").index(part)
    other[which][:, number] = (other[which][:, number] + 1) % (5 if part == "button" else 1e9)
    before = model(frames, tones, t, hints=hints)
    after = model(*other[:2], t, hints=other[2])
    for one, two in zip(before, after, strict=True):
        assert changed(one, two) == list(range(number, FRAMES))


@pytest.mark.parametrize("rule", [None, KeyFrames(recent=2, every=2, reach=6)])
def test_with_and_without_notes_the_answers_agree(rule):
    model, (frames, tones, hints) = make_model(rule), example()
    noise = torch.randn(2, 3 * 64 + 32)
    fast = LoudWorld(model, 2)
    for number in range(1, FRAMES):  # `fast` reads one frame at a time, `slow` all of them again
        new = slice(number - 1, number)
        fast.read(frames[:, new], tones[:, new], hints[:, new])
        slow = LoudWorld(model, 2)
        slow.read(frames[:, :number], tones[:, :number], hints[:, :number])
        results = []
        for world in (fast, slow):
            torch.manual_seed(1)
            results.append(world.draw(noise, frames.shape[2:], hints[:, number : number + 1]))
        for one, two in zip(*results, strict=True):
            assert torch.allclose(one, two, atol=1e-5)


@pytest.mark.parametrize("number", range(1, FRAMES))
def test_a_button_changes_only_its_own_frame_and_later_ones(number):
    model, (frames, tones, hints) = make_model(), example()
    other, results = hints.clone(), []
    other[:, number] = (hints[:, number] + 1) % 5
    for buttons in (hints, other):
        torch.manual_seed(1)
        world = LoudWorld(model, 2)
        results.append(go_on_loud(world, frames[:, :1], tones[:, :1], FRAMES, buttons))
    for one, two in zip(*results, strict=True):
        assert changed(one, two) == list(range(number, FRAMES))


def test_the_training_draws_the_same_frame_as_the_game():
    model, (frames, tones, hints) = make_model(), example()
    noise, t = torch.randn(2 * (FRAMES - 1), 3 * 64 + 32), torch.zeros(2 * (FRAMES - 1))
    at_once = after_both(model, frames, tones, hints)(noise, t).unflatten(0, (2, FRAMES - 1))
    world = LoudWorld(model, 1, method=lambda velocity, x, steps: velocity(x, t[:2]), limit=None)
    world.read(frames[:, :-1], tones[:, :-1], hints[:, :-1])
    last = noise.unflatten(0, (2, FRAMES - 1))[:, -1]
    frame, tone = world.draw(last, frames.shape[2:], hints[:, -1:])
    alone = torch.cat([frame.flatten(1), tone.flatten(1)], 1)
    assert torch.allclose(alone, at_once[:, -1], atol=1e-5)

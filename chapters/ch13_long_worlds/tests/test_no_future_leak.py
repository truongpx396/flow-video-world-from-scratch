"""Also in self-rollout training and with key frames, no frame knows a later one."""

import pytest
import torch

from flowworld.models.actions import ActionDiT
from flowworld.models.causal_dit import Past
from flowworld.models.memory import KeyFrames
from flowworld.train.self_rollout import redraw


def make_model():
    """A model with key frames whose zero layers are filled, so that every part has an effect."""
    torch.manual_seed(0)
    model = ActionDiT(width=48, depth=4, heads=4, size=8, rule=KeyFrames(3, 4, 12))
    for weights in model.parameters():
        if weights.requires_grad and not weights.any():
            torch.nn.init.normal_(weights, std=0.02)
    return model.requires_grad_(False)


def changed(one, other):
    """The numbers of the frames that differ."""
    return (one != other).flatten(2).any(-1).any(0).nonzero().flatten().tolist()


@pytest.mark.parametrize("number", range(2, 10))
def test_a_copied_frame_knows_only_what_came_before(number):
    model, clips, hints = make_model(), torch.randn(2, 10, 3, 8, 8), torch.randint(5, (2, 10))
    other_clips, other_hints = clips.clone(), hints.clone()
    other_clips[:, number] += 1
    other_hints[:, number] = (hints[:, number] + 1) % 5
    copies = []
    for c, h in ((clips, hints), (other_clips, hints), (clips, other_hints)):
        torch.manual_seed(1)  # the same noise
        copies.append(redraw(model, c, h, given=2).clone())
    for other in copies[1:]:
        assert min(changed(copies[0], other)) == number


@pytest.mark.parametrize("number", range(10))
def test_drawing_never_sees_its_own_answer_or_a_later_one(number):
    model, noisy, t = make_model(), torch.randn(2, 10, 3, 8, 8), torch.rand(2, 10)
    real = torch.randn(2, 10, 3, 8, 8)
    other, answers = real.clone(), []
    other[:, number] += 1
    for clip in (real, other):
        past = Past()
        model(clip, torch.ones(2, 10), past, keep=True)
        answers.append(model(noisy, t, past, first=0))
    assert all(frame > number for frame in changed(*answers))


def test_key_frames_reach_further_back_than_the_last_frames():
    model = make_model()
    clips, t = torch.randn(1, 10, 3, 8, 8), torch.rand(1, 10)
    other = clips.clone()
    other[:, 0] += 1  # a key frame
    assert changed(model(clips, t), model(other, t)) == list(range(10))
